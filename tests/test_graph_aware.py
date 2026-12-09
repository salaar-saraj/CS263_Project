"""Joint compilation and renumbering: decisions, bounds and results."""
import itertools
import numpy as np
import pytest
import graph_runtime.learned as learned
from graph_runtime.graph import (community_graph, mesh_graph, random_graph, relabel, shuffled)
from graph_runtime.joint import CompileCosts, JointRuntime, best_closure
from graph_runtime.kernels import EDGE_MESSAGE_KERNELS, MESSAGE_KERNELS
from graph_runtime.learned import LearnedRuntime
from graph_runtime.reorder import ReorderedKernel, expansion, looks_improvable, scatter
from test_learned import Clock, FakeJit

F = frozenset
COSTS = {F("abcd"): 10.0, F("abc"): 1.0, F("bc"): 4.0, F("a"): 7.0, F("b"): 5.0, F("c"): 4.0,
         F("d"): 4.0}


def test_message_kernels_agree():
    graph, x = random_graph(50, 300, seed=1), np.random.default_rng(0).normal(size=50)
    for kernels in MESSAGE_KERNELS.values():
        expected = kernels["python"](graph.indptr, graph.indices, x)
        for fn in kernels.values():
            np.testing.assert_allclose(fn(graph.indptr, graph.indices, x), expected)


def test_best_closure_matches_brute_force():
    rng, costs = np.random.default_rng(0), CompileCosts(COSTS)
    for _ in range(300):
        names = [n for n in "abcd" if rng.random() < 0.8] or ["a"]
        paid = {u for u in COSTS if rng.random() < 0.3}
        budget = {n: float(rng.uniform(0, 15)) for n in names}
        value, chosen = best_closure(COSTS, paid, budget)
        worth = lambda s: sum(budget[k] for k in s) - costs.cost(s, paid)
        options = [s for r in range(1, len(names) + 1) for s in itertools.combinations(names, r)]
        assert value == pytest.approx(max(map(worth, options)))
        assert worth(chosen) == pytest.approx(value)


def test_fit_recovers_nested_costs():
    costs = CompileCosts(COSTS)
    alone = {k: costs.cost([k]) for k in "abcd"}
    after = {(i, j): costs.cost([i, j]) - costs.cost([i]) for i in "abcd" for j in "abcd" if i != j}
    fitted = CompileCosts.fit(alone, after)
    for r in range(1, 5):
        for s in itertools.combinations("abcd", r):
            assert fitted.cost(s) == pytest.approx(costs.cost(s))


def simulate(clock, costs, schedule, numpy_cost, jit_cost, **kw):
    """Total simulated seconds when the fake compile costs follow `costs` exactly."""
    runtime = JointRuntime(costs=costs, **kw)
    names = sorted({n for n, _ in costs_singletons(costs)})
    done = set()

    class SharedJit(FakeJit):
        def compile(self, signature):
            self.compile_cost = costs.cost(done | {self.name}) - costs.cost(done)
            done.add(self.name)
            super().compile(signature)
    calls = {}
    for name in names:
        def numpy(n, seconds=numpy_cost[name]):
            clock.now += seconds
        jit = SharedJit(clock, 0.0, lambda n, seconds=jit_cost[name]: seconds)
        jit.name = name
        calls[name] = runtime.wrap(numpy, jit, lambda n: n, name)
    start = clock.now
    for name in schedule:
        calls[name](100)
    return clock.now - start


def costs_singletons(costs):
    return [(next(iter(u)), c) for u, c in costs.components.items() if len(u) == 1]


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(learned, "perf_counter", c)
    return c


def test_joint_stays_within_twice_best_set(clock):
    rng, costs = np.random.default_rng(0), CompileCosts(COSTS)
    for _ in range(150):
        numpy_cost = {k: float(rng.uniform(0.01, 0.1)) for k in "abcd"}
        jit_cost = {k: v * float(rng.uniform(0.02, 1.5)) for k, v in numpy_cost.items()}
        weights = rng.dirichlet(np.ones(4))
        schedule = rng.choice(list("abcd"), p=weights, size=int(rng.integers(1, 1500)))
        count = {k: int((schedule == k).sum()) for k in "abcd"}
        best = min(costs.cost(s) + sum(count[k] * (jit_cost if k in s else numpy_cost)[k]
                                       for k in "abcd")
                   for r in range(5) for s in itertools.combinations("abcd", r))
        total = simulate(clock, costs, schedule, numpy_cost, jit_cost)
        assert total <= 2 * best * 1.02 + 4 * 3 * 0.15  # 2% probing; a few probe calls each


def test_joint_beats_deciding_alone_when_costs_are_shared(clock):
    names = [f"k{i}" for i in range(8)]
    costs = CompileCosts({F(names): 10.0, **{F([n]): 0.1 for n in names}})
    numpy_cost, jit_cost = dict.fromkeys(names, 0.1), dict.fromkeys(names, 0.001)
    schedule = names * 100  # each kernel spends 10 s in NumPy: just under its own 10.1 s
    run = lambda **kw: simulate(clock, costs, schedule, numpy_cost, jit_cost, **kw)
    best = costs.cost(names) + 800 * 0.001
    assert run() < 2.1 * best
    assert run(joint=False, marginal=False) > 6 * best


def test_relabel_keeps_results():
    graph = shuffled(community_graph(3000))
    x = np.random.default_rng(0).random(3000)
    order = np.random.default_rng(1).permutation(3000)
    fn, new = MESSAGE_KERNELS["smooth"]["numpy"], relabel(graph, order)
    np.testing.assert_allclose(fn(new.indptr, new.indices, x[order]),
                               fn(graph.indptr, graph.indices, x)[order])


def test_structure_check_separates_graphs():
    v = 20_000
    assert looks_improvable(shuffled(mesh_graph(v)))
    assert looks_improvable(shuffled(community_graph(v)))
    assert not looks_improvable(random_graph(v, 10 * v))  # no good numbering exists
    assert not looks_improvable(mesh_graph(v))  # already numbered well
    assert scatter(mesh_graph(v)) < 0.1 < 0.8 < scatter(shuffled(mesh_graph(v)))
    assert expansion(shuffled(mesh_graph(v))) < 0.4 < 0.7 < expansion(random_graph(v, 10 * v))


@pytest.mark.parametrize("options", [{}, {"check": False}, {"at_once": True}])
def test_reordered_kernel_returns_original_numbering(options, monkeypatch):
    monkeypatch.setattr(ReorderedKernel, "price_per_edge", 1e-9)
    graph = shuffled(mesh_graph(5000))
    k = EDGE_MESSAGE_KERNELS
    call = LearnedRuntime(compile_seconds=1e-4).wrap(k["numpy"], k["jit"],
                                                     lambda p, i, x: p.size + i.size)
    kernel = ReorderedKernel(graph, call, **options)
    rng = np.random.default_rng(0)
    for _ in range(60):
        x = rng.random((5000, 4))
        np.testing.assert_allclose(kernel(x), k["numpy"](graph.indptr, graph.indices, x))
    assert kernel.state in ("original", "reordered")


def test_adopted_numbering_maps_back(monkeypatch):
    monkeypatch.setattr(ReorderedKernel, "price_per_edge", 1e-9)
    graph, k = shuffled(mesh_graph(5000)), EDGE_MESSAGE_KERNELS
    call = LearnedRuntime(compile_seconds=1e-4).wrap(k["numpy"], k["jit"],
                                                     lambda p, i, x: p.size + i.size)
    kernel = ReorderedKernel(graph, call, at_once=True, adopt=True)
    for seed in (0, 0, 1):
        x = np.random.default_rng(seed).random((5000, 4))
        out = np.empty_like(x)
        out[kernel.order] = kernel(x)
        np.testing.assert_allclose(out, k["numpy"](graph.indptr, graph.indices, x))


@pytest.mark.parametrize("graph", [random_graph(5000, 50_000), shuffled(mesh_graph(5000))])
def test_every_adopted_result_says_which_numbering_it_uses(graph, monkeypatch):
    monkeypatch.setattr(ReorderedKernel, "price_per_edge", 1e-9)
    k = EDGE_MESSAGE_KERNELS
    call = LearnedRuntime(compile_seconds=1e-4).wrap(k["numpy"], k["jit"],
                                                     lambda p, i, x: p.size + i.size)
    kernel, seen = ReorderedKernel(graph, call, check=False, adopt=True), set()
    x = np.random.default_rng(0).random((5000, 4))
    expected = k["numpy"](graph.indptr, graph.indices, x)
    for _ in range(40):  # includes the calls where the numbering changes
        out = kernel(x)
        if kernel.in_new_order:
            result, out = out, np.empty_like(out)
            out[kernel.order] = result
        np.testing.assert_allclose(out, expected)
        seen.add(kernel.in_new_order)
    assert seen == {False, True}
