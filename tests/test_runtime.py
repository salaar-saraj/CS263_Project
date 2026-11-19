import numpy as np
from graph_runtime.background import BackgroundCompile
from graph_runtime.calibrate import calibrate
from graph_runtime.costmodel import CostModel, fit_nonnegative
from graph_runtime.graph import random_graph
from graph_runtime.kernels import KERNELS
from graph_runtime.runtime import AdaptiveRuntime, OnlineRuntime, ski_rental_threshold
from graph_runtime.selector import CostEstimate


def test_fit_recovers_linear_costs():
    X = np.array([[1.0, v, e] for v in (100, 1e4, 1e6) for e in (2 * v, 10 * v)])
    coef = np.array([1e-6, 2e-9, 5e-9])
    np.testing.assert_allclose(fit_nonnegative(X, X @ coef), coef, rtol=1e-6)


def test_fit_drops_negative_terms():
    X = np.array([[1.0, v, e] for v in (100, 1e4, 1e6) for e in (2 * v, 10 * v)])
    y = 1e-9 * X[:, 2] - 1e-11 * X[:, 1] + 1e-6
    assert (fit_nonnegative(X, y) >= 0).all()


def rows(op, backend, steady, first):
    return [dict(operation=op, backend=backend, nodes=v, edges=10 * v,
                 steady_median_seconds=steady(v), first_call_seconds=first + steady(v))
            for v in (100, 10_000, 1_000_000)]


def model():
    return CostModel.fit(rows("aggregate", "numpy", lambda v: 1e-8 * v, 0)
                         + rows("aggregate", "jit", lambda v: 1e-9 * v, 0.1))


def test_model_estimates():
    cost = model().estimate("aggregate", 1000, 10_000)
    assert abs(cost.compile_seconds - 0.1) < 1e-9
    assert np.isclose(cost.numpy_seconds, 1e-5) and np.isclose(cost.jit_seconds, 1e-6)


def test_runtime_amortizes_and_stays_correct():
    runtime = AdaptiveRuntime(model())
    graph = random_graph(1000, 10_000)
    features = np.random.default_rng(0).random(1000)
    expected = KERNELS["aggregate"]["python"](graph.indptr, graph.indices, features)
    # Saving 9 us/call repays 0.1 s of compilation only after ~11,000 calls.
    if not KERNELS["aggregate"]["jit"].signatures:
        assert runtime.plan("aggregate", graph, 10) is KERNELS["aggregate"]["numpy"]
    for calls in (10, 1_000_000):
        np.testing.assert_allclose(runtime.run("aggregate", graph, features, calls), expected)
    assert runtime.decisions[-1].backend == "jit"
    # Once compiled, JIT is chosen even for a single call.
    assert runtime.plan("aggregate", graph, 1) is KERNELS["aggregate"]["jit"]


def test_ski_rental_threshold():
    # Each NumPy call costs 1 s more than JIT; compiling costs 10 s.
    assert ski_rental_threshold(CostEstimate(2, 1, 10)) == 10
    assert ski_rental_threshold(CostEstimate(1, 1, 10)) is None


def test_online_runtime_is_correct_across_switch():
    graph = random_graph(1000, 10_000)
    features = np.random.default_rng(0).random(1000)
    expected = KERNELS["aggregate"]["numpy"](graph.indptr, graph.indices, features)
    for runtime in (OnlineRuntime(model()), OnlineRuntime(model(), fixed_threshold=3)):
        fn = runtime.kernel("aggregate", graph)
        for _ in range(5):
            np.testing.assert_allclose(fn(graph.indptr, graph.indices, features), expected)
    # 0.1 s compile / 9 us saved per call -> rent for 11,112 calls.
    assert OnlineRuntime(model()).switch_point("aggregate", graph) == 11_112


def test_quick_calibration_produces_usable_model():
    model, seconds = calibrate(workloads=[(100, 2), (1000, 10), (2000, 50)],
                               calls=2, compile_runs=1)
    assert seconds > 0 and set(model.compile_seconds) == set(KERNELS)
    for op in KERNELS:
        cost = model.estimate(op, 1000, 10_000)
        assert cost.compile_seconds > 0 and cost.numpy_seconds > 0


def test_background_compile_finishes(monkeypatch, tmp_path):
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path))  # read by the child process
    job = BackgroundCompile("degree")
    job.process.wait(timeout=60)
    assert job.ready() and any(tmp_path.rglob("*.nbi"))


def test_background_runtime_is_correct_and_cleans_up():
    m = model()
    m.background = dict(spawn_seconds=1e-9, load_seconds={"aggregate": 0.01},
                        ready_seconds={"aggregate": 0.3})
    runtime = OnlineRuntime(m, background=True)
    graph = random_graph(1000, 10_000)
    features = np.random.default_rng(0).random(1000)
    expected = KERNELS["aggregate"]["numpy"](graph.indptr, graph.indices, features)
    fn = runtime.kernel("aggregate", graph)
    for _ in range(5):
        np.testing.assert_allclose(fn(graph.indptr, graph.indices, features), expected)
    runtime.close()
    assert all(job.process.poll() is not None for job in runtime.jobs)
