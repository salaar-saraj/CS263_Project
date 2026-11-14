import numpy as np
from graph_runtime.costmodel import CostModel, fit_nonnegative
from graph_runtime.graph import random_graph
from graph_runtime.kernels import KERNELS
from graph_runtime.runtime import AdaptiveRuntime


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
