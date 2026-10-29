import numpy as np
import pytest
from graph_runtime.graph import random_graph
from graph_runtime.kernels import KERNELS
from graph_runtime.selector import CostEstimate, choose_backend


@pytest.mark.parametrize("nodes,edges", [(0, 0), (5, 0), (1, 5), (20, 100)])
def test_backends_agree(nodes, edges):
    graph = random_graph(nodes, edges, seed=42)
    features = np.arange(nodes, dtype=np.float64)
    for operation, kernels in KERNELS.items():
        args = (graph.indptr, graph.indices)
        if operation == "aggregate":
            args += (features,)
        expected = kernels["python"](*args)
        for fn in kernels.values():
            np.testing.assert_allclose(fn(*args), expected)


def test_hand_computed_graph():
    # 0 -> 1 twice, 1 has no neighbors, 2 -> 0.
    args = (np.array([0, 2, 2, 3]), np.array([1, 1, 0]))
    for fn in KERNELS["degree"].values():
        np.testing.assert_array_equal(fn(*args), [2, 0, 1])
    for fn in KERNELS["aggregate"].values():
        np.testing.assert_allclose(fn(*args, np.array([2., 3., 5.])), [6., 0., 2.])


def test_selector_amortizes_compilation():
    cost = CostEstimate(numpy_seconds=2, jit_seconds=1, compile_seconds=10)
    assert choose_backend(cost, 1) == "numpy"
    assert choose_backend(cost, 10) == "numpy"
    assert choose_backend(cost, 11) == "jit"
    assert choose_backend(cost, 1, compiled=True) == "jit"
