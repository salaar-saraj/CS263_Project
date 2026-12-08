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


@pytest.mark.parametrize("nodes,edges,width", [(0, 0, 3), (5, 0, 2), (20, 100, 4), (50, 400, 1)])
def test_vector_feature_backends_agree(nodes, edges, width):
    import scipy.sparse as sp
    from graph_runtime.kernels import (EDGE_MESSAGE_KERNELS, FEATURE_KERNELS,
                                       aggregate_features_scipy)
    graph = random_graph(nodes, edges, seed=4)
    features = np.random.default_rng(0).random((nodes, width))
    args = (graph.indptr, graph.indices, features)
    for kernels in (FEATURE_KERNELS, EDGE_MESSAGE_KERNELS):
        expected = kernels["python"](*args)
        for fn in kernels.values():
            np.testing.assert_allclose(fn(*args), expected)
    matrix = sp.csr_matrix((np.ones(edges), graph.indices, graph.indptr), shape=(nodes, nodes))
    np.testing.assert_allclose(aggregate_features_scipy(matrix, features),
                               FEATURE_KERNELS["python"](*args))


def test_powerlaw_graph_is_valid_and_skewed():
    from graph_runtime.graph import powerlaw_graph
    graph = powerlaw_graph(10_000, 100_000, 2.1, seed=0)
    degrees = np.diff(graph.indptr)
    assert graph.indptr[-1] == len(graph.indices) == 100_000
    assert graph.indices.min() >= 0 and graph.indices.max() < 10_000
    assert degrees.max() > 50 * degrees.mean()  # hubs, unlike uniform graphs
