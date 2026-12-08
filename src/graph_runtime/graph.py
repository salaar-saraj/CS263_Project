"""Shared directed CSR graph representation; duplicates count as edges."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CSRGraph:
    indptr: np.ndarray
    indices: np.ndarray

    @property
    def num_nodes(self):
        return len(self.indptr) - 1


def random_graph(num_nodes: int, num_edges: int, seed: int = 0) -> CSRGraph:
    """Generate a directed multigraph with self-loops using O(V + E) memory."""
    if num_nodes < 0 or num_edges < 0 or (num_nodes == 0 and num_edges):
        raise ValueError("Invalid node or edge count")
    rng = np.random.default_rng(seed)
    sources = rng.integers(num_nodes, size=num_edges, dtype=np.int64) if num_edges else np.empty(0, dtype=np.int64)
    indices = rng.integers(num_nodes, size=num_edges, dtype=np.int64) if num_edges else np.empty(0, dtype=np.int64)
    counts = np.bincount(sources, minlength=num_nodes)
    indptr = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    return CSRGraph(indptr, indices[np.argsort(sources, kind="stable")])


def powerlaw_graph(num_nodes: int, num_edges: int, exponent: float, seed: int = 0) -> CSRGraph:
    """Chung–Lu-style directed multigraph with power-law degrees.

    Each edge picks its source and target independently with probability
    proportional to node weights w_i ∝ (i + 1)^(-1 / (exponent - 1)), which
    gives in- and out-degree distributions with tail exponent ≈ `exponent`.
    Hubs are placed at random node ids, independently for sources and targets.
    """
    if num_nodes <= 0 or num_edges < 0 or exponent <= 1:
        raise ValueError("Invalid node count, edge count, or exponent")
    rng = np.random.default_rng(seed)
    weights = (np.arange(1, num_nodes + 1, dtype=np.float64)) ** (-1.0 / (exponent - 1.0))
    cdf = np.cumsum(weights / weights.sum())

    def draw():
        ranks = np.minimum(np.searchsorted(cdf, rng.random(num_edges)), num_nodes - 1)
        return rng.permutation(num_nodes)[ranks].astype(np.int64)
    sources, indices = draw(), draw()
    counts = np.bincount(sources, minlength=num_nodes)
    indptr = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    return CSRGraph(indptr, indices[np.argsort(sources, kind="stable")])
