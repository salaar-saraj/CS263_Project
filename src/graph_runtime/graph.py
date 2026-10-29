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
