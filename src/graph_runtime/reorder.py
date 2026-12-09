"""Renumber a graph's nodes for locality, when that is likely to repay its cost.

Kernels read features[indices[edge]]. If neighbors have nearby numbers those reads stay
in cache. Reverse Cuthill-McKee (RCM) finds such a numbering, at a cost that grows with
the graph, like a compilation: an up-front price for faster calls. Two things differ. The
price is paid again for each graph, and how much it helps depends on the graph: a lot for
a mesh whose nodes are numbered at random, nothing for a uniform random graph, which has
no good numbering.

ReorderedKernel wraps a LearnedRuntime callable for calls on one graph:
  1. Wait until the kernel runs compiled. NumPy's time goes mostly to building temporary
     arrays, which renumbering does not avoid.
  2. Once the time spent on this graph equals the estimated price (ski rental), look at
     the graph (`looks_improvable`) and renumber only if that could help.
  3. Time both numberings and keep the faster. Features are permuted on the way in and
     results on the way out, in every call, so callers see no difference.

Permuting in every call costs much of what renumbering gains. With adopt=True the caller
instead keeps its data in the new numbering: features are permuted once and reused while
the same array is passed. After each call, `in_new_order` says whether that result is in
the new numbering, and then `order` maps it back: original[order] = result.
"""
from time import perf_counter
import numpy as np
from graph_runtime.graph import CSRGraph, relabel

PRICE_PER_EDGE = 4e-8  # seconds; replaced by the measured price after the first time
COMPARE_CALLS = 2


def neighbors(graph, nodes):
    """Targets of all edges leaving `nodes`, concatenated."""
    degree = graph.indptr[nodes + 1] - graph.indptr[nodes]
    ends = np.cumsum(degree)
    total = int(ends[-1]) if len(ends) else 0
    return graph.indices[np.repeat(graph.indptr[nodes] - (ends - degree), degree) + np.arange(total)]


def scatter(graph, samples=2000, seed=0):
    """Typical distance between the numbers of two neighbors, over that of random pairs.

    Near 1: numbered as if at random. Near 0: neighbors already have nearby numbers.
    """
    edges = np.random.default_rng(seed).integers(len(graph.indices), size=samples)
    sources = np.searchsorted(graph.indptr, edges, side="right") - 1
    distance = np.abs(graph.indices[edges] - sources)
    distance = np.minimum(distance, graph.num_nodes - distance)
    return float(np.median(distance) / (graph.num_nodes / 4))


def expansion(graph, edges=4000, starts=3, seed=0):
    """Distinct nodes found per edge followed, exploring outward from a few nodes.

    Near 1: every edge leads somewhere new, so no numbering keeps neighbors close. Low:
    edges keep returning to the same region, which can be numbered consecutively.
    """
    rng, ratios = np.random.default_rng(seed), []
    for start in rng.integers(graph.num_nodes, size=starts):
        seen = frontier = np.array([start])
        followed = 0
        while followed < edges and len(frontier):
            targets = neighbors(graph, frontier[:max(1, (edges - followed) // 10)])
            followed += len(targets)
            frontier = np.setdiff1d(targets, seen)
            seen = np.union1d(seen, frontier)
        ratios.append(len(seen) / max(1, min(followed, graph.num_nodes)))
    return float(np.median(ratios))


def looks_improvable(graph, min_scatter=0.2, max_expansion=0.6):
    return (len(graph.indices) > 0 and scatter(graph) > min_scatter
            and expansion(graph) < max_expansion)


def rcm_order(graph):
    import scipy.sparse as sp
    from scipy.sparse.csgraph import reverse_cuthill_mckee
    matrix = sp.csr_matrix((np.ones(len(graph.indices), dtype=np.int8),
                            graph.indices.astype(np.int32), graph.indptr.astype(np.int32)),
                           shape=(graph.num_nodes,) * 2)
    return reverse_cuthill_mckee(matrix, symmetric_mode=False).astype(np.int64)


class ReorderedKernel:
    """Calls `learned(indptr, indices, features)` for one graph, renumbering it if worth it.

    check=False skips the look at the graph; at_once=True renumbers before the first call.
    """
    price_per_edge = PRICE_PER_EDGE  # shared by all graphs of the process

    def __init__(self, graph, learned, check=True, at_once=False, adopt=False):
        self.graph, self.learned, self.check = graph, learned, check
        self.spent, self.state, self.adopt = 0.0, "waiting", adopt
        self.source = self.permuted = None
        self.in_new_order = False  # numbering of the latest result
        self.times = {"original": [], "reordered": []}
        if at_once:
            self.reorder()
            self.state = "reordered"

    def reorder(self):
        import scipy.sparse.csgraph  # noqa: F401  (loading SciPy is not part of the price)
        start = perf_counter()
        self.order = rcm_order(self.graph)
        self.renumbered = relabel(self.graph, self.order)
        ReorderedKernel.price_per_edge = (perf_counter() - start) / max(1, len(self.graph.indices))
        self.state = "comparing"

    def call_original(self, features):
        self.in_new_order = False
        return self.learned(self.graph.indptr, self.graph.indices, features)

    def call_reordered(self, features):
        if self.source is not features or not self.adopt:
            self.source, self.permuted = features, features[self.order]
        result = self.learned.kernel.jit(self.renumbered.indptr, self.renumbered.indices,
                                         self.permuted)
        self.in_new_order = self.adopt
        if self.adopt:
            return result
        out = np.empty_like(result)
        out[self.order] = result
        return out

    def __call__(self, features):
        if self.state == "original":
            return self.call_original(features)
        if self.state == "reordered":
            if not self.learned.kernel.compiled:  # at_once: the first call compiles
                self.learned.kernel.compiled = True
            return self.call_reordered(features)
        if (self.state == "waiting" and self.learned.kernel.compiled
                and self.spent >= self.price_per_edge * len(self.graph.indices)):
            if not self.check or looks_improvable(self.graph):
                self.reorder()
            else:
                self.state = "original"
                return self.call_original(features)
        compiled = self.learned.kernel.compiled
        which = "reordered" if self.state == "comparing" else "original"
        start = perf_counter()
        out = getattr(self, "call_" + which)(features)
        seconds = perf_counter() - start
        if compiled:
            self.spent += seconds
            self.times[which].append(seconds)
        if len(self.times["reordered"]) == COMPARE_CALLS:
            faster = min(self.times["reordered"]) < min(self.times["original"])
            self.state = "reordered" if faster else "original"
        return out
