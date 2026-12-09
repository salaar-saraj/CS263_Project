"""Each kernel accepts CSR arrays; aggregation sums scalar neighbor features.

Degree means out-degree. Inputs must be valid CSR with float64 features of
length V. Keep validation and graph construction outside timed sections.
"""
import numpy as np
from numba import njit


def degree_python(indptr, indices):
    # Preallocated loop, not a list comprehension: Numba compiles the latter
    # to list appends plus a copy, 3x slower than NumPy at V >= 10^4.
    out = np.empty(len(indptr) - 1, dtype=np.int64)
    for node in range(len(out)):
        out[node] = indptr[node + 1] - indptr[node]
    return out


def degree_numpy(indptr, indices):
    return np.diff(indptr)


def aggregate_python(indptr, indices, features):
    out = np.zeros(len(indptr) - 1, dtype=np.float64)
    for node in range(len(out)):
        for edge in range(indptr[node], indptr[node + 1]):
            out[node] += features[indices[edge]]
    return out


def aggregate_numpy(indptr, indices, features):
    # Handles empty rows, unlike a naive reduceat implementation.
    sources = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    return np.bincount(sources, weights=features[indices],
                       minlength=len(indptr) - 1).astype(np.float64)


# No disk caching: cold-process runs must observe first-call compilation.
degree_jit = njit(cache=False)(degree_python)
aggregate_jit = njit(cache=False)(aggregate_python)

KERNELS = {
    "degree": {"python": degree_python, "numpy": degree_numpy, "jit": degree_jit},
    "aggregate": {"python": aggregate_python, "numpy": aggregate_numpy, "jit": aggregate_jit},
}

# Disk-cached twins for background compilation (background.py): another process
# compiles these into Numba's cache, and this process loads the result.
CACHED_JIT = {"degree": njit(cache=True)(degree_python),
              "aggregate": njit(cache=True)(aggregate_python)}


# Vector features (V x F float64, C-contiguous), as in GNN message passing.
def aggregate_features_python(indptr, indices, features):
    out = np.zeros((len(indptr) - 1, features.shape[1]), dtype=np.float64)
    for node in range(out.shape[0]):
        for edge in range(indptr[node], indptr[node + 1]):
            source = indices[edge]
            for k in range(features.shape[1]):
                out[node, k] += features[source, k]
    return out


def aggregate_features_numpy(indptr, indices, features):
    # CSR rows are contiguous, so a segmented sum over the gathered rows works;
    # reduceat mishandles empty rows, so sum only the nonempty ones.
    out = np.zeros((len(indptr) - 1, features.shape[1]), dtype=np.float64)
    nonempty = indptr[1:] > indptr[:-1]
    if len(indices):
        out[nonempty] = np.add.reduceat(features[indices], indptr[:-1][nonempty], axis=0)
    return out


def aggregate_features_scipy(matrix, features):
    """Sparse-dense product with a prebuilt scipy CSR adjacency (no compile step)."""
    return matrix @ features


FEATURE_KERNELS = {"python": aggregate_features_python, "numpy": aggregate_features_numpy,
                   "jit": njit(cache=False)(aggregate_features_python)}


# A message that depends on both endpoints (EdgeConv-style): sum over neighbors u
# of max(0, x_u - x_v). Not a sparse matrix product, so SciPy has no kernel for it.
def edge_message_python(indptr, indices, features):
    out = np.zeros((len(indptr) - 1, features.shape[1]), dtype=np.float64)
    for node in range(out.shape[0]):
        for edge in range(indptr[node], indptr[node + 1]):
            source = indices[edge]
            for k in range(features.shape[1]):
                out[node, k] += max(0.0, features[source, k] - features[node, k])
    return out


def edge_message_numpy(indptr, indices, features):
    out = np.zeros((len(indptr) - 1, features.shape[1]), dtype=np.float64)
    nonempty = indptr[1:] > indptr[:-1]
    if len(indices):
        targets = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
        messages = np.maximum(features[indices] - features[targets], 0.0)
        out[nonempty] = np.add.reduceat(messages, indptr[:-1][nonempty], axis=0)
    return out


EDGE_MESSAGE_KERNELS = {"python": edge_message_python, "numpy": edge_message_numpy,
                        "jit": njit(cache=False)(edge_message_python)}


# The dense update step of a GNN layer, X @ W. NumPy calls an optimized BLAS, so
# the compiled loop wins only on tiny inputs: a case where JIT is the wrong choice.
def linear_python(features, weights):
    out = np.zeros((features.shape[0], weights.shape[1]), dtype=np.float64)
    for i in range(features.shape[0]):
        for k in range(weights.shape[0]):
            x = features[i, k]
            for j in range(weights.shape[1]):
                out[i, j] += x * weights[k, j]
    return out


def linear_numpy(features, weights):
    return features @ weights


LINEAR_KERNELS = {"python": linear_python, "numpy": linear_numpy,
                  "jit": njit(cache=False)(linear_python)}


# Three more scalar messages, for programs that use many kernels.
def mean_python(indptr, indices, features):
    out = np.zeros(len(indptr) - 1, dtype=np.float64)
    for node in range(len(out)):
        for edge in range(indptr[node], indptr[node + 1]):
            out[node] += features[indices[edge]]
        out[node] /= max(1, indptr[node + 1] - indptr[node])
    return out


def mean_numpy(indptr, indices, features):
    return aggregate_numpy(indptr, indices, features) / np.maximum(np.diff(indptr), 1)


def max_python(indptr, indices, features):
    out = np.zeros(len(indptr) - 1, dtype=np.float64)  # 0 for nodes without neighbors
    for node in range(len(out)):
        if indptr[node] < indptr[node + 1]:
            best = features[indices[indptr[node]]]
            for edge in range(indptr[node] + 1, indptr[node + 1]):
                best = max(best, features[indices[edge]])
            out[node] = best
    return out


def max_numpy(indptr, indices, features):
    out = np.zeros(len(indptr) - 1, dtype=np.float64)
    nonempty = indptr[1:] > indptr[:-1]
    if len(indices):
        out[nonempty] = np.maximum.reduceat(features[indices], indptr[:-1][nonempty])
    return out


def smooth_python(indptr, indices, features):
    """Sum of squared differences to the neighbors (graph smoothness per node)."""
    out = np.zeros(len(indptr) - 1, dtype=np.float64)
    for node in range(len(out)):
        for edge in range(indptr[node], indptr[node + 1]):
            difference = features[indices[edge]] - features[node]
            out[node] += difference * difference
    return out


def smooth_numpy(indptr, indices, features):
    sources = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    difference = features[indices] - features[sources]
    return np.bincount(sources, weights=difference * difference,
                       minlength=len(indptr) - 1).astype(np.float64)


MESSAGE_KERNELS = {name: {"python": python, "numpy": numpy, "jit": njit(cache=False)(python)}
                   for name, python, numpy in (("mean", mean_python, mean_numpy),
                                               ("max", max_python, max_numpy),
                                               ("smooth", smooth_python, smooth_numpy))}
