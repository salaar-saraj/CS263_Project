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
