"""Compile a JIT kernel in a separate process; load it from Numba's disk cache.

The child compiles CACHED_JIT[operation] for the same argument types the graph
kernels use, which writes Numba's cache; the parent's first call then loads
that code instead of compiling. The cache lives in NUMBA_CACHE_DIR if set
(read when Numba is imported), else in __pycache__ beside kernels.py, where it
also persists across program runs. Benchmarks set a fresh NUMBA_CACHE_DIR per
process so every run starts uncompiled.
"""
import subprocess
import sys
import numpy as np
from graph_runtime.kernels import CACHED_JIT


def signature_args(operation):
    """Tiny inputs with the dtypes and layout of real CSR inputs."""
    indptr, indices = np.array([0, 1], dtype=np.int64), np.array([0], dtype=np.int64)
    return (indptr, indices) + ((np.ones(1),) if operation == "aggregate" else ())


class BackgroundCompile:
    def __init__(self, operation):
        self.process = subprocess.Popen(
            [sys.executable, "-m", "graph_runtime.background", operation],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def ready(self):
        code = self.process.poll()
        if code not in (None, 0):
            raise RuntimeError(f"background compilation failed with exit code {code}")
        return code == 0

    def cancel(self):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait()


if __name__ == "__main__":
    op = sys.argv[1]
    CACHED_JIT[op](*signature_args(op))
