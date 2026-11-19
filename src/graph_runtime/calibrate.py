"""Quick on-machine calibration: a few timed calls on a few graphs.

The full sweep takes ~10 minutes; this measures only what the cost model needs.
Compile cost is the first JIT call minus a warm call, measured for each
operation in its own fresh subprocess: the first compilation in a process also
pays Numba's one-time initialization (~100 ms), so measuring two operations in
one process would charge it to whichever compiles first.

Calibrating compiles the JIT kernels in the calling process. To keep a process
cold, calibrate from the command line and load the saved model:
    python -m graph_runtime.calibrate results/costmodel_quick.json
"""
import subprocess
import sys
from statistics import median
from time import perf_counter
import numpy as np
from graph_runtime.costmodel import CostModel
from graph_runtime.graph import random_graph
from graph_runtime.kernels import KERNELS

# (nodes, average degree): spans the sweep's sizes and separates V from E.
WORKLOADS = [(100, 2), (100, 50), (10_000, 2), (10_000, 50), (1_000_000, 2), (1_000_000, 10)]
BACKENDS = ("numpy", "jit")


def warm_latency(fn, args, calls):
    times = []
    for _ in range(calls):
        start = perf_counter()
        fn(*args)
        times.append(perf_counter() - start)
    return median(times)


def inputs(nodes, degree, seed):
    """Arguments per operation for one generated graph."""
    graph = random_graph(nodes, nodes * degree, seed=seed)
    features = np.random.default_rng(seed + 1).random(nodes)
    return {"degree": (graph.indptr, graph.indices),
            "aggregate": (graph.indptr, graph.indices, features)}


def measure_compile(op, calls=5):
    """Cold first JIT call minus warm latency; run in a fresh process."""
    args = inputs(1000, 10, seed=0)[op]
    start = perf_counter()
    KERNELS[op]["jit"](*args)
    first = perf_counter() - start
    return max(0.0, first - warm_latency(KERNELS[op]["jit"], args, calls))


def calibrate(workloads=WORKLOADS, calls=5, compile_runs=3, seed=0):
    """Return (CostModel, seconds spent calibrating)."""
    start = perf_counter()
    # Median of a few fresh processes: the first one after idle often reads high.
    compile_seconds = {op: median(float(subprocess.run(
        [sys.executable, "-m", "graph_runtime.calibrate", "--compile", op], check=True,
        capture_output=True, text=True).stdout) for _ in range(compile_runs)) for op in KERNELS}
    rows = []
    for nodes, degree in workloads:
        args_by_op = inputs(nodes, degree, seed)
        for op, kernels in KERNELS.items():
            args = args_by_op[op]
            for backend in BACKENDS:
                kernels[backend](*args)  # warm-up: first NumPy call has one-time overhead
                rows.append(dict(operation=op, backend=backend, nodes=nodes,
                                 edges=nodes * degree,
                                 steady_median_seconds=warm_latency(kernels[backend], args, calls)))
    return CostModel.fit(rows, compile_seconds=compile_seconds), perf_counter() - start


if __name__ == "__main__":
    if sys.argv[1] == "--compile":
        print(measure_compile(sys.argv[2]))
    else:
        model, seconds = calibrate()
        model.save(sys.argv[1])
        print(f"Calibrated in {seconds:.1f} s; saved {sys.argv[1]}")
