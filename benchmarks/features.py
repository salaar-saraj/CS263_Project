"""Vector features: does JIT still pay when each node carries F features?

GNN layers aggregate V x F feature matrices. Backends: NumPy (gather +
segmented reduceat), SciPy (sparse CSR @ dense, compiled C++, no compile
step), and Numba JIT. Warm latency is the median of repeated calls; the JIT
kernel's compile cost is measured separately in fresh processes. Break-even is
compile cost / (non-JIT latency − JIT latency), against NumPy and against SciPy.
A second table repeats the comparison for the project's scalar kernel (1-D
features) against SciPy's sparse matrix-vector product. A third uses an
EdgeConv-style message, max(0, x_u − x_v), which depends on both endpoints and
so has no sparse-matrix (SciPy) equivalent: NumPy vs JIT only.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np

SIZES = (10_000, 100_000)
DEGREE = 10
WIDTHS = (1, 4, 16, 64, 256)
MAX_GATHERED = 64_000_000  # E x F cap, to keep NumPy's gathered temporary < 512 MB
THREAD_ENV = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                               "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")}


def latency(fn, args, calls):
    fn(*args)
    times = []
    for _ in range(calls):
        start = perf_counter()
        fn(*args)
        times.append(perf_counter() - start)
    return median(times)


def compile_cost(kind):
    from graph_runtime.kernels import EDGE_MESSAGE_KERNELS, FEATURE_KERNELS
    kernel = (FEATURE_KERNELS if kind == "sum" else EDGE_MESSAGE_KERNELS)["jit"]
    args = (np.array([0, 1]), np.array([0]), np.ones((1, 4)))
    start = perf_counter()
    kernel(*args)
    return perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("results/features"))
    parser.add_argument("--compile", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.compile:
        return print(compile_cost(args.compile))
    env = {**os.environ, **THREAD_ENV}
    compile_of = {kind: median(float(subprocess.run(
        [sys.executable, "-m", "benchmarks.features", "--compile", kind], env=env, check=True,
        capture_output=True, text=True).stdout) for _ in range(3)) for kind in ("sum", "edge")}
    compile_seconds = compile_of["sum"]
    import scipy.sparse as sp
    from graph_runtime.graph import random_graph
    from graph_runtime.kernels import FEATURE_KERNELS, aggregate_features_scipy
    rows = []
    for nodes in SIZES:
        graph = random_graph(nodes, nodes * DEGREE, seed=0)
        matrix = sp.csr_matrix((np.ones(len(graph.indices)), graph.indices, graph.indptr),
                               shape=(nodes, nodes))
        for width in WIDTHS:
            if len(graph.indices) * width > MAX_GATHERED:
                continue
            features = np.random.default_rng(width).random((nodes, width))
            csr = (graph.indptr, graph.indices, features)
            calls = 15 if len(graph.indices) * width < 10_000_000 else 5
            t = dict(numpy=latency(FEATURE_KERNELS["numpy"], csr, calls),
                     scipy=latency(aggregate_features_scipy, (matrix, features), calls),
                     jit=latency(FEATURE_KERNELS["jit"], csr, calls))
            rows.append(dict(nodes=nodes, edges=len(graph.indices), width=width, **t))
            print(f"V={nodes:,} F={width}", flush=True)
    from graph_runtime.kernels import EDGE_MESSAGE_KERNELS, KERNELS
    edge = []
    for nodes in SIZES:
        graph = random_graph(nodes, nodes * DEGREE, seed=0)
        for width in (1, 16, 64):
            if len(graph.indices) * width > MAX_GATHERED:
                continue
            features = np.random.default_rng(width).random((nodes, width))
            csr = (graph.indptr, graph.indices, features)
            np.testing.assert_allclose(EDGE_MESSAGE_KERNELS["jit"](*csr),
                                       EDGE_MESSAGE_KERNELS["numpy"](*csr))
            calls = 15 if len(graph.indices) * width < 10_000_000 else 5
            edge.append(dict(nodes=nodes, width=width,
                             numpy=latency(EDGE_MESSAGE_KERNELS["numpy"], csr, calls),
                             jit=latency(EDGE_MESSAGE_KERNELS["jit"], csr, calls)))
    scalar = []
    for nodes in (10_000, 100_000, 1_000_000):
        graph = random_graph(nodes, nodes * DEGREE, seed=0)
        matrix = sp.csr_matrix((np.ones(len(graph.indices)), graph.indices, graph.indptr),
                               shape=(nodes, nodes))
        x = np.random.default_rng(1).random(nodes)
        csr = (graph.indptr, graph.indices, x)
        calls = 15 if nodes < 1_000_000 else 5
        scalar.append(dict(nodes=nodes, numpy=latency(KERNELS["aggregate"]["numpy"], csr, calls),
                           scipy=latency(aggregate_features_scipy, (matrix, x), calls),
                           jit=latency(KERNELS["aggregate"]["jit"], csr, calls)))
    def break_even(other, jit, compile_cost=compile_seconds):
        return "never" if other <= jit else f"{max(1, math.ceil(compile_cost / (other - jit))):,}"
    lines = [f"JIT compile cost for the vector kernel (fresh process, median of 3): "
             f"{compile_seconds * 1e3:.0f} ms", "",
             "| V | E | F | NumPy | SciPy | JIT | JIT speedup vs NumPy / SciPy "
             "| break-even vs NumPy / SciPy |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['nodes']:,} | {r['edges']:,} | {r['width']} | {r['numpy'] * 1e3:.3f} ms "
                     f"| {r['scipy'] * 1e3:.3f} ms | {r['jit'] * 1e3:.3f} ms "
                     f"| {r['numpy'] / r['jit']:.1f}× / {r['scipy'] / r['jit']:.2f}× "
                     f"| {break_even(r['numpy'], r['jit'])} / {break_even(r['scipy'], r['jit'])} |")
    lines += ["", "Scalar kernel (1-D features, E/V = 10):", "",
              "| V | NumPy | SciPy (A @ x) | JIT | JIT speedup vs NumPy / SciPy |",
              "|---|---|---|---|---|"]
    for r in scalar:
        lines.append(f"| {r['nodes']:,} | {r['numpy'] * 1e3:.3f} ms | {r['scipy'] * 1e3:.3f} ms "
                     f"| {r['jit'] * 1e3:.3f} ms | {r['numpy'] / r['jit']:.1f}× / "
                     f"{r['scipy'] / r['jit']:.2f}× |")
    lines += ["", f"EdgeConv-style message max(0, x_u − x_v) (no SciPy equivalent; JIT compile "
              f"{compile_of['edge'] * 1e3:.0f} ms):", "",
              "| V | F | NumPy | JIT | JIT speedup | break-even calls |", "|---|---|---|---|---|---|"]
    for r in edge:
        lines.append(f"| {r['nodes']:,} | {r['width']} | {r['numpy'] * 1e3:.3f} ms "
                     f"| {r['jit'] * 1e3:.3f} ms | {r['numpy'] / r['jit']:.1f}× "
                     f"| {break_even(r['numpy'], r['jit'], compile_of['edge'])} |")
    text = "\n".join(lines) + "\n"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "report.md").write_text(text)
    (args.out_dir / "results.json").write_text(json.dumps(
        dict(compile_seconds=compile_of, rows=rows, scalar=scalar, edge=edge), indent=1))
    print(text)


if __name__ == "__main__":
    main()
