"""Live demonstration of LearnedRuntime: python demo_learned.py

The runtime has no calibration data and is not told how many calls are coming.
Each run is a fresh process, so Numba always starts uncompiled:
  1. GNN layer, small graph: compiling would not pay off, so it never compiles
  2. GNN layer, larger graph: compiles the edge messages and leaves the matrix on NumPy
  3. matrix layer whose batches grow: compiles, then goes back to NumPy
Scenes wait for Enter, so there is time to explain each one (--no-wait skips that).
"""
import argparse
import os
import subprocess
import sys
from time import perf_counter

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS")
WIDTH, ROWS = 16, 10
SCENES = {
    "1": "Small graph (1,000 nodes), 300 GNN layers",
    "2": "Larger graph (10,000 nodes), 1,000 GNN layers",
    "3": "Matrix layer: 600,000 tiny batches, then 1,000 large ones",
}


def backend(call, work):
    if not call.kernel.compiled:
        return "NumPy"
    bucket = call.buckets.get(work.bit_length())
    return "Numba" if bucket is None or bucket.arm else "NumPy"


def play(scene, policy):
    """Run one scene under one policy; only the runtime's own run prints its progress."""
    import numpy as np
    from graph_runtime.graph import random_graph
    from graph_runtime.kernels import EDGE_MESSAGE_KERNELS, LINEAR_KERNELS
    from graph_runtime.learned import LearnedRuntime
    rng = np.random.default_rng(0)
    weights = rng.random((WIDTH, WIDTH))
    runtime = LearnedRuntime()

    def choose(kernels, size):
        if policy != "learned":
            return kernels[policy]
        return runtime.wrap(kernels["numpy"], kernels["jit"], size)

    matrix = choose(LINEAR_KERNELS, lambda x, w: x.size)
    if scene == "3":
        parts = {"matrix": matrix}
        phases = [("tiny batches ", rng.random((4, WIDTH)), 600_000),
                  ("large batches", rng.random((20_000, WIDTH)), 1_000)]
        steps = [(label, lambda x=x: matrix(x, weights), {"matrix": x.size}, calls)
                 for label, x, calls in phases]
    else:
        nodes = 1_000 if scene == "1" else 10_000
        graph = random_graph(nodes, nodes * 10, seed=0)
        x, a, b = rng.random((nodes, WIDTH)), graph.indptr, graph.indices
        messages = choose(EDGE_MESSAGE_KERNELS, lambda p, i, _: p.size + i.size)
        parts = {"messages": messages, "matrix": matrix}
        steps = [("layers", lambda: matrix(messages(a, b, x), weights),
                  {"messages": a.size + b.size, "matrix": x.size}, 300 if scene == "1" else 1_000)]
    total = 0.0
    for label, step, work, calls in steps:
        for row in range(ROWS):
            first, last = calls * row // ROWS, calls * (row + 1) // ROWS
            compiled = len(runtime.compilations)
            start = perf_counter()
            for _ in range(first, last):
                step()
            seconds = perf_counter() - start
            total += seconds
            if policy == "learned":
                now = "   ".join(f"{n}: {backend(f, work[n])}" for n, f in parts.items())
                new = runtime.compilations[compiled:]
                note = f"   <- compiled here ({sum(new) * 1e3:.0f} ms)" if new else ""
                print(f"  {label} {first + 1:>7,}-{last:<7,} {seconds * 1e3:7.1f} ms   {now}{note}",
                      flush=True)
    print(f"TOTAL {total}")


def run(scene, policy):
    env = {**os.environ, **{k: "1" for k in THREADS}}
    command = [sys.executable, __file__, "--scene", scene, "--policy", policy]
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, text=True) as process:
        for line in process.stdout:
            if line.startswith("TOTAL"):
                total = float(line.split()[1])
            else:
                print(line, end="", flush=True)
    if process.returncode:
        sys.exit(process.returncode)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("--scene", choices=SCENES)
    parser.add_argument("--policy", choices=("numpy", "jit", "learned"))
    args = parser.parse_args()
    if args.scene and args.policy:
        return play(args.scene, args.policy)
    for scene in [args.scene] if args.scene else SCENES:
        print(f"\n=== {scene}. {SCENES[scene]} ===")
        if not args.no_wait:
            input("Press Enter to start ")
        totals = {"Our runtime": run(scene, "learned"), "Always NumPy": run(scene, "numpy"),
                  "Always Numba": run(scene, "jit")}
        print()
        for name, seconds in totals.items():
            bar = "#" * max(1, round(40 * seconds / max(totals.values())))
            print(f"  {name:<13}{seconds:7.3f} s  {bar}")


if __name__ == "__main__":
    main()
