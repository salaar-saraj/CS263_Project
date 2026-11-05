"""Single-workload measurement; invoke in a fresh process for cold JIT.

Each backend runs up to --max-calls times from a cold start (stopping early once
--budget seconds elapse). Cumulative totals at CHECKPOINTS are prefix sums of
that one call sequence, so one process yields totals for every call count.
Results are appended to --output.
"""
import argparse
import csv
import tracemalloc
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from graph_runtime.graph import random_graph
from graph_runtime.kernels import KERNELS

CHECKPOINTS = (1, 10, 100, 1000)
MIN_CALLS = 3


def call_times(fn, args, max_calls, budget):
    """Per-call durations, first call included."""
    times = []
    start = last = perf_counter()
    while len(times) < max_calls and (len(times) < MIN_CALLS or last - start < budget):
        fn(*args)
        now = perf_counter()
        times.append(now - last)
        last = now
    return times


def peak_bytes(fn, args):
    """Peak traced allocation during one call (NumPy reports to tracemalloc)."""
    tracemalloc.start()
    fn(*args)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operation", choices=KERNELS, default="aggregate")
    parser.add_argument("--nodes", type=int, default=1000)
    parser.add_argument("--edges", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--max-calls", type=int, default=1000)
    parser.add_argument("--budget", type=float, default=3.0, help="seconds per backend")
    parser.add_argument("--backends", nargs="+", default=["jit", "numpy", "python"])
    parser.add_argument("--output", type=Path, default=Path("results/benchmark.csv"))
    args = parser.parse_args()
    if args.max_calls < MIN_CALLS:
        parser.error(f"--max-calls must be at least {MIN_CALLS}")
    kernels = KERNELS[args.operation]
    if unknown := set(args.backends) - set(kernels):
        parser.error(f"unknown backends: {sorted(unknown)}")

    graph = random_graph(args.nodes, args.edges, seed=args.seed)
    inputs = (graph.indptr, graph.indices)
    if args.operation == "aggregate":
        inputs += (np.random.default_rng(args.seed + 1).random(args.nodes),)

    # JIT first: nothing else may trigger compilation before its cold call.
    order = sorted(args.backends, key=lambda b: b != "jit")
    timings = {b: call_times(kernels[b], inputs, args.max_calls, args.budget) for b in order}

    # Correctness after timing, which would otherwise warm the JIT.
    reference = kernels["python" if "python" in order else "numpy"](*inputs)
    for b in order:
        np.testing.assert_allclose(kernels[b](*inputs), reference)

    rows = []
    for backend in order:
        times = timings[backend]
        warm = times[1:]
        cumulative = np.cumsum(times)
        row = dict(operation=args.operation, nodes=args.nodes, edges=args.edges,
                   seed=args.seed, trial=args.trial, backend=backend, calls_run=len(times),
                   first_call_seconds=times[0], steady_median_seconds=median(warm),
                   steady_min_seconds=min(warm),
                   peak_bytes=peak_bytes(kernels[backend], inputs))
        for n in CHECKPOINTS:
            row[f"total_{n}_seconds"] = cumulative[n - 1] if n <= len(times) else ""
        rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    new_file = not args.output.exists() or args.output.stat().st_size == 0
    with args.output.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        if new_file:
            writer.writeheader()
        writer.writerows(rows)
    print(f"{args.operation} V={args.nodes} E={args.edges} trial={args.trial}: "
          + ", ".join(f"{r['backend']} {r['steady_median_seconds']:.2e}s" for r in rows))


if __name__ == "__main__":
    main()
