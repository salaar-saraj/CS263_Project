"""Single-workload measurement; invoke in a fresh process for cold JIT."""
import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from graph_runtime.graph import random_graph
from graph_runtime.kernels import KERNELS


def timed(fn, args, calls=1):
    start = perf_counter()
    for _ in range(calls):
        fn(*args)
    return perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=1000)
    parser.add_argument("--edges", type=int, default=10000)
    parser.add_argument("--calls", type=int, default=10)
    parser.add_argument("--operation", choices=KERNELS, default="aggregate")
    parser.add_argument("--output", type=Path, default=Path("results/benchmark.csv"))
    args = parser.parse_args()
    if args.calls < 1:
        parser.error("--calls must be positive")
    graph = random_graph(args.nodes, args.edges)
    inputs = (graph.indptr, graph.indices)
    if args.operation == "aggregate":
        inputs += (np.random.default_rng(1).random(args.nodes),)
    kernels = KERNELS[args.operation]
    # Measure before correctness checks, which would warm the JIT.
    first_call = timed(kernels["jit"], inputs)
    reference = kernels["python"](*inputs)
    for fn in kernels.values():
        np.testing.assert_allclose(fn(*inputs), reference)
    rows = []
    for backend, fn in kernels.items():
        steady = median(timed(fn, inputs) for _ in range(7))
        warm_total = timed(fn, inputs, args.calls)
        rows.append(dict(operation=args.operation, nodes=args.nodes, edges=args.edges,
                         calls=args.calls, backend=backend, steady_seconds=steady,
                         warm_total_seconds=warm_total,
                         first_jit_call_seconds=first_call if backend == "jit" else "",
                         estimated_compile_seconds=max(0, first_call - steady) if backend == "jit" else ""))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Correctness passed. Wrote {args.output}")


if __name__ == "__main__":
    main()
