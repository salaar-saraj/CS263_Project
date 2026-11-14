"""End-to-end runs of AdaptiveRuntime on workloads outside the training set.

Each (workload, call count N, strategy, trial) runs in its own fresh process,
so JIT starts cold. A process times planning (adaptive only) plus N calls.
Strategies: adaptive (cost model picks), numpy, jit. Workloads use densities
absent from the sweep (E/V = 5, 25), sizes outside the training range
(V = 30, 3e6), and call counts near each predicted break-even, where a wrong
prediction is costly. Graph seeds differ from the sweep's. The model is the
one fitted by benchmarks.evaluate on the training split only.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median
from time import perf_counter
import numpy as np

WORKLOADS = [  # (operation, nodes, average degree)
    ("aggregate", 30, 10),            # below training range
    ("aggregate", 30_000, 5), ("aggregate", 30_000, 25),
    ("aggregate", 300_000, 5), ("aggregate", 300_000, 25),
    ("aggregate", 3_000_000, 2), ("aggregate", 3_000_000, 10),  # above training range
    ("degree", 300_000, 10),
]
BASE_CALLS = (1, 10, 100, 1000)
STRATEGIES = ("adaptive", "numpy", "jit")
MAX_PREDICTED_SECONDS = 15.0  # skip cases whose slower fixed strategy would exceed this
SEED_OFFSET = 100
THREAD_ENV = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                               "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")}


def worker(op, nodes, edges, calls, strategy, seed, model_path):
    from graph_runtime.costmodel import CostModel
    from graph_runtime.graph import random_graph
    from graph_runtime.kernels import KERNELS
    from graph_runtime.runtime import AdaptiveRuntime
    graph = random_graph(nodes, edges, seed=seed)
    args = (graph.indptr, graph.indices)
    if op == "aggregate":
        args += (np.random.default_rng(seed + 1).random(nodes),)
    runtime = AdaptiveRuntime(CostModel.load(model_path))
    start = perf_counter()
    fn = runtime.plan(op, graph, calls) if strategy == "adaptive" else KERNELS[op][strategy]
    for _ in range(calls):
        result = fn(*args)
    elapsed = perf_counter() - start
    np.testing.assert_allclose(result, KERNELS[op]["numpy"](*args))
    backend = runtime.decisions[0].backend if strategy == "adaptive" else strategy
    print("RESULT " + json.dumps(dict(total_seconds=elapsed, backend=backend)))


def cases(model):
    from benchmarks.evaluate import predicted_break_even
    for op, nodes, degree in WORKLOADS:
        edges = nodes * degree
        cost = model.estimate(op, nodes, edges)
        calls = set(BASE_CALLS)
        if (be := predicted_break_even(cost)) is not None:
            calls |= {max(1, be // 2), be * 2}
        for n in sorted(calls):
            slowest = max(n * cost.numpy_seconds, cost.compile_seconds + n * cost.jit_seconds)
            if slowest <= MAX_PREDICTED_SECONDS:
                yield op, nodes, edges, n, be


def report(path, out):
    groups = defaultdict(lambda: defaultdict(list))
    backends = {}
    with path.open() as file:
        for r in csv.DictReader(file):
            key = (r["operation"], int(r["nodes"]), int(r["edges"]), int(r["calls"]))
            groups[key][r["strategy"]].append(float(r["total_seconds"]))
            if r["strategy"] == "adaptive":
                backends[key] = r["backend"]
    lines = ["| op | V | E | N | NumPy | JIT | adaptive | picked | best | adaptive vs best |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    ratios = {s: [] for s in STRATEGIES}
    correct = 0
    for key in sorted(groups):
        t = {s: median(v) for s, v in groups[key].items()}
        best = min(("numpy", "jit"), key=t.get)
        oracle = t[best]
        for s in STRATEGIES:
            ratios[s].append(t[s] / oracle)
        correct += backends[key] == best
        op, nodes, edges, n = key
        mark = "✓" if backends[key] == best else "✗"
        lines.append(f"| {op} | {nodes:,} | {edges:,} | {n:,} | {t['numpy']:.4g} s | "
                     f"{t['jit']:.4g} s | {t['adaptive']:.4g} s | {backends[key]} {mark} | "
                     f"{best} | {t['adaptive'] / oracle:.2f}x |")
    lines += ["", f"Adaptive picked the faster backend in {correct}/{len(groups)} cases.", "",
              "| Strategy | time vs best (geo. mean) | worst case |", "|---|---|---|"]
    lines += [f"| {s} | {geometric_mean(r):.2f}x | {max(r):.2f}x |" for s, r in ratios.items()]
    text = "\n".join(lines) + "\n"
    out.write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("results/evaluation/costmodel.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/endtoend"))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--worker", nargs=6, metavar=("OP", "V", "E", "N", "STRATEGY", "SEED"))
    args = parser.parse_args()
    if args.worker:
        op, nodes, edges, calls, strategy, seed = args.worker
        return worker(op, int(nodes), int(edges), int(calls), strategy, int(seed), args.model)

    from graph_runtime.costmodel import CostModel
    model = CostModel.load(args.model)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = args.out_dir / "results.csv"
    done = set()
    if output.exists():
        with output.open() as file:
            done = {(r["operation"], int(r["nodes"]), int(r["edges"]), int(r["calls"]),
                     r["strategy"], int(r["trial"])) for r in csv.DictReader(file)}
    runs = [(*c, s, t) for c in cases(model) for t in range(args.trials) for s in STRATEGIES]
    env = {**os.environ, **THREAD_ENV}
    fields = ["operation", "nodes", "edges", "calls", "predicted_break_even", "strategy",
              "trial", "total_seconds", "backend"]
    for i, (op, nodes, edges, n, be, strategy, trial) in enumerate(runs, 1):
        if (op, nodes, edges, n, strategy, trial) in done:
            continue
        cmd = [sys.executable, "-m", "benchmarks.endtoend", "--model", str(args.model),
               "--worker", op, str(nodes), str(edges), str(n), strategy, str(SEED_OFFSET + trial)]
        out = subprocess.run(cmd, env=env, check=True, capture_output=True, text=True).stdout
        result = json.loads(out.split("RESULT ", 1)[1])
        print(f"[{i}/{len(runs)}] {op} V={nodes} E={edges} N={n} {strategy}: "
              f"{result['total_seconds']:.4g} s ({result['backend']})", flush=True)
        new_file = not output.exists()
        with output.open("a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            if new_file:
                writer.writeheader()
            writer.writerow(dict(operation=op, nodes=nodes, edges=edges, calls=n,
                                 predicted_break_even=be, strategy=strategy, trial=trial, **result))
    report(output, args.out_dir / "report.md")


if __name__ == "__main__":
    main()
