"""End-to-end runs of AdaptiveRuntime on workloads outside the training set.

Each (workload, call count N, strategy, trial) runs in its own fresh process,
so JIT starts cold. A process times planning (adaptive only) plus N calls.
Strategies: adaptive (cost model picks), numpy, jit. Workloads use densities
absent from the sweep (E/V = 5, 25), sizes outside the training range
(V = 30, 3e6), and call counts near each predicted break-even, where a wrong
prediction is costly. Graph seeds differ from the sweep's. The model is the
one fitted by benchmarks.evaluate on the training split only.

`--suite online` instead runs policies that are not told N: ski-rental
(switch to JIT at the cost model's threshold) and fixed call-count thresholds
(counter-100, counter-1000), plus the fixed backends for reference.
bg-ski is ski rental with background compilation in a child process
(OnlineRuntime(background="process")); bgt-ski compiles in a background thread.
The online suite uses the quick-calibrated model (graph_runtime.calibrate),
which includes background-compilation costs. Every process gets an empty
NUMBA_CACHE_DIR, so no run can reuse code compiled by another.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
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
SUITES = {
    "endtoend": dict(workloads=WORKLOADS, calls=(1, 10, 100, 1000), break_even_calls=True,
                     strategies=("adaptive", "numpy", "jit"),
                     model=Path("results/evaluation/costmodel.json")),
    # Robustness to a miscalibrated model: run once per model (e.g. one whose
    # NumPy latency coefficients are scaled), each with its own --out-dir.
    "sensitivity": dict(workloads=[("aggregate", 30_000, 5), ("aggregate", 300_000, 5),
                                   ("aggregate", 300_000, 25)],
                        calls=(10, 30, 100), break_even_calls=False,
                        strategies=("numpy", "jit", "ski", "ski-meas"),
                        model=Path("results/costmodel_quick.json")),
    "online": dict(workloads=[("aggregate", 30, 10), ("aggregate", 30_000, 5),
                              ("aggregate", 300_000, 5), ("aggregate", 300_000, 25),
                              ("degree", 300_000, 10)],
                   calls=(1, 10, 100, 1000, 10_000), break_even_calls=False,
                   strategies=("numpy", "jit", "ski", "bg-ski", "bgt-ski", "counter-100",
                               "counter-1000"),
                   model=Path("results/costmodel_quick.json")),
}
MAX_PREDICTED_SECONDS = 15.0  # skip cases whose slower fixed strategy would exceed this
SEED_OFFSET = 100
THREAD_ENV = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                               "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")}


def worker(op, nodes, edges, calls, strategy, seed, model_path):
    from graph_runtime.costmodel import CostModel
    from graph_runtime.graph import random_graph
    from graph_runtime.kernels import CACHED_JIT, KERNELS
    from graph_runtime.runtime import AdaptiveRuntime, OnlineRuntime
    graph = random_graph(nodes, edges, seed=seed)
    args = (graph.indptr, graph.indices)
    if op == "aggregate":
        args += (np.random.default_rng(seed + 1).random(nodes),)
    model = CostModel.load(model_path)
    runtime = AdaptiveRuntime(model)
    online = None
    if strategy == "ski":
        online = OnlineRuntime(model)
    elif strategy == "bg-ski":
        online = OnlineRuntime(model, background="process")
    elif strategy == "bgt-ski":
        online = OnlineRuntime(model, background="thread")
    elif strategy == "ski-meas":
        online = OnlineRuntime(model, measure=True)
    elif strategy.startswith("counter-"):
        online = OnlineRuntime(model, fixed_threshold=int(strategy.split("-")[1]))
    start = perf_counter()
    if strategy == "adaptive":
        fn = runtime.plan(op, graph, calls)
    elif online:
        fn = online.kernel(op, graph)
    else:
        fn = KERNELS[op][strategy]
    for _ in range(calls):
        result = fn(*args)
    elapsed = perf_counter() - start
    if online:
        online.close()  # stop an unfinished compiler before the next run starts
    np.testing.assert_allclose(result, KERNELS[op]["numpy"](*args))
    if strategy == "adaptive":
        backend = runtime.decisions[0].backend
    elif online:
        compiled = KERNELS[op]["jit"].signatures or CACHED_JIT[op].signatures
        backend = "jit" if compiled else "numpy"  # backend at the end
    else:
        backend = strategy
    print("RESULT " + json.dumps(dict(total_seconds=elapsed, backend=backend)))


def cases(model, suite):
    from benchmarks.evaluate import predicted_break_even
    for op, nodes, degree in suite["workloads"]:
        edges = nodes * degree
        cost = model.estimate(op, nodes, edges)
        calls = set(suite["calls"])
        be = predicted_break_even(cost)
        if suite["break_even_calls"] and be is not None:
            calls |= {max(1, be // 2), be * 2}
        for n in sorted(calls):
            slowest = max(n * cost.numpy_seconds, cost.compile_seconds + n * cost.jit_seconds)
            if slowest <= MAX_PREDICTED_SECONDS:
                yield op, nodes, edges, n, be


def report(path, out, strategies):
    groups = defaultdict(lambda: defaultdict(list))
    backends = {}
    with path.open() as file:
        for r in csv.DictReader(file):
            key = (r["operation"], int(r["nodes"]), int(r["edges"]), int(r["calls"]))
            groups[key][r["strategy"]].append(float(r["total_seconds"]))
            if r["strategy"] == "adaptive":
                backends[key] = r["backend"]
    ratios = {s: [] for s in strategies}
    spreads = {s: [] for s in strategies}  # (max - min) / median over trials
    lines = ["| op | V | E | N | " + " | ".join(strategies) + " | best fixed |",
             "|---" * (5 + len(strategies)) + "|"]
    correct = 0
    for key in sorted(groups):
        t = {s: median(v) for s, v in groups[key].items()}
        best = min(("numpy", "jit"), key=t.get)
        for s in strategies:
            ratios[s].append(t[s] / t[best])
            v = groups[key][s]
            spreads[s].append((max(v) - min(v)) / t[s])
        op, nodes, edges, n = key
        cells = [f"{t[s]:.4g} s ({t[s] / t[best]:.2f}x)" for s in strategies]
        if "adaptive" in strategies:
            correct += backends[key] == best
            cells[0] += " ✓" if backends[key] == best else " ✗"
        lines.append(f"| {op} | {nodes:,} | {edges:,} | {n:,} | " + " | ".join(cells)
                     + f" | {best} |")
    if "adaptive" in strategies:
        lines += ["", f"Adaptive picked the faster backend in {correct}/{len(groups)} cases."]
    lines += ["", "| Strategy | time vs best fixed (geo. mean) | worst case "
              "| trial spread (median / worst) |", "|---|---|---|---|"]
    lines += [f"| {s} | {geometric_mean(r):.2f}x | {max(r):.2f}x | "
              f"{median(spreads[s]):.0%} / {max(spreads[s]):.0%} |" for s, r in ratios.items()]
    text = "\n".join(lines) + "\n"
    out.write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="default: the suite's model")
    parser.add_argument("--suite", choices=SUITES, default="endtoend")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--max-seconds", type=float, default=float("inf"),
                        help="stop starting new runs after this long (rerun to resume)")
    parser.add_argument("--worker", nargs=6, metavar=("OP", "V", "E", "N", "STRATEGY", "SEED"))
    args = parser.parse_args()
    if args.worker:
        op, nodes, edges, calls, strategy, seed = args.worker
        return worker(op, int(nodes), int(edges), int(calls), strategy, int(seed), args.model)

    from graph_runtime.costmodel import CostModel
    suite = SUITES[args.suite]
    args.model = args.model or suite["model"]
    model = CostModel.load(args.model)
    out_dir = args.out_dir or Path("results") / args.suite
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / "results.csv"
    done = set()
    if output.exists():
        with output.open() as file:
            done = {(r["operation"], int(r["nodes"]), int(r["edges"]), int(r["calls"]),
                     r["strategy"], int(r["trial"])) for r in csv.DictReader(file)}
    runs = [(*c, s, t) for c in cases(model, suite) for t in range(args.trials)
            for s in suite["strategies"]]
    started = perf_counter()
    env = {**os.environ, **THREAD_ENV}
    fields = ["operation", "nodes", "edges", "calls", "predicted_break_even", "strategy",
              "trial", "total_seconds", "backend"]
    for i, (op, nodes, edges, n, be, strategy, trial) in enumerate(runs, 1):
        if (op, nodes, edges, n, strategy, trial) in done:
            continue
        if perf_counter() - started > args.max_seconds:
            print(f"Stopped after {args.max_seconds:.0f} s; rerun to resume.")
            return
        cmd = [sys.executable, "-m", "benchmarks.endtoend", "--model", str(args.model),
               "--worker", op, str(nodes), str(edges), str(n), strategy, str(SEED_OFFSET + trial)]
        with tempfile.TemporaryDirectory() as cache:
            out = subprocess.run(cmd, env={**env, "NUMBA_CACHE_DIR": cache}, check=True,
                                 capture_output=True, text=True).stdout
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
    report(output, out_dir / "report.md", suite["strategies"])


if __name__ == "__main__":
    main()
