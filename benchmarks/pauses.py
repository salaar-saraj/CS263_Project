"""Longest single-call pause: inline vs background (process or thread) compilation.

Total time is not the only cost of compiling: the call that compiles blocks
the program, which matters for latency-sensitive code. Each run times every
call in a fresh process (empty NUMBA_CACHE_DIR) and records the total and the
longest call. Per-call timing adds the same small overhead to every strategy.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np

WORKLOADS = [("aggregate", 30_000, 5, 1000), ("aggregate", 300_000, 5, 100),
             ("aggregate", 300_000, 25, 100)]  # (op, nodes, degree, calls)
STRATEGIES = ("numpy", "jit", "ski", "bg-ski", "bgt-ski")
THREAD_ENV = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                               "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")}


def worker(op, nodes, edges, calls, strategy, seed, model_path):
    from graph_runtime.costmodel import CostModel
    from graph_runtime.graph import random_graph
    from graph_runtime.kernels import KERNELS
    from graph_runtime.runtime import OnlineRuntime
    graph = random_graph(nodes, edges, seed=seed)
    args = (graph.indptr, graph.indices, np.random.default_rng(seed + 1).random(nodes))
    online = None
    if strategy in ("ski", "bg-ski", "bgt-ski"):
        mode = {"ski": False, "bg-ski": "process", "bgt-ski": "thread"}[strategy]
        online = OnlineRuntime(CostModel.load(model_path), background=mode)
    times = []
    start = perf_counter()
    fn = online.kernel(op, graph) if online else KERNELS[op][strategy]
    for _ in range(calls):
        t = perf_counter()
        fn(*args)
        times.append(perf_counter() - t)
    total = perf_counter() - start
    if online:
        online.close()
    print("RESULT " + json.dumps(dict(total=total, max_pause=max(times))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("results/costmodel_quick.json"))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--out-dir", type=Path, default=Path("results/pauses"))
    parser.add_argument("--worker", nargs=6)
    args = parser.parse_args()
    if args.worker:
        op, nodes, edges, calls, strategy, seed = args.worker
        return worker(op, int(nodes), int(edges), int(calls), strategy, int(seed), args.model)
    results = defaultdict(list)
    for op, nodes, degree, calls in WORKLOADS:
        for trial in range(args.trials):
            for strategy in STRATEGIES:
                cmd = [sys.executable, "-m", "benchmarks.pauses", "--model", str(args.model),
                       "--worker", op, str(nodes), str(nodes * degree), str(calls), strategy,
                       str(200 + trial)]
                with tempfile.TemporaryDirectory() as cache:
                    env = {**os.environ, **THREAD_ENV, "NUMBA_CACHE_DIR": cache}
                    out = subprocess.run(cmd, env=env, check=True, capture_output=True,
                                         text=True).stdout
                results[(op, nodes, nodes * degree, calls, strategy)].append(
                    json.loads(out.split("RESULT ", 1)[1]))
    lines = ["| V | E | N | strategy | total | longest single call |", "|---|---|---|---|---|---|"]
    for (op, nodes, edges, calls, strategy), rs in results.items():
        lines.append(f"| {nodes:,} | {edges:,} | {calls:,} | {strategy} | "
                     f"{median(r['total'] for r in rs) * 1e3:.0f} ms | "
                     f"{median(r['max_pause'] for r in rs) * 1e3:.1f} ms |")
    text = "\n".join(lines) + "\n"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "report.md").write_text(text)
    (args.out_dir / "results.json").write_text(json.dumps(
        [dict(operation=k[0], nodes=k[1], edges=k[2], calls=k[3], strategy=k[4], runs=rs)
         for k, rs in results.items()], indent=1))
    print(text)


if __name__ == "__main__":
    main()
