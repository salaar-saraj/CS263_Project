"""Anatomy of JIT compile cost: one-time Numba setup vs per-kernel compilation.

Each condition runs in a fresh process and times first calls in a fixed order:
  cold        aggregate alone (what the cost model calls its compile cost)
  warmed      a trivial @njit function first, then aggregate
  deg->agg    degree, then aggregate
  agg->deg    aggregate, then degree
The trivial function isolates Numba's one-time setup (it compiles almost
nothing). Comparing orders shows whether compile costs add up across kernels.
"""
import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

CONDITIONS = {"cold": ["aggregate"], "warmed": ["trivial", "aggregate"],
              "deg->agg": ["degree", "aggregate"], "agg->deg": ["aggregate", "degree"]}
THREAD_ENV = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                               "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")}


def worker(condition):
    start = perf_counter()
    import numba
    import numpy as np
    timings = {"import numba": perf_counter() - start}
    from graph_runtime.kernels import KERNELS
    from graph_runtime.background import signature_args

    @numba.njit
    def trivial(x):
        return x + 1
    for step in CONDITIONS[condition]:
        fn, args = ((trivial, (1,)) if step == "trivial"
                    else (KERNELS[step]["jit"], signature_args(step)))
        start = perf_counter()
        fn(*args)  # tiny inputs: the call is almost entirely compilation
        timings[step] = perf_counter() - start
    print("RESULT " + json.dumps(timings))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("results/anatomy"))
    parser.add_argument("--worker")
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    results = defaultdict(list)
    env = {**os.environ, **THREAD_ENV}
    for trial in range(args.trials):
        for condition in CONDITIONS:
            out = subprocess.run([sys.executable, "-m", "benchmarks.anatomy", "--worker", condition],
                                 env=env, check=True, capture_output=True, text=True).stdout
            results[condition].append(json.loads(out.split("RESULT ", 1)[1]))
    lines = ["| condition | " + " | ".join(["import numba", "1st compile", "2nd compile"])
             + " | total compile |", "|---|---|---|---|---|"]
    for condition, runs in results.items():
        steps = CONDITIONS[condition]
        cells = [f"{median(r['import numba'] for r in runs) * 1e3:.0f} ms"]
        for i in range(2):
            cells.append(f"{steps[i]} {median(r[steps[i]] for r in runs) * 1e3:.0f} ms"
                         if i < len(steps) else "–")
        total = median(sum(r[s] for s in steps) for r in runs)
        lines.append(f"| {condition} | " + " | ".join(cells) + f" | {total * 1e3:.0f} ms |")
    text = "\n".join(lines) + "\n"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "report.md").write_text(text)
    (args.out_dir / "results.json").write_text(json.dumps(results, indent=1))
    print(text)


if __name__ == "__main__":
    main()
