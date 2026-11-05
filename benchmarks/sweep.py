"""Run benchmarks.run over a workload grid, one fresh process per workload.

Runs serially (concurrent runs would perturb timings). Workloads already in the
output CSV are skipped, so an interrupted sweep can be resumed.
"""
import argparse
import csv
import itertools
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

GRIDS = {
    "quick": dict(nodes=[100, 1_000, 10_000], degrees=[2, 10], trials=2),
    "full": dict(nodes=[100, 1_000, 10_000, 100_000, 1_000_000], degrees=[2, 10, 50], trials=5),
}
PYTHON_MAX_EDGES = 1_000_000  # the pure-Python baseline is too slow beyond this
THREAD_ENV = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                               "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")}


def shell(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def metadata():
    import numba
    import numpy
    return dict(
        timestamp=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
        numpy=numpy.__version__, numba=numba.__version__, platform=platform.platform(),
        machine=platform.machine(), cpu_count=os.cpu_count(),
        cpu=shell(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor(),
        memory_bytes=shell(["sysctl", "-n", "hw.memsize"]),
        git_commit=shell(["git", "rev-parse", "HEAD"]), thread_env=THREAD_ENV)


def completed(path):
    if not path.exists():
        return set()
    with path.open() as file:
        return {(r["operation"], int(r["nodes"]), int(r["edges"]), int(r["trial"]))
                for r in csv.DictReader(file)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", choices=GRIDS, default="quick")
    parser.add_argument("--operations", nargs="+", default=["degree", "aggregate"])
    parser.add_argument("--max-calls", type=int, default=1000)
    parser.add_argument("--budget", type=float, default=3.0)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    out_dir = args.out_dir or Path("results") / f"sweep_{args.grid}"
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / "results.csv"
    (out_dir / "metadata.json").write_text(json.dumps(metadata(), indent=2) + "\n")

    grid = GRIDS[args.grid]
    done = completed(output)
    workloads = list(itertools.product(args.operations, grid["nodes"], grid["degrees"],
                                       range(grid["trials"])))
    env = {**os.environ, **THREAD_ENV}
    for i, (op, nodes, degree, trial) in enumerate(workloads, 1):
        edges = nodes * degree
        if (op, nodes, edges, trial) in done:
            continue
        backends = ["jit", "numpy"] + (["python"] if edges <= PYTHON_MAX_EDGES else [])
        cmd = [sys.executable, "-m", "benchmarks.run", "--operation", op,
               "--nodes", str(nodes), "--edges", str(edges), "--seed", str(trial),
               "--trial", str(trial), "--max-calls", str(args.max_calls),
               "--budget", str(args.budget), "--output", str(output),
               "--backends", *backends]
        print(f"[{i}/{len(workloads)}] ", end="", flush=True)
        subprocess.run(cmd, env=env, check=True)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
