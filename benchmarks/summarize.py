"""Summarize a sweep CSV: medians over trials, break-even calls, winners.

Break-even is the smallest call count where cold JIT total beats NumPy, from
first-call and steady medians. Winners use measured cumulative totals where a
run reached the checkpoint and first + (n-1) * steady extrapolation otherwise
(marked *).
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

CHECKPOINTS = (1, 10, 100, 1000)


def load(path):
    groups = defaultdict(list)
    with path.open() as file:
        for r in csv.DictReader(file):
            groups[(r["operation"], int(r["nodes"]), int(r["edges"]), r["backend"])].append(r)
    return groups


def total(rows, n):
    """Median total for n calls over trials, and whether any was extrapolated."""
    values, extrapolated = [], False
    for r in rows:
        if r[f"total_{n}_seconds"]:
            values.append(float(r[f"total_{n}_seconds"]))
        else:
            extrapolated = True
            values.append(float(r["first_call_seconds"])
                          + (n - 1) * float(r["steady_median_seconds"]))
    return median(values), extrapolated


def break_even(jit, numpy):
    first = lambda rows: median(float(r["first_call_seconds"]) for r in rows)
    steady = lambda rows: median(float(r["steady_median_seconds"]) for r in rows)
    gain = steady(numpy) - steady(jit)
    if gain <= 0:
        return "never"
    return str(max(1, math.floor(1 + (first(jit) - first(numpy)) / gain) + 1))


def spread(rows):
    """Trial-to-trial range of steady latency, relative to the median."""
    values = [float(r["steady_median_seconds"]) for r in rows]
    return (max(values) - min(values)) / median(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    groups = load(args.csv)
    workloads = sorted({k[:3] for k in groups})
    header = ["op", "V", "E", "py us", "np us", "jit us", "compile ms",
              "np/jit", "np spread", "jit spread", "break-even"] + [f"win@{n}" for n in CHECKPOINTS]
    print(" | ".join(header))
    print(" | ".join("---" for _ in header))
    for op, nodes, edges in workloads:
        rows = {b: groups.get((op, nodes, edges, b)) for b in ("python", "numpy", "jit")}
        us = {b: median(float(r["steady_median_seconds"]) for r in v) * 1e6
              for b, v in rows.items() if v}
        compile_ms = median(float(r["first_call_seconds"]) - float(r["steady_median_seconds"])
                            for r in rows["jit"]) * 1e3
        winners = []
        for n in CHECKPOINTS:
            totals = {b: total(v, n) for b, v in rows.items() if v}
            best = min(totals, key=lambda b: totals[b][0])
            winners.append(best + ("*" if totals[best][1] else ""))
        print(" | ".join([op, f"{nodes:,}", f"{edges:,}",
                          f"{us['python']:.1f}" if "python" in us else "-",
                          f"{us['numpy']:.1f}", f"{us['jit']:.1f}", f"{compile_ms:.0f}",
                          f"{us['numpy'] / us['jit']:.1f}x",
                          f"{spread(rows['numpy']):.0%}", f"{spread(rows['jit']):.0%}",
                          break_even(rows["jit"], rows["numpy"]), *winners]))


if __name__ == "__main__":
    main()
