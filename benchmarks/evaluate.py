"""Fit the cost model on training workloads and evaluate the selector on held-out ones.

Split: graph sizes V in TRAIN_NODES with trials TRAIN_TRIALS calibrate; sizes in
TEST_NODES with trials TEST_TRIALS evaluate, so no test timing is used for
fitting. Evaluation replays measured cold totals: for each held-out workload and
call count, the selector's chosen backend is charged that backend's measured
total plus the selector's own planning overhead, and compared with always-NumPy,
always-JIT, and the per-workload oracle (best of NumPy and JIT).
"""
import argparse
import math
from pathlib import Path
from statistics import geometric_mean, median
from time import perf_counter
import numpy as np
from benchmarks.summarize import CHECKPOINTS, total
from graph_runtime.costmodel import CostModel, read_rows
from graph_runtime.graph import random_graph
from graph_runtime.runtime import AdaptiveRuntime
from graph_runtime.selector import choose_backend

TRAIN_NODES, TRAIN_TRIALS = {100, 10_000, 1_000_000}, {0, 1, 2}
TEST_NODES, TEST_TRIALS = {1_000, 100_000}, {3, 4}
BACKENDS = ("numpy", "jit")


def planning_overhead(model):
    runtime = AdaptiveRuntime(model)
    graph = random_graph(1000, 10_000)
    runtime.plan("aggregate", graph, 10)
    samples = []
    for _ in range(1000):
        start = perf_counter()
        runtime.plan("aggregate", graph, 10)
        samples.append(perf_counter() - start)
    return median(samples)


def predicted_break_even(cost):
    gain = cost.numpy_seconds - cost.jit_seconds
    return math.floor(cost.compile_seconds / gain) + 1 if gain > 0 else None


def measured_break_even(by_backend):
    first = {b: median(float(r["first_call_seconds"]) for r in by_backend[b]) for b in BACKENDS}
    steady = {b: median(float(r["steady_median_seconds"]) for r in by_backend[b]) for b in BACKENDS}
    gain = steady["numpy"] - steady["jit"]
    return math.floor(1 + (first["jit"] - first["numpy"]) / gain) + 1 if gain > 0 else None


def fmt_calls(n):
    return "never" if n is None else f"{n:,}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path("results/sweep_full/results.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/evaluation"))
    parser.add_argument("--model", type=Path,
                        help="evaluate this saved model instead of fitting on the training split")
    args = parser.parse_args()
    rows = [r for r in read_rows(args.csv) if r["backend"] in BACKENDS]
    train = [r for r in rows if int(r["nodes"]) in TRAIN_NODES and int(r["trial"]) in TRAIN_TRIALS]
    test = [r for r in rows if int(r["nodes"]) in TEST_NODES and int(r["trial"]) in TEST_TRIALS]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.model:
        model = CostModel.load(args.model)
    else:
        model = CostModel.fit(train)
        model.save(args.out_dir / "costmodel.json")
    overhead = planning_overhead(model)

    groups = {}
    for r in test:
        groups.setdefault((r["operation"], int(r["nodes"]), int(r["edges"])), {}) \
              .setdefault(r["backend"], []).append(r)

    source = (f"Model: {args.model}" if args.model else
              f"Train: V in {sorted(TRAIN_NODES)}, trials {sorted(TRAIN_TRIALS)} ({len(train)} rows).")
    lines = [f"{source} Test: V in {sorted(TEST_NODES)}, trials "
             f"{sorted(TEST_TRIALS)} ({len(test)} rows).",
             f"Fitted compile cost: " + ", ".join(f"{op} {s * 1e3:.0f} ms"
                                                  for op, s in sorted(model.compile_seconds.items())),
             f"Selector planning overhead: {overhead * 1e6:.1f} us per decision.", ""]

    # Latency prediction error on held-out workloads.
    errors = {}
    for (op, nodes, edges), by_backend in groups.items():
        for b in BACKENDS:
            measured = median(float(r["steady_median_seconds"]) for r in by_backend[b])
            errors.setdefault((op, b), []).append(
                abs(model.predict(op, b, nodes, edges) - measured) / measured)
    lines += ["| Latency prediction error | median | worst |", "|---|---|---|"]
    lines += [f"| {op} / {b} | {median(e) * 100:.0f}% | {max(e) * 100:.0f}% |"
              for (op, b), e in sorted(errors.items())]

    # Per-workload decisions.
    lines += ["", "| op | V | E | break-even measured | break-even predicted | "
              + " | ".join(f"N={n}" for n in CHECKPOINTS) + " |",
              "|---" * (5 + len(CHECKPOINTS)) + "|"]
    ratios = {s: [] for s in ("selector", "always numpy", "always jit")}
    sums = {s: 0.0 for s in (*ratios, "oracle")}
    correct = 0
    for (op, nodes, edges), by_backend in sorted(groups.items()):
        cost = model.estimate(op, nodes, edges)
        cells = []
        for n in CHECKPOINTS:
            totals = {b: total(by_backend[b], n)[0] for b in BACKENDS}
            oracle = min(totals, key=totals.get)
            choice = choose_backend(cost, n)
            spent = {"selector": totals[choice] + overhead, "always numpy": totals["numpy"],
                     "always jit": totals["jit"], "oracle": totals[oracle]}
            for s, t in spent.items():
                sums[s] += t
                if s in ratios:
                    ratios[s].append(t / totals[oracle])
            correct += choice == oracle
            regret = spent["selector"] / totals[oracle]
            cells.append(f"{choice} ✓" if choice == oracle else f"{choice} ✗ ({regret:.2f}x)")
        lines.append(f"| {op} | {nodes:,} | {edges:,} | {fmt_calls(measured_break_even(by_backend))} "
                     f"| {fmt_calls(predicted_break_even(cost))} | " + " | ".join(cells) + " |")

    cases = len(ratios["selector"])
    lines += ["", f"Selector matched the oracle in {correct}/{cases} held-out cases.", "",
              "| Strategy | time vs oracle (geo. mean) | worst case | summed time |",
              "|---|---|---|---|"]
    lines += [f"| {s} | {geometric_mean(r):.2f}x | {max(r):.2f}x | {sums[s]:.2f} s |"
              for s, r in ratios.items()]
    lines.append(f"| oracle | 1.00x | 1.00x | {sums['oracle']:.2f} s |")
    report = "\n".join(lines) + "\n"
    (args.out_dir / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
