"""A graph neural network layer run N times, traced as it runs.

Each layer is two kernels: a custom message per edge (no library version, so Numba is
fast) and a dense layer, features @ weights (NumPy calls BLAS). No single backend suits both.

  run   each policy in fresh processes, clock read after up to 100 checkpoints
  plot  timeline.png (total time during one run), gnn.png (every N, against the best fixed
        choice), and a table of all results

Policies: numpy, jit, counter-100 and learned as in benchmarks.learned, plus `hand`, which
is told in advance to use Numba for the messages and NumPy for the dense layer.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
from benchmarks.learned import MODEL, WIDTH, kernels, make_args, make_caller, run_cases

POLICIES = ("numpy", "jit", "hand", "counter-100", "learned")
FIXED = ("numpy", "jit", "hand")
NODES = (1_000, 10_000)
LAYERS = (10, 30, 100, 300, 1_000, 3_000)
SHOWN = (10_000, 300)
STEPS = 100


def worker(r):
    import numpy as np
    from graph_runtime.costmodel import CostModel
    nodes, layers = int(r["name"]), r["calls"]
    indptr, indices, x = make_args("edge", nodes, r["trial"])
    weights = np.random.default_rng(r["trial"]).random((WIDTH, WIDTH))
    expected = kernels("linear")["numpy"](kernels("edge")["numpy"](indptr, indices, x), weights)
    caller = None if r["policy"] == "hand" else make_caller(r["policy"], CostModel.load(MODEL))
    marks = []
    start = perf_counter()
    if caller:
        edge, linear = caller("edge", (indptr, indices, x)), caller("linear", (x, weights))
    else:
        edge, linear = kernels("edge")["jit"], kernels("linear")["numpy"]
    for i in range(STEPS):
        for _ in range(layers * (i + 1) // STEPS - layers * i // STEPS):
            out = linear(edge(indptr, indices, x), weights)
        marks.append(perf_counter() - start)
    np.testing.assert_allclose(out, expected)
    compiled = [op for op in ("edge", "linear") if kernels(op)["jit"].signatures]
    print("RESULT " + json.dumps(dict(marks=marks, compiled=compiled)))


def load(path):
    """{(nodes, layers): {policy: [marks per trial]}}"""
    runs = defaultdict(lambda: defaultdict(list))
    for line in path.open():
        r = json.loads(line)
        runs[int(r["name"]), r["calls"]][r["policy"]].append(r["marks"])
    return runs


def plot(runs, out):
    import matplotlib.pyplot as plt
    from benchmarks import slide_figures  # noqa: F401  (sets the slide style)
    from benchmarks.plots import INK, INK_2, REF, SERIES
    style = {"numpy": ("Always NumPy", SERIES[0], "-"), "jit": ("Always Numba", SERIES[1], "-"),
             "hand": ("Hand-picked per kernel", SERIES[2], "-"),
             "counter-100": ("Compile after 100 calls", REF, "--"),
             "learned": ("Our runtime", INK, "-")}
    width = lambda p: 4 if p == "learned" else 2.5

    fig, ax = plt.subplots(figsize=(12, 6))
    for p in POLICIES:
        trials = sorted(runs[SHOWN][p], key=lambda m: m[-1])
        marks = [0.0] + trials[(len(trials) - 1) // 2]  # the median run
        name, color, dash = style[p]
        ax.plot([SHOWN[1] * i / STEPS for i in range(STEPS + 1)], marks, dash, color=color,
                label=f"{name}: {marks[-1]:.2f} s", lw=width(p))
    ax.set(xlabel=f"layers computed ({SHOWN[0]:,}-node graph)",
           ylabel="total time so far (seconds)", xlim=(0, SHOWN[1]), ylim=(0, None))
    ax.legend(frameon=False)
    fig.savefig(out / "timeline.png", dpi=200, bbox_inches="tight")

    total = {c: {p: median(m[-1] for m in t) for p, t in by.items()} for c, by in runs.items()}
    ratio = {c: {p: t[p] / min(t[f] for f in FIXED) for p in POLICIES} for c, t in total.items()}
    print("| nodes | layers | best fixed (s) | " + " | ".join(POLICIES) + " |\n" + "|---" * 8 + "|")
    for c in sorted(ratio):
        print(f"| {c[0]:,} | {c[1]:,} | {min(total[c][f] for f in FIXED):.4f} | "
              + " | ".join(f"{ratio[c][p]:.2f}x" for p in POLICIES) + " |")
    print("| worst | | | " + " | ".join(f"{max(r[p] for r in ratio.values()):.2f}x"
                                       for p in POLICIES) + " |")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True)
    for ax, nodes in zip(axes, NODES):
        for p in POLICIES:
            name, color, dash = style[p]
            ax.plot(LAYERS, [ratio[nodes, n][p] for n in LAYERS], "o" + dash, color=color,
                    label=name, lw=width(p), markersize=8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(LAYERS, [f"{n:,}" for n in LAYERS], fontsize=13)
        ax.set_yticks([1, 2, 5, 10, 20, 50, 100], [f"{v}×" for v in (1, 2, 5, 10, 20, 50, 100)])
        ax.minorticks_off()
        ax.set(title=f"{nodes:,} nodes", xlabel="layers computed")
    axes[0].set_ylabel("time vs best fixed choice")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=3, loc="upper center",
               bbox_to_anchor=(0.5, 0.0), fontsize=14)
    fig.tight_layout()
    fig.savefig(out / "gnn.png", dpi=200, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", choices=("run", "plot"))
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--max-seconds", type=float, default=float("inf"))
    parser.add_argument("--results", type=Path, default=Path("results/timeline"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/slides"))
    parser.add_argument("--worker")
    args = parser.parse_args()
    if args.worker:
        return worker(json.loads(args.worker))
    path = args.results / "runs.jsonl"
    if args.command == "plot":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        return plot(load(path), args.out_dir)
    args.results.mkdir(parents=True, exist_ok=True)
    run_cases("benchmarks.timeline", path, [
        dict(suite="gnn", name=str(v), calls=n, policy=p, trial=t) for t in range(args.trials)
        for v in NODES for n in LAYERS for p in POLICIES], args.max_seconds)


if __name__ == "__main__":
    main()
