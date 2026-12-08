"""Simple PNG figures for slides, from the project's measured results.

  docs/slides/tradeoff.png  cold total time vs calls, NumPy vs Numba, small vs large graph
  docs/slides/results.png   worst-case slowdown vs best choice for three policies
  docs/slides/library.png   time per call with and without a library kernel (SciPy)

Inputs: results/sweep_full/results.csv (tradeoff), results/online/results.csv
(worst cases from the end-to-end online suite), and results/features/results.json
(warm per-call times, 100,000 nodes, scalar features).
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from benchmarks.plots import (INK, INK_2, GRID, REF, SERIES, SURFACE, load_stats,
                              measured_break_even_from)
from graph_runtime.costmodel import read_rows

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "font.size": 15, "axes.titlesize": 17,
    "axes.titleweight": "bold", "lines.linewidth": 3,
})


def tradeoff(stats, out):
    panels = [(("aggregate", 1_000, 10_000), "Small graph (1,000 nodes)", 8_000),
              (("aggregate", 100_000, 1_000_000), "Large graph (100,000 nodes)", 100)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    for ax, (key, title, max_calls) in zip(axes, panels):
        s = stats[key]
        n = np.linspace(1, max_calls, 400)
        lines = {}
        for backend, name, color in (("numpy", "NumPy", SERIES[0]), ("jit", "Numba", SERIES[1])):
            first, steady, _ = s[backend]
            lines[backend] = first + (n - 1) * steady
            ax.plot(n, lines[backend], color=color)
            ax.annotate(name, (n[-1], lines[backend][-1]), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=15, color=INK,
                        fontweight="bold")
        crossing = measured_break_even_from(s)  # same definition as the README tables
        y = s["numpy"][0] + (crossing - 1) * s["numpy"][1]
        ax.plot([crossing], [y], "o", color=INK, markersize=10, zorder=5)
        ax.annotate(f"break-even\n≈ {crossing:,.0f} calls", (crossing, y), xytext=(-14, 14),
                    textcoords="offset points", ha="right", va="bottom", fontsize=14, color=INK)
        ax.set(title=title, xlabel="number of calls", xlim=(0, max_calls * 1.18), ylim=(0, None))
        ax.set_ylabel("total time (seconds)")
    fig.tight_layout(w_pad=4)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def results(online_csv, out):
    groups = defaultdict(lambda: defaultdict(list))
    with online_csv.open() as file:
        for r in csv.DictReader(file):
            key = (r["operation"], r["nodes"], r["edges"], r["calls"])
            groups[key][r["strategy"]].append(float(r["total_seconds"]))
    worst = defaultdict(float)
    for by_strategy in groups.values():
        t = {s: median(v) for s, v in by_strategy.items()}
        best = min(t["numpy"], t["jit"])
        for s in ("jit", "counter-100", "ski"):
            worst[s] = max(worst[s], t[s] / best)
    bars = [("Always compile", worst["jit"], REF), ("Compile after 100 calls", worst["counter-100"], REF),
            ("Our rule", worst["ski"], SERIES[0])]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    y = np.arange(len(bars))[::-1]
    for yi, (name, value, color) in zip(y, bars):
        ax.barh(yi, value, color=color, height=0.55)
        ax.annotate(f"{value:,.0f}× slower" if value >= 10 else f"{value:.1f}× slower",
                    (value, yi), xytext=(10, 0), textcoords="offset points", va="center",
                    fontsize=16, color=INK, fontweight="bold")
    ax.set_yticks(y, [b[0] for b in bars], fontsize=16)
    ax.tick_params(axis="y", length=0)
    ax.set_xscale("log")
    ax.set_xlim(1, worst["jit"] * 12)
    ax.set_xticks([1, 10, 100, 1_000, 10_000], ["1×", "10×", "100×", "1,000×", "10,000×"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.set_xlabel("worst case compared with the best choice (lower is better)")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def library(features_json, out):
    data = json.loads(features_json.read_text())
    nodes = 100_000
    plain = next(r for r in data["scalar"] if r["nodes"] == nodes)
    custom = next(r for r in data["edge"] if r["nodes"] == nodes and r["width"] == 1)
    compile_ms = data["compile_seconds"]
    groups = [("Sum of neighbors\n(a library version exists)",
               [("NumPy", plain["numpy"], REF), ("SciPy library", plain["scipy"], SERIES[2]),
                ("Numba", plain["jit"], SERIES[1])]),
              ("Custom calculation\n(no library version)",
               [("NumPy", custom["numpy"], REF), ("Numba", custom["jit"], SERIES[1])])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    top = max(t for _, bars in groups for _, t, _ in bars) * 1e3
    for ax, (title, bars) in zip(axes, groups):
        x = np.arange(len(bars))
        for xi, (name, seconds, color) in zip(x, bars):
            ax.bar(xi, seconds * 1e3, color=color, width=0.6)
            ax.annotate(f"{seconds * 1e3:.1f} ms", (xi, seconds * 1e3), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=15, color=INK,
                        fontweight="bold")
        ax.set_xticks(x, [b[0] for b in bars], fontsize=15)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
        ax.set_title(title)
        ax.set_ylim(0, top * 1.2)
    axes[0].set_ylabel("time per call (ms)")
    fig.text(0.5, -0.03, f"100,000-node graph.  Numba also needs a one-time compile "
             f"(~{compile_ms['edge'] * 1e3:.0f} ms for the custom calculation); "
             "NumPy and SciPy need none.", ha="center", fontsize=13, color=INK_2)
    fig.tight_layout(w_pad=4)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, default=Path("results/sweep_full/results.csv"))
    parser.add_argument("--online", type=Path, default=Path("results/online/results.csv"))
    parser.add_argument("--features", type=Path, default=Path("results/features/results.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/slides"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _, stats = load_stats([r for r in read_rows(args.sweep) if r["backend"] in ("numpy", "jit")])
    tradeoff(stats, args.out_dir / "tradeoff.png")
    results(args.online, args.out_dir / "results.png")
    library(args.features, args.out_dir / "library.png")
    print(f"Wrote tradeoff.png, results.png and library.png to {args.out_dir}")


if __name__ == "__main__":
    main()
