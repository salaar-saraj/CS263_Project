"""Render README figures (SVG) from sweep results and the fitted cost model.

Figures:
  crossover.svg   cold total time vs calls, NumPy vs JIT, small vs large graph
  breakeven.svg   measured break-even calls over V x E/V (aggregation)
  online.svg      replayed policies that are not told N, vs best fixed backend
  pauses.svg      inline vs background compilation: total time and longest pause

Replay uses measured first-call and steady medians: k NumPy calls cost
first + (k-1)*steady, then JIT's first call (compile included) and steady calls.
Requires the `plots` extra: pip install -e '.[plots]'.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
import numpy as np
from benchmarks.evaluate import TEST_NODES, measured_break_even
from graph_runtime.costmodel import CostModel, read_rows
from graph_runtime.runtime import ski_rental_threshold
from graph_runtime.selector import choose_backend

# Reference palette (dataviz skill), light mode; first four slots pass adjacent CVD checks.
SURFACE, INK, INK_2, GRID, REF = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0", "#8a8984"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SEQUENTIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2,
    "ytick.color": INK_2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "lines.linewidth": 2, "svg.hashsalt": "graph-runtime",  # stable SVG ids across renders
})


def load_stats(rows):
    """(op, V, E) -> backend -> (first, steady, measured totals by call count), medians."""
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[(r["operation"], int(r["nodes"]), int(r["edges"]))][r["backend"]].append(r)
    stats = {}
    for key, by_backend in groups.items():
        stats[key] = {}
        for b, rs in by_backend.items():
            totals = {n: median(float(r[f"total_{n}_seconds"]) for r in rs)
                      for n in (1, 10, 100, 1000) if all(r[f"total_{n}_seconds"] for r in rs)}
            stats[key][b] = (median(float(r["first_call_seconds"]) for r in rs),
                             median(float(r["steady_median_seconds"]) for r in rs), totals)
    return groups, stats


def switch_total(s, k, n):
    """Cold total for n calls running NumPy for the first k calls, then JIT."""
    (np_first, np_steady, _), (jit_first, jit_steady, _) = s["numpy"], s["jit"]
    numpy_calls = np.minimum(n, k)
    numpy_part = np.where(numpy_calls > 0, np_first + (numpy_calls - 1) * np_steady, 0.0)
    jit_calls = n - numpy_calls
    jit_part = np.where(jit_calls > 0, jit_first + (jit_calls - 1) * jit_steady, 0.0)
    return numpy_part + jit_part


def label_end(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points", color=INK,
                fontsize=9, va="center", ha="left")
    ax.plot([x], [y], "o", color=color, markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.5)


def crossover(stats, out):
    workloads = [("aggregate", 1_000, 10_000, "Small graph: V = 1,000, E = 10,000"),
                 ("aggregate", 100_000, 1_000_000, "Large graph: V = 100,000, E = 1,000,000")]
    n = np.unique(np.logspace(0, 5, 300).astype(int))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (op, v, e, title) in zip(axes, workloads):
        s = stats[(op, v, e)]
        for b, color, name in (("numpy", SERIES[0], "NumPy"), ("jit", SERIES[1], "JIT")):
            first, steady, measured = s[b]
            ax.plot(n, first + (n - 1) * steady, color=color)
            ax.plot(list(measured), list(measured.values()), "o", color=color, markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)
            label_end(ax, n[-1], first + (n[-1] - 1) * steady, name, color)
        gain = s["numpy"][1] - s["jit"][1]
        be = 1 + (s["jit"][0] - s["numpy"][0]) / gain
        ax.axvline(be, color=REF, linestyle=":", linewidth=1.5)
        ax.annotate(f"break-even\n≈ {measured_break_even_from(s):,} calls", (be, 0.98), xycoords=("data", "axes fraction"),
                    xytext=(-6, 0), textcoords="offset points", ha="right", va="top",
                    color=INK_2, fontsize=9)
        ax.set(xscale="log", yscale="log", title=title, xlabel="calls (N)", xlim=(1, 3e5))
    axes[0].set_ylabel("cold total time (s)")
    fig.text(0.5, -0.04, "Lines: first call + (N−1) × steady latency.  Dots: measured cold "
             "totals.  JIT's flat start is its ~130 ms compile.", ha="center", color=INK_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def breakeven(groups, out):
    nodes = sorted({v for op, v, e in groups if op == "aggregate"})
    degrees = sorted({e // v for op, v, e in groups if op == "aggregate"})
    grid = np.array([[measured_break_even(groups[("aggregate", v, v * d)]) for d in degrees]
                     for v in nodes], dtype=float)
    cmap = LinearSegmentedColormap.from_list("blue", SEQUENTIAL)
    norm = LogNorm(vmin=1, vmax=grid.max())
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.grid(False)
    ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
    for i in range(len(nodes)):
        for j in range(len(degrees)):
            value = grid[i, j]
            dark = norm(value) > 0.45
            ax.text(j, i, f"{value:,.0f}", ha="center", va="center", fontsize=10,
                    color="#ffffff" if dark else INK, fontweight="bold" if value <= 10 else None)
    ax.set_xticks(range(len(degrees)), [f"E/V = {d}" for d in degrees])
    ax.set_yticks(range(len(nodes)), [f"V = {v:,}" for v in nodes])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Calls before JIT pays off (aggregation)")
    ax.set_xlabel("average degree", labelpad=8)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def online(stats, model, out):
    workloads = [w for w in [("aggregate", 1_000, 10_000), ("aggregate", 100_000, 1_000_000),
                             ("aggregate", 100_000, 5_000_000)] if w[1] in TEST_NODES]
    n = np.unique(np.logspace(0, 5, 400).astype(int))
    fig, axes = plt.subplots(1, len(workloads), figsize=(12, 3.9), sharey=True)
    for ax, (op, v, e) in zip(axes, workloads):
        s = stats[(op, v, e)]
        cost = model.estimate(op, v, e)
        best = np.minimum(switch_total(s, n, n), switch_total(s, 0, n))
        policies = [
            ("ski-rental (cost-aware)", ski_rental_threshold(cost), SERIES[0]),
            ("counter: 100 calls", 100, SERIES[1]),
            ("counter: 1,000 calls", 1000, SERIES[2]),
        ]
        for name, k, color in policies:
            ratio = switch_total(s, k if k is not None else n[-1] + 1, n) / best
            ax.plot(n, ratio, color=color, label=name)
        known = np.array([switch_total(s, m if choose_backend(cost, int(m)) == "numpy" else 0, m)
                          for m in n]) / best
        ax.plot(n, known, color=SERIES[3], label="told N in advance")
        ax.axhline(2, color=REF, linestyle=":", linewidth=1.5)
        ax.annotate("ski-rental 2× bound", (1.2, 2), xytext=(0, 4), textcoords="offset points",
                    color=INK_2, fontsize=8.5, va="bottom")
        be = measured_break_even_from(s)
        ax.set(xscale="log", yscale="log", xlim=(1, 1e5), ylim=(0.95, 60),
               title=f"V = {v:,}, E = {e:,}\nmeasured break-even ≈ {be:,} calls",
               xlabel="calls (N)")
        ax.set_yticks([1, 2, 5, 10, 20, 50], ["1×", "2×", "5×", "10×", "20×", "50×"])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_ylabel("time vs best fixed backend")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.08), fontsize=9.5)
    fig.text(0.5, -0.05, "Held-out sizes (not used to fit the cost model).  Replayed from measured "
             "first-call and steady latencies; lower is better, 1× = best backend chosen with hindsight.",
             ha="center", color=INK_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def pauses(path, out):
    data = json.loads(path.read_text())
    by_key = {(d["nodes"], d["edges"], d["calls"], d["strategy"]): d["runs"] for d in data}
    workloads = sorted({k[:3] for k in by_key}, key=lambda k: (k[1], k[0]))
    series = [("ski", "compile inline (ski rental)", SERIES[0]),
              ("bg-ski", "compile in background (ski rental)", SERIES[1])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    y = np.arange(len(workloads))
    height = 0.36
    for ax, metric, title in ((axes[0], "total", "Total time"),
                              (axes[1], "max_pause", "Longest single call (pause)")):
        for i, (strategy, name, color) in enumerate(series):
            values = [median(r[metric] for r in by_key[(*w, strategy)]) * 1e3 for w in workloads]
            offset = (0.5 - i) * (height + 0.04)  # first series on top, matching the legend
            ax.barh(y + offset, values, height=height, color=color, label=name)
            for yi, v in zip(y + offset, values):
                ax.annotate(f"{v:,.0f} ms", (v, yi), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=8.5, color=INK_2)
        ax.set_title(title)
        ax.set_xlabel("ms")
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.15)
    axes[0].set_yticks(y, [f"V = {v:,}, E = {e:,}\n{n:,} calls" for v, e, n in workloads])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.07), fontsize=9.5)
    fig.text(0.5, -0.04, "Median of 3 fresh-process trials.  Background compilation finishes ~5–11% "
             "later in total but never blocks for the compile, only to load the compiled code.",
             ha="center", color=INK_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def measured_break_even_from(s):
    gain = s["numpy"][1] - s["jit"][1]
    return int(1 + (s["jit"][0] - s["numpy"][0]) / gain) + 1


def replay_summary(stats, model):
    """Worst and typical ratio to best fixed backend per policy, held-out workloads."""
    n = np.unique(np.logspace(0, 5, 400).astype(int))
    ratios = defaultdict(list)
    for (op, v, e), s in sorted(stats.items()):
        if v not in TEST_NODES:
            continue
        cost = model.estimate(op, v, e)
        best = np.minimum(switch_total(s, n, n), switch_total(s, 0, n))
        ski = ski_rental_threshold(cost)
        for name, k in (("ski-rental", ski if ski is not None else n[-1] + 1),
                        ("counter-100", 100), ("counter-1000", 1000),
                        ("always NumPy", n[-1] + 1), ("always JIT", 0)):
            ratios[name].append(switch_total(s, k, n) / best)
        ratios["told N"].append(np.array([switch_total(
            s, m if choose_backend(cost, int(m)) == "numpy" else 0, m) for m in n]) / best)
    print("| Policy | worst case | geo. mean |\n|---|---|---|")
    for name, rs in ratios.items():
        all_r = np.concatenate(rs)
        print(f"| {name} | {all_r.max():.2f}x | {np.exp(np.log(all_r).mean()):.2f}x |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, default=Path("results/sweep_full/results.csv"))
    parser.add_argument("--model", type=Path, default=Path("results/evaluation/costmodel.json"))
    parser.add_argument("--pauses", type=Path, default=Path("results/pauses/results.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    rows = [r for r in read_rows(args.sweep) if r["backend"] in ("numpy", "jit")]
    groups, stats = load_stats(rows)
    model = CostModel.load(args.model)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    crossover(stats, args.out_dir / "crossover.svg")
    breakeven(groups, args.out_dir / "breakeven.svg")
    online(stats, model, args.out_dir / "online.svg")
    if args.pauses.exists():
        pauses(args.pauses, args.out_dir / "pauses.svg")
    replay_summary(stats, model)
    print(f"Wrote figures to {args.out_dir}")


if __name__ == "__main__":
    main()
