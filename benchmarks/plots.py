"""Render README figures (SVG) from sweep results and the fitted cost model.

Figures:
  crossover.svg   cold total time vs calls, NumPy vs JIT, small vs large graph
  breakeven.svg   measured break-even calls over V x E/V (aggregation)
  online.svg      replayed policies that are not told N, vs best fixed backend
  pauses.svg      inline vs background compilation: total time and longest pause
  stream.svg      changing graphs (mini-batch streams): policies vs best fixed backend
  hints.svg       hinted call counts: trust vs worst case as the hint goes wrong
  features.svg    feature width: JIT speedup over NumPy and over SciPy
  sensitivity.svg cost-model error vs worst case, predicted vs measured NumPy latency
  learned.svg     costs unknown or changing: worst cases, and returning to NumPy
                  (also docs/slides/learned.png)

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
    series = [("ski", "compile inline", SERIES[0]),
              ("bg-ski", "compile in a child process", SERIES[1]),
              ("bgt-ski", "compile in a background thread", SERIES[2])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    y = np.arange(len(workloads))
    height = 0.26
    for ax, metric, title in ((axes[0], "total", "Total time"),
                              (axes[1], "max_pause", "Longest single call (pause)")):
        for i, (strategy, name, color) in enumerate(series):
            values = [median(r[metric] for r in by_key[(*w, strategy)]) * 1e3 for w in workloads]
            offset = (1 - i) * (height + 0.03)  # first series on top, matching the legend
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
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.06), fontsize=9.5)
    fig.text(0.5, -0.03, "All three use ski rental to decide when.  Median of 3 fresh-process "
             "trials.  The thread overlaps compilation with NumPy on a second core.",
             ha="center", color=INK_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def stream(path, out):
    runs = json.loads(path.read_text())
    groups = defaultdict(list)
    for r in runs:
        groups[(r["stream"], r["calls"], r["policy"])].append(r["total_seconds"])
    streams = [("tiny", "Tiny graphs (V = 30–300)"), ("small", "Small graphs (V = 10³–10⁴)"),
               ("mixed", "Mixed sizes (V = 10³–10⁵)")]
    calls = sorted({r["calls"] for r in runs})
    policies = [("stream-ski", "ski rental across graphs", SERIES[0]),
                ("graph-ski", "ski rental per graph", SERIES[1]),
                ("counter-100", "counter: 100 calls", SERIES[2]),
                ("counter-1000", "counter: 1,000 calls", SERIES[3])]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharey=True)
    for ax, (name, title) in zip(axes, streams):
        best = [min(median(groups[(name, n, "numpy")]), median(groups[(name, n, "jit")]))
                for n in calls]
        for policy, label, color in policies:
            ratio = [median(groups[(name, n, policy)]) / b for n, b in zip(calls, best)]
            ax.plot(calls, ratio, "-o", color=color, label=label, markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.axhline(2, color=REF, linestyle=":", linewidth=1.5)
        ax.set(xscale="log", yscale="log", title=title, xlabel="calls in the stream (N)",
               ylim=(0.7, 30))
        ax.set_yticks([1, 2, 5, 10, 20], ["1×", "2×", "5×", "10×", "20×"])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_ylabel("time vs best fixed backend")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.08), fontsize=9.5)
    fig.text(0.5, -0.05, "64 subgraphs with heavy-tailed sizes, called in random order (like GNN "
             "mini-batches).  Fresh process per run, median of 3.  Dotted line: 2×.",
             ha="center", color=INK_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def hints(path, out):
    data = json.loads(path.read_text())
    errors = sorted(data, key=float)
    trusts = [("0", "trust 0: obey the hint", SERIES[1]), ("0.25", "trust 0.25", SERIES[2]),
              ("0.5", "trust 0.5", SERIES[3]), ("1", "trust 1: ignore the hint", SERIES[0])]
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    x = [float(e) for e in errors]
    for key, label, color in trusts:
        worst = [max(data[e][key]) for e in errors]
        ax.plot(x, worst, "-o", color=color, label=label, markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.axvline(1, color=REF, linestyle=":", linewidth=1.5)
    ax.annotate("hint exact", (1, 0.98), xycoords=("data", "axes fraction"), xytext=(4, 0),
                textcoords="offset points", va="top", color=INK_2, fontsize=8.5)
    ax.set(xscale="log", yscale="log", ylim=(0.9, 120), xlabel="actual calls ÷ hinted calls",
           ylabel="worst case vs best fixed backend",
           title="Trusting a call-count hint: gain when right, risk when wrong")
    ax.set_xticks(x, ["1/100", "1/30", "1/10", "1/3", "1", "3", "10"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100], ["1×", "2×", "5×", "10×", "20×", "50×", "100×"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.text(0.5, -0.04, "Trace-driven replay of the three streams, planned N ∈ {100, 1,000, "
             "10,000}; worst case over all of them.", ha="center", color=INK_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def features(path, out):
    data = json.loads(path.read_text())
    sizes = sorted({r["nodes"] for r in data["rows"]})
    fig, axes = plt.subplots(1, len(sizes), figsize=(10, 3.6), sharey=True)
    for ax, nodes in zip(axes, sizes):
        rows = [r for r in data["rows"] if r["nodes"] == nodes]
        widths = [r["width"] for r in rows]
        edge = [r for r in data["edge"] if r["nodes"] == nodes]
        for values, label, color, x in (
                ([r["numpy"] / r["jit"] for r in rows], "sum: JIT vs NumPy", SERIES[0], widths),
                ([r["scipy"] / r["jit"] for r in rows], "sum: JIT vs SciPy (A @ X)", SERIES[1], widths),
                ([r["numpy"] / r["jit"] for r in edge], "edge message: JIT vs NumPy", SERIES[2],
                 [r["width"] for r in edge])):
            ax.plot(x, values, "-o", color=color, label=label, markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.axhline(1, color=REF, linestyle=":", linewidth=1.5)
        ax.set(xscale="log", yscale="log", title=f"V = {nodes:,}, E = {nodes * 10:,}",
               xlabel="features per node (F)", ylim=(0.4, 40))
        ax.set_xticks(widths, [str(w) for w in widths])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_yticks([0.5, 1, 2, 5, 10, 20], ["0.5×", "1×", "2×", "5×", "10×", "20×"])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_ylabel("JIT speedup (warm, per call)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.07), fontsize=9.5)
    fig.text(0.5, -0.04, "Above 1×, JIT is faster.  SciPy's compiled sparse product needs no "
             "compilation and matches JIT; it has no kernel for the edge message.",
             ha="center", color=INK_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def sensitivity(path, out):
    data = json.loads(path.read_text())
    x = data["errors"]
    lines = [("numpy error, predicted NumPy", "NumPy latency off by c, predicted", SERIES[0], "-o"),
             ("numpy error, measured NumPy", "NumPy latency off by c, measured while running",
              SERIES[2], "-o"),
             ("compile error, predicted NumPy", "compile cost off by c", SERIES[1], "-o")]
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    for key, label, color, style in lines:
        ax.plot(x, data["results"][key], style, color=color, label=label, markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.plot(x, data["results"]["theory: 1 + max(c, 1/c)"], ":", color=REF, linewidth=1.5,
            label="theory: 1 + max(c, 1/c)")
    ax.set(xscale="log", yscale="log", xlabel="error factor c (estimate ÷ true value)",
           ylabel="worst case vs best fixed backend", ylim=(1.5, 14),
           title="Ski rental under cost-model error")
    ax.set_xticks(x, ["1/10", "1/4", "1/2", "1", "2", "4", "10"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([2, 3, 5, 10], ["2×", "3×", "5×", "10×"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.text(0.5, -0.04, "Trace-driven replay on held-out workloads, N = 1 to 10⁵.",
             ha="center", color=INK_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def learned(out, png):
    from benchmarks.learned import load, ratios
    data = load()
    worst = lambda suite, p: max(r[p] for r in ratios(data, suite).values())
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), width_ratios=(1.7, 1))
    suites = [("steady", "Same input repeated"), ("dynamic", "Input changes during run"),
              ("busy", "Other programs load the CPU"), ("program", "Four kernels in one program")]
    policies = [("counter-100", "Compile after 100 calls", REF),
                ("calibrated", "Calibrated beforehand", SERIES[1]),
                ("learned", "Learned while running", SERIES[0])]
    for i, (policy, name, color) in enumerate(policies):
        y = [-j + (1 - i) * 0.27 for j in range(len(suites))]
        values = [worst(s, policy) for s, _ in suites]
        axes[0].barh(y, values, height=0.24, color=color, label=name)
        for yi, v in zip(y, values):
            axes[0].annotate(f"{v:.0f}×" if v >= 10 else f"{v:.1f}×", (v, yi), xytext=(4, 0),
                             textcoords="offset points", va="center", fontsize=9, color=INK)
    axes[0].set_yticks([-j for j in range(len(suites))], [n for _, n in suites])
    axes[0].set(xscale="log", xlim=(1, 500), title="Worst slowdown vs best fixed backend")
    axes[0].set_xticks([1, 10, 100], ["1×", "10×", "100×"])
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.35, -0.1), ncol=3, frameon=False,
                   fontsize=9, columnspacing=1.2, handlelength=1.2)
    flip = ratios(data, "dynamic")[("dynamic", "flip", 400_000)]
    bars = [("Can return\nto NumPy", flip["learned"], SERIES[0]),
            ("Stays on\nNumba", flip["learned-stay"], REF)]
    for x, (_, v, color) in enumerate(bars):
        axes[1].bar(x, v, width=0.5, color=color)
        axes[1].annotate(f"{v:.1f}×", (x, v), xytext=(0, 4), textcoords="offset points",
                         ha="center", color=INK)
    axes[1].set_xticks(range(len(bars)), [b[0] for b in bars])
    axes[1].set(title="When Numba becomes the slower one", ylim=(0, 8.5), xlim=(-0.6, 1.6),
                ylabel="slowdown vs best fixed backend")
    axes[0].grid(axis="y", visible=False)
    axes[1].grid(axis="x", visible=False)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.tick_params(length=0, which="both")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.tight_layout(w_pad=3)
    fig.savefig(out, bbox_inches="tight", metadata={"Date": None})
    fig.savefig(png, bbox_inches="tight", dpi=200)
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
    parser.add_argument("--stream", type=Path, default=Path("results/stream"))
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
    if (args.stream / "runs.json").exists():
        stream(args.stream / "runs.json", args.out_dir / "stream.svg")
    if (args.stream / "hinted.json").exists():
        hints(args.stream / "hinted.json", args.out_dir / "hints.svg")
    if Path("results/features/results.json").exists():
        features(Path("results/features/results.json"), args.out_dir / "features.svg")
    if Path("results/sensitivity/results.json").exists():
        sensitivity(Path("results/sensitivity/results.json"), args.out_dir / "sensitivity.svg")
    if Path("results/learned/runs.jsonl").exists():
        learned(args.out_dir / "learned.svg", Path("docs/slides/learned.png"))
    replay_summary(stats, model)
    print(f"Wrote figures to {args.out_dir}")


if __name__ == "__main__":
    main()
