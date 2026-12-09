"""Animated GIFs for the final talk, from measured results: python -m benchmarks.animations

  race.gif      1,000 GNN layers under each policy, replayed 3x slower than measured
  decision.gif  total time over 300 layers, with the moment the runtime compiles
  joint.gif     five kernels paying for compilation alone or together. An illustration:
                compile costs are measured, equal NumPy time per kernel is assumed.

Inputs: timeline/runs.jsonl and graph_aware/compile_costs.json in results/, or in $RESULTS.
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from benchmarks.graph_aware import PROGRAMS, load_costs
from benchmarks.timeline import RESULTS, load

BLUE, ORANGE, GREEN, GRAY, INK, GRID = "#2A78D6", "#E2622E", "#178F68", "#8A8A84", "#2B2620", "#E3E1DC"
NAMES = {"learned": ("Our runtime", "#000000"), "hand": ("Hand-picked", GREEN),
         "jit": ("Always Numba", ORANGE), "counter-100": ("Compile after 100 calls", GRAY),
         "numpy": ("Always NumPy", BLUE)}
STYLE = {"font.family": "Arial", "font.size": 16, "text.color": INK, "axes.labelcolor": INK,
         "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": GRID, "grid.color": GRID,
         "figure.facecolor": "white", "axes.facecolor": "white",
         "savefig.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True}
DPI, FPS = 160, 20


def save(draw, frames, size, path):
    """draw(fig, ax, i) for each frame. Plays once and stops on the last frame."""
    fig, ax = plt.subplots(figsize=size, dpi=DPI)
    images = []
    for i in range(frames):
        ax.clear()
        draw(fig, ax, i)
        if i == 0:
            fig.tight_layout()
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    plt.close(fig)
    # One palette for all frames, so colors do not flicker.
    sample = [np.asarray(images[k]) for k in (frames // 6, frames // 2, frames - 1)]
    palette = Image.fromarray(np.vstack(sample)).quantize(255)
    images = [m.quantize(palette=palette, dither=Image.Dither.NONE) for m in images]
    colors = np.array(images[0].getpalette()).reshape(-1, 3)
    colors[(colors >= 250).all(axis=1)] = 255  # quantizing turns white slightly gray
    for m in images:
        m.putpalette(colors.ravel().astype("uint8").tobytes())
    images[0].save(path, save_all=True, append_images=images[1:], duration=1000 // FPS,
                   optimize=False, disposal=1)
    print(path, images[0].size, f"{path.stat().st_size / 1e6:.1f} MB, {frames / FPS:.1f} s")


def median_run(trials):
    return np.array([0.0] + sorted(trials, key=lambda m: m[-1])[len(trials) // 2])


def race(runs, path, nodes=10_000, layers=1_000, slow=3):
    marks = {p: median_run(runs[nodes, layers][p]) for p in NAMES}
    last = max(m[-1] for m in marks.values())
    frames = int(last * slow * FPS) + 2

    def draw(fig, ax, i):
        now = min(i / FPS / slow, last)
        for y, (p, (name, color)) in enumerate(NAMES.items()):
            done = np.interp(now, marks[p], np.linspace(0, layers, len(marks[p])))
            ax.barh(y, layers, color="#F0EFEC", height=0.62)
            ax.barh(y, done, color=color, height=0.62)
            if now >= marks[p][-1]:
                ax.text(layers * 1.015, y, f"{marks[p][-1]:.2f} s", va="center", fontsize=20,
                        fontweight="bold")
        ax.set_yticks(range(len(NAMES)), [n for n, _ in NAMES.values()], fontsize=18)
        ax.get_yticklabels()[0].set_fontweight("bold")
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set(xlim=(0, layers * 1.13), ylim=(len(NAMES) - 0.5, -0.5))
        ax.set_xticks([0, 250, 500, 750, 1000], ["0", "250", "500", "750", "1,000 layers"])
        ax.set_title(f"Program time: {now:.2f} s", loc="left", fontsize=20, fontweight="bold")
    save(draw, frames, (11.9, 4.7), path)


def decision(runs, path, nodes=10_000, layers=300):
    marks = {p: median_run(runs[nodes, layers][p]) for p in ("numpy", "jit", "learned")}
    ours = marks["learned"]
    x = np.linspace(0, layers, len(ours))
    jump = int(np.argmax(np.diff(ours)))  # the step that contains the compilation
    frames = 130

    def draw(fig, ax, i):
        at = min(len(x) - 1, i * len(x) / (frames - 10))
        upto = np.append(x[x <= x[int(at)]], np.interp(at, range(len(x)), x))
        label_y = 0.0
        for p, m in sorted(marks.items(), key=lambda item: np.interp(upto[-1], x, item[1])):
            ax.plot(upto, np.interp(upto, x, m), color=NAMES[p][1],
                    lw=6 if p == "learned" else 3.5, zorder=3 if p == "learned" else 2)
            label_y = max(label_y + 0.085, np.interp(upto[-1], x, m))  # labels never overlap
            ax.text(upto[-1] + 5, label_y, NAMES[p][0], va="center", fontsize=16,
                    fontweight="bold", color=NAMES[p][1])
        compiled = at > jump
        if compiled:
            ax.plot(x[jump], ours[jump], "o", color=INK, markersize=12, zorder=5)
            ax.annotate(f"compiles here\n(around layer {x[jump]:.0f})", (x[jump], ours[jump]),
                        xytext=(x[jump] + 8, 0.015), fontsize=15, va="bottom")
        for y, name, on in ((1.42, "Edge messages", compiled), (1.27, "Matrix multiply", False)):
            ax.text(6, y, name, fontsize=17, va="center", bbox=dict(fc="white", lw=0, pad=2))
            ax.text(96, y, "Numba" if on else "NumPy", fontsize=17, va="center", color="white",
                    fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", lw=0,
                                                 fc=ORANGE if on else BLUE))
        ax.text(6, 1.56, "What our runtime is using now", fontsize=15, va="center", fontweight="bold")
        ax.grid(axis="y")
        ax.tick_params(length=0)
        ax.set(xlim=(0, 385), ylim=(0, 1.65), xlabel="layers computed", ylabel="total time (seconds)")
        ax.set_xticks(range(0, 301, 50))
        ax.set_yticks(np.arange(0, 1.3, 0.2))
    save(draw, frames, (11.9, 5.2), path)


def joint(costs, path):
    names = PROGRAMS["similar"]
    alone = np.array([costs.cost([k]) for k in names]) * 1e3
    group = costs.cost(names) * 1e3
    share, top = group / len(names), max(alone) * 1.02
    frames = 120
    colors = [BLUE, "#5B97E0", "#8AB5EA", "#3D8F8A", "#75B5B0"]

    def draw(fig, ax, i):
        spent = min(i / (frames - 15), 1) * top
        for k, c in enumerate(alone):
            bought = spent >= c
            ax.bar(k, c, color="#F0EFEC", width=0.62)
            ax.bar(k, min(spent, c), color=ORANGE if bought else colors[k], width=0.62)
            ax.text(k, c + 8, "compile" if bought else f"{c:.0f} ms", ha="center", fontsize=15,
                    fontweight="bold")
        ax.bar(5.9, group, color="#F0EFEC", width=1.1)
        each, bought = min(spent, share), spent >= share
        for k in range(5):
            ax.bar(5.9, each, bottom=k * each, color=ORANGE if bought else colors[k], width=1.1,
                   edgecolor="white", lw=1.5)
        ax.text(5.9, group + 8, "compile all five" if bought else f"{group:.0f} ms", ha="center",
                fontsize=15, fontweight="bold")
        ax.set_xticks([*range(5), 5.9], [*(f"kernel {k + 1}" for k in range(5)), "all five\ntogether"],
                      fontsize=15)
        ax.axvline(4.85, color=GRID, lw=2)
        ax.text(2, 455, "Deciding alone", ha="center", fontsize=18, fontweight="bold")
        ax.text(5.9, 455, "Deciding together", ha="center", fontsize=18, fontweight="bold")
        ax.text(2, 375, f"NumPy time spent by each kernel: {spent:.0f} ms", ha="center", fontsize=16)
        ax.tick_params(length=0)
        ax.grid(axis="y")
        ax.set(xlim=(-0.6, 6.9), ylim=(0, 490), ylabel="NumPy time vs compile cost (ms)")
    save(draw, frames, (11.9, 4.9), path)
    print(f"alone {alone.round()}, together {group:.0f}: each kernel has spent {share:.0f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/slides"))
    out = parser.parse_args().out_dir
    plt.rcParams.update(STYLE)
    runs = load(RESULTS / "timeline/runs.jsonl")
    race(runs, out / "race.gif")
    decision(runs, out / "decision.gif")
    joint(load_costs()[0], out / "joint.gif")


if __name__ == "__main__":
    main()
