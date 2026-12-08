"""Does graph structure matter beyond V and E? Uniform vs power-law graphs.

The cost model only sees V and E. This measures warm aggregation latency
(median of repeated calls, JIT already compiled) on uniform random graphs and
on power-law graphs (powerlaw_graph, tail exponents 3.0, 2.5, 2.1) with the
same V and E, then compares against the model's predictions and the resulting
break-even calls (compile cost / per-call saving).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from graph_runtime.costmodel import CostModel
from graph_runtime.graph import powerlaw_graph, random_graph
from graph_runtime.kernels import KERNELS

SIZES = (10_000, 100_000, 1_000_000)
DEGREE = 10
STRUCTURES = ("uniform", 3.0, 2.5, 2.1)


def latency(fn, args, calls):
    fn(*args)
    times = []
    for _ in range(calls):
        start = perf_counter()
        fn(*args)
        times.append(perf_counter() - start)
    return median(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("results/costmodel_quick.json"))
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--out-dir", type=Path, default=Path("results/structure"))
    args = parser.parse_args()
    model = CostModel.load(args.model)
    kernels = KERNELS["aggregate"]
    rows = defaultdict(lambda: defaultdict(list))
    for nodes in SIZES:
        calls = 20 if nodes < 1_000_000 else 8
        for structure in STRUCTURES:
            for seed in range(args.seeds):
                graph = (random_graph(nodes, nodes * DEGREE, seed=seed) if structure == "uniform"
                         else powerlaw_graph(nodes, nodes * DEGREE, structure, seed=seed))
                features = np.random.default_rng(seed).random(nodes)
                a = (graph.indptr, graph.indices, features)
                for backend in ("numpy", "jit"):
                    rows[(nodes, structure)][backend].append(latency(kernels[backend], a, calls))
            print(f"V={nodes:,} {structure}", flush=True)
    compile_seconds = model.compile_seconds["aggregate"]
    lines = ["| V | structure | NumPy | JIT | JIT speedup | vs uniform (NumPy / JIT) "
             "| model error (NumPy / JIT) | break-even measured / predicted |",
             "|---|---|---|---|---|---|---|---|"]
    out = []
    for nodes in SIZES:
        base = {b: median(rows[(nodes, "uniform")][b]) for b in ("numpy", "jit")}
        cost = model.estimate("aggregate", nodes, nodes * DEGREE)
        predicted = {"numpy": cost.numpy_seconds, "jit": cost.jit_seconds}
        for structure in STRUCTURES:
            t = {b: median(rows[(nodes, structure)][b]) for b in ("numpy", "jit")}
            err = {b: (predicted[b] - t[b]) / t[b] for b in t}
            be = compile_seconds / (t["numpy"] - t["jit"])
            be_pred = compile_seconds / (predicted["numpy"] - predicted["jit"])
            name = "uniform" if structure == "uniform" else f"power law {structure}"
            lines.append(f"| {nodes:,} | {name} | {t['numpy'] * 1e3:.3f} ms | {t['jit'] * 1e3:.3f} ms "
                         f"| {t['numpy'] / t['jit']:.1f}× | {t['numpy'] / base['numpy']:.2f} / "
                         f"{t['jit'] / base['jit']:.2f} | {err['numpy']:+.0%} / {err['jit']:+.0%} "
                         f"| {be:,.0f} / {be_pred:,.0f} |")
            out.append(dict(nodes=nodes, structure=str(structure), numpy=t["numpy"], jit=t["jit"],
                            break_even=be, break_even_predicted=be_pred))
    text = "\n".join(lines) + "\n"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "report.md").write_text(text)
    (args.out_dir / "results.json").write_text(json.dumps(out, indent=1))
    print(text)


if __name__ == "__main__":
    main()
