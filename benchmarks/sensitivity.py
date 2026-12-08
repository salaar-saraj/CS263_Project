"""How sensitive is ski rental to cost-model error, and does measuring help?

Trace-driven replay on the held-out sweep workloads (V in {10^3, 10^5}), over
call counts 1..10^5, charged measured first-call and steady latencies. The
policy's switch point comes from a cost model with an injected multiplicative
error c on one quantity:
  numpy    predicted NumPy latency × c
  compile  predicted compile cost × c
Variants:
  predicted  switch point = compile / (predicted NumPy − predicted JIT)
  measured   NumPy latency measured while running NumPy (it is being run
             anyway), so only JIT latency and compile cost are predicted
Theory for exact-vs-misestimated ski rental: a switch point off by factor c
gives a worst case of 1 + max(c, 1/c).
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from benchmarks.evaluate import TEST_NODES
from benchmarks.plots import load_stats, switch_total
from graph_runtime.costmodel import CostModel, read_rows

ERRORS = (1 / 10, 1 / 4, 1 / 2, 1, 2, 4, 10)


def worst_ratio(stats, model, quantity, error, measured):
    calls = np.unique(np.logspace(0, 5, 400).astype(int))
    worst = 1.0
    for (op, v, e), s in stats.items():
        if v not in TEST_NODES:
            continue
        cost = model.estimate(op, v, e)
        numpy = s["numpy"][1] if measured else cost.numpy_seconds * (error if quantity == "numpy" else 1)
        compile_seconds = cost.compile_seconds * (error if quantity == "compile" else 1)
        gain = numpy - cost.jit_seconds
        k = math.ceil(compile_seconds / gain) if gain > 0 else calls[-1] + 1
        best = np.minimum(switch_total(s, calls, calls), switch_total(s, 0, calls))
        worst = max(worst, float((switch_total(s, k, calls) / best).max()))
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, default=Path("results/sweep_full/results.csv"))
    parser.add_argument("--model", type=Path, default=Path("results/evaluation/costmodel.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/sensitivity"))
    args = parser.parse_args()
    _, stats = load_stats([r for r in read_rows(args.sweep) if r["backend"] in ("numpy", "jit")])
    model = CostModel.load(args.model)
    results = {}
    for quantity in ("numpy", "compile"):
        for variant in ("predicted", "measured"):
            if quantity == "numpy" or variant == "predicted":
                results[f"{quantity} error, {variant} NumPy"] = [
                    worst_ratio(stats, model, quantity, c, variant == "measured") for c in ERRORS]
    results["theory: 1 + max(c, 1/c)"] = [1 + max(c, 1 / c) for c in ERRORS]
    lines = ["| error factor c | " + " | ".join(f"{c:g}" for c in ERRORS) + " |",
             "|---" * (1 + len(ERRORS)) + "|"]
    lines += [f"| {name} | " + " | ".join(f"{x:.2f}×" for x in xs) + " |"
              for name, xs in results.items()]
    text = "Worst case vs best fixed backend over held-out workloads and N = 1..10^5:\n\n" \
           + "\n".join(lines) + "\n"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "report.md").write_text(text)
    (args.out_dir / "results.json").write_text(json.dumps(dict(errors=ERRORS, results=results),
                                                          indent=1))
    print(text)


if __name__ == "__main__":
    main()
