"""Demonstration of the cost-aware runtime: python demo.py

Runs neighbor aggregation repeatedly, as a GNN training loop would, without
telling the runtime how many calls are coming. OnlineRuntime starts on NumPy
and switches to JIT once the time NumPy has cost extra equals one compilation
(ski rental). Three scenarios, in one process:
  1. small graph: JIT never pays off within the run, so it is never compiled
  2. large graph: the runtime switches to JIT after a few calls
  3. small graph again: JIT is now compiled, so it is used immediately
"""
import subprocess
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
from graph_runtime.costmodel import CostModel
from graph_runtime.graph import random_graph
from graph_runtime.runtime import OnlineRuntime, ski_rental_threshold

MODEL = Path("results/costmodel_quick.json")
SCENARIOS = [("Small graph", 1_000, 10, 300),
             ("Large graph", 300_000, 10, 60),
             ("Small graph, JIT already compiled", 1_000, 10, 300)]


def ms(seconds):
    return f"{seconds * 1e6:,.1f} µs" if seconds < 1e-3 else f"{seconds * 1e3:,.1f} ms"


def run(runtime, model, title, nodes, degree, calls):
    graph = random_graph(nodes, nodes * degree, seed=7)
    features = np.random.default_rng(8).random(nodes)
    cost = model.estimate("aggregate", nodes, len(graph.indices))
    threshold = ski_rental_threshold(cost)
    print(f"\n{title}: V = {nodes:,}, E = {len(graph.indices):,}, {calls} calls")
    print(f"  predicted per call: NumPy {ms(cost.numpy_seconds)}, JIT {ms(cost.jit_seconds)}; "
          f"compile {ms(cost.compile_seconds)}")
    fn = runtime.kernel("aggregate", graph)
    compiled = fn.__name__ == "aggregate_python"  # the Numba dispatcher wraps this function
    if threshold is not None and fn.__name__ == "call":
        print(f"  ski rental: NumPy for the first {threshold:,} calls, then JIT")
    elif compiled:
        print("  JIT is already compiled: using it from the first call")
    times = []
    for _ in range(calls):
        start = perf_counter()
        fn(graph.indptr, graph.indices, features)
        times.append(perf_counter() - start)
    total = sum(times)
    if threshold is not None and fn.__name__ == "call" and calls > threshold:
        print(f"  calls 1–{threshold}: NumPy, {ms(sum(times[:threshold]))}")
        print(f"  call {threshold + 1}: first JIT call (includes compiling), "
              f"{ms(times[threshold])}")
        print(f"  calls {threshold + 2}–{calls}: JIT, {ms(sum(times[threshold + 1:]))}")
    elif fn.__name__ == "call":
        print(f"  never reached the threshold: all {calls} calls on NumPy")
    always_numpy = calls * cost.numpy_seconds
    always_jit = (0 if compiled else cost.compile_seconds) + calls * cost.jit_seconds
    print(f"  total {ms(total)}   (predicted always-NumPy {ms(always_numpy)}, "
          f"always-JIT {ms(always_jit)})")


def main():
    if not MODEL.exists():
        print("No cost model yet; calibrating on this machine (~6 s)...", flush=True)
        # Separate process, so this one starts with JIT uncompiled.
        subprocess.run([sys.executable, "-m", "graph_runtime.calibrate", str(MODEL)], check=True)
    model = CostModel.load(MODEL)
    runtime = OnlineRuntime(model)
    for scenario in SCENARIOS:
        run(runtime, model, *scenario)


if __name__ == "__main__":
    main()
