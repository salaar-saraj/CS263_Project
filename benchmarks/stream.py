"""Streams of changing graphs, like GNN mini-batches: real runs and a hinted replay.

A stream is K sampled subgraphs with heavy-tailed sizes (Pareto node counts,
random average degree), called in a seeded random order. Graphs are built
before timing. Every trial uses the same stream (seed 0), so trials repeat a
measurement and the replay can be checked against them. Two experiments:

  run     fresh-process totals for N calls per policy (median of trials):
          numpy, jit, graph-ski (OnlineRuntime per graph: counts restart per
          graph), stream-ski (StreamRuntime: lost time accumulated across
          graphs), counter-100 / counter-1000 (calls counted across graphs).
  replay  trace-driven simulation from each graph's measured NumPy and JIT
          latency, for policies given a hint of the total call count that may
          be wrong (early stopping, longer training): StreamRuntime with trust
          0 (obey the hint), 0.25, 0.5, and 1 (ignore it). The replay is checked
          against the real runs first.
"""
import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median
from time import perf_counter
import numpy as np

STREAMS = {  # name -> (min nodes, max nodes, Pareto shape)
    "tiny": (30, 300, 1.5),
    "small": (1_000, 10_000, 1.5),
    "mixed": (1_000, 100_000, 1.2),
}
NUM_GRAPHS = 64
CALLS = (10, 100, 1000, 10_000)
POLICIES = ("numpy", "jit", "graph-ski", "stream-ski", "counter-100", "counter-1000")
TRUSTS = (0.0, 0.25, 0.5, 1.0)
PLANNED = (100, 1000, 10_000)
HINT_ERRORS = (1 / 100, 1 / 30, 1 / 10, 1 / 3, 1, 3, 10)  # actual calls / hinted calls
THREAD_ENV = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                               "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")}
OUT = Path("results/stream")


def make_stream(name, seed, length):
    """(graphs with features, call order of `length` graph indices)."""
    from graph_runtime.graph import random_graph
    low, high, shape = STREAMS[name]
    rng = np.random.default_rng(seed)
    graphs = []
    for i in range(NUM_GRAPHS):
        nodes = int(min(high, low * (1 + rng.pareto(shape))))
        degree = int(rng.integers(2, 26))
        graph = random_graph(nodes, nodes * degree, seed=seed * 1000 + i)
        graphs.append((graph, np.random.default_rng(i).random(nodes)))
    return graphs, rng.integers(NUM_GRAPHS, size=length)


def worker(stream, calls, policy, seed, model_path):
    from graph_runtime.costmodel import CostModel
    from graph_runtime.kernels import KERNELS
    from graph_runtime.runtime import OnlineRuntime, StreamRuntime
    graphs, order = make_stream(stream, seed, calls)
    model = CostModel.load(model_path)
    kernels = KERNELS["aggregate"]
    if policy in ("numpy", "jit"):
        fn = kernels[policy]
        step = lambda g, f: fn(g.indptr, g.indices, f)
    elif policy == "graph-ski":
        online, per_graph = OnlineRuntime(model), {}

        def step(g, f):
            fn = per_graph.get(id(g)) or per_graph.setdefault(id(g), online.kernel("aggregate", g))
            return fn(g.indptr, g.indices, f)
    else:
        threshold = int(policy.split("-")[1]) if policy.startswith("counter-") else None
        runtime = StreamRuntime(model, fixed_threshold=threshold)
        step = lambda g, f: runtime.run("aggregate", g, g.indptr, g.indices, f)
    start = perf_counter()
    for i in order:
        step(*graphs[i])
    elapsed = perf_counter() - start
    print("RESULT " + json.dumps(dict(total_seconds=elapsed,
                                      compiled=bool(kernels["jit"].signatures))))


def measure_latencies(stream, seed, calls=5):
    """Warm median latency per graph and backend, for the replay."""
    from graph_runtime.kernels import KERNELS
    graphs, _ = make_stream(stream, seed, 0)
    out = []
    for g, f in graphs:
        row = dict(nodes=g.num_nodes, edges=len(g.indices))
        for backend in ("numpy", "jit"):
            fn = KERNELS["aggregate"][backend]
            fn(g.indptr, g.indices, f)
            times = []
            for _ in range(calls):
                t = perf_counter()
                fn(g.indptr, g.indices, f)
                times.append(perf_counter() - t)
            row[backend] = median(times)
        out.append(row)
    return out


def simulate(latencies, order, model, trust=1.0, hint=None, fixed=None):
    """Total seconds for StreamRuntime's decisions, charged measured latencies."""
    from graph_runtime.runtime import StreamRuntime
    runtime = StreamRuntime(model, hint_calls=hint, trust=trust, fixed_threshold=fixed)
    compile_seconds = model.compile_seconds["aggregate"]
    gains = [max(0.0, (c := model.estimate("aggregate", r["nodes"], r["edges"])).numpy_seconds
                 - c.jit_seconds) for r in latencies]
    total, lost, compiled = 0.0, 0.0, False
    for calls, i in enumerate(order, 1):
        if not compiled:
            if fixed is not None:
                compiled = calls > fixed
            else:
                compiled = lost >= runtime.threshold("aggregate", compile_seconds, calls,
                                                     lost + gains[i])
            if compiled:
                total += compile_seconds
            else:
                lost += gains[i]
                total += latencies[i]["numpy"]
                continue
        total += latencies[i]["jit"]
    return total


def best_fixed(latencies, order, model):
    numpy = sum(latencies[i]["numpy"] for i in order)
    jit = model.compile_seconds["aggregate"] + sum(latencies[i]["jit"] for i in order)
    return min(numpy, jit)


def run_suite(args):
    env = {**os.environ, **THREAD_ENV}
    path = OUT / "runs.json"
    results = json.loads(path.read_text()) if path.exists() else []
    done = {(r["stream"], r["calls"], r["policy"], r["trial"]) for r in results}
    started = perf_counter()
    for stream in STREAMS:
        for calls in CALLS:
            for trial in range(args.trials):
                for policy in POLICIES:
                    if (stream, calls, policy, trial) in done:
                        continue
                    if perf_counter() - started > args.max_seconds:
                        print("Stopped; rerun to resume.")
                        return
                    cmd = [sys.executable, "-m", "benchmarks.stream", "--model", str(args.model),
                           "--worker", stream, str(calls), policy, "0"]  # same stream each trial
                    out = subprocess.run(cmd, env=env, check=True, capture_output=True,
                                         text=True).stdout
                    r = json.loads(out.split("RESULT ", 1)[1])
                    results.append(dict(stream=stream, calls=calls, policy=policy,
                                        trial=trial, **r))
                    path.write_text(json.dumps(results, indent=1))
                    print(f"{stream} N={calls} {policy} trial {trial}: "
                          f"{r['total_seconds']:.4g} s compiled={r['compiled']}", flush=True)


def report(args):
    from graph_runtime.costmodel import CostModel
    model = CostModel.load(args.model)
    runs = json.loads((OUT / "runs.json").read_text())
    groups = defaultdict(list)
    compiled = {}
    for r in runs:
        groups[(r["stream"], r["calls"], r["policy"])].append(r["total_seconds"])
        compiled[(r["stream"], r["calls"], r["policy"])] = r["compiled"]
    lines = ["## Real runs (median of trials; ratio to best fixed backend)", "",
             "| stream | N | " + " | ".join(POLICIES) + " |", "|---" * (2 + len(POLICIES)) + "|"]
    ratios = defaultdict(list)
    for stream in STREAMS:
        for calls in CALLS:
            t = {p: median(groups[(stream, calls, p)]) for p in POLICIES}
            best = min(t["numpy"], t["jit"])
            cells = []
            for p in POLICIES:
                ratios[p].append(t[p] / best)
                mark = "" if p in ("numpy", "jit") else (" (JIT)" if compiled[(stream, calls, p)] else "")
                cells.append(f"{t[p] / best:.2f}x{mark}")
            lines.append(f"| {stream} | {calls:,} | " + " | ".join(cells) + " |")
    lines += ["", "| policy | geo. mean | worst |", "|---|---|---|"]
    lines += [f"| {p} | {geometric_mean(r):.2f}x | {max(r):.2f}x |" for p, r in ratios.items()]

    # Replay: validate against real runs, then the hint experiment.
    errors = []
    replay = {}
    for stream in STREAMS:
        latencies = json.loads((OUT / f"latency_{stream}.json").read_text())
        _, order_all = make_stream_order(stream, max(max(CALLS), max(PLANNED) * 10))
        replay[stream] = (latencies, order_all)
        for calls in CALLS:
            order = order_all[:calls]
            for policy, kw in (("numpy", dict(fixed=10**9)), ("stream-ski", {}),
                               ("counter-100", dict(fixed=100))):
                predicted = simulate(latencies, order, model, **kw)
                measured = median(groups[(stream, calls, policy)])
                errors.append(abs(predicted - measured) / measured)
    lines += ["", f"Replay vs real runs (numpy, stream-ski, counter-100; {len(errors)} cases): "
              f"median error {median(errors):.0%}, worst {max(errors):.0%}.", "",
              "## Hinted replay (ratio to best fixed in hindsight; worst over planned N "
              f"in {list(PLANNED)} and all streams)", "",
              "| actual / hinted calls | " + " | ".join(f"trust {t:g}" for t in TRUSTS) + " |",
              "|---" * (1 + len(TRUSTS)) + "|"]
    hinted = defaultdict(lambda: defaultdict(list))
    for err in HINT_ERRORS:
        for stream, (latencies, order_all) in replay.items():
            for planned in PLANNED:
                order = order_all[:max(1, round(planned * err))]
                best = best_fixed(latencies, order, model)
                for trust in TRUSTS:
                    hinted[err][trust].append(
                        simulate(latencies, order, model, trust=trust, hint=planned) / best)
        lines.append(f"| {err:.3g} | " + " | ".join(
            f"{max(hinted[err][t]):.2f}x" for t in TRUSTS) + " |")
    lines += ["", "| trust | worst when hint exact | worst over all hint errors | geo. mean |",
              "|---|---|---|---|"]
    for t in TRUSTS:
        everything = [x for err in HINT_ERRORS for x in hinted[err][t]]
        lines.append(f"| {t:g} | {max(hinted[1][t]):.2f}x | {max(everything):.2f}x | "
                     f"{geometric_mean(everything):.2f}x |")
    (OUT / "hinted.json").write_text(json.dumps(
        {f"{err:.6g}": {f"{t:g}": v for t, v in d.items()} for err, d in hinted.items()}))
    text = "\n".join(lines) + "\n"
    (OUT / "report.md").write_text(text)
    print(text)


def make_stream_order(stream, length):
    """The call order alone (same seed as trial 0), without building graphs."""
    low, high, shape = STREAMS[stream]
    rng = np.random.default_rng(0)
    for _ in range(NUM_GRAPHS):  # consume the same draws as make_stream
        rng.pareto(shape)
        rng.integers(2, 26)
    return None, rng.integers(NUM_GRAPHS, size=length)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("run", "measure", "report"))
    parser.add_argument("--model", type=Path, default=Path("results/costmodel_quick.json"))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--max-seconds", type=float, default=float("inf"))
    parser.add_argument("--worker", nargs=4, metavar=("STREAM", "N", "POLICY", "SEED"))
    args = parser.parse_args()
    if args.worker:
        stream, calls, policy, seed = args.worker
        return worker(stream, int(calls), policy, int(seed), args.model)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command == "run":
        run_suite(args)
    elif args.command == "measure":
        for stream in STREAMS:  # trial-0 graphs, matching the replay's call order
            (OUT / f"latency_{stream}.json").write_text(
                json.dumps(measure_latencies(stream, seed=0)))
            print(f"measured {stream}")
    elif args.command == "report":
        report(args)


if __name__ == "__main__":
    main()
