"""Two decisions that use structure: which kernels to compile together, and when to
renumber a graph. Every run is a fresh process; results in results/graph_aware.

  calibrate  compile costs alone and in ordered pairs, for CompileCosts.fit
  run        all cases (resumes; --suite joint | large | reorder | adopt, --max-seconds)
  report     tables, written to results/graph_aware/report.md

joint: a program calls each of its kernels once per round on a 3,000-node graph.
  similar: five message kernels of similar cost. mixed: also degree and linear, which
  are not worth compiling. All policies know the measured compile costs, so only the
  decision rule differs:
    alone     each kernel waits for its full stand-alone compile cost
    marginal  each kernel waits for its own cost, less what is already paid for
    joint     JointRuntime: compiles the set whose NumPy time first covers its cost
large: million-node graphs, vector messages: LearnedRuntime against always Numba.
reorder: one graph, N calls, shuffled numbering except "mesh, good order". Policies:
    jit              compile at the first call, keep the numbering
    jit+reorder      also renumber before the first call
    learned          LearnedRuntime, keep the numbering
    learned+reorder  renumber once time spent equals the price, for any graph
    learned+check    the same, but only if the graph's structure says it could help
adopt: like reorder, but the program keeps its data in the new numbering, so features are
  permuted once and not in every call.
  "loose community" has parameters that were not used to choose the check's cutoffs.
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median
from time import perf_counter
import numpy as np
from benchmarks.learned import GUESS, run_cases, size_of

OUT = Path(os.environ.get("RESULTS", "results")) / "graph_aware"
RUNS, COSTS = OUT / "runs.jsonl", OUT / "compile_costs.json"
PROGRAMS = {"similar": ("aggregate", "mean", "max", "smooth", "edge"),
            "mixed": ("aggregate", "mean", "max", "smooth", "edge", "degree", "linear")}
JOINT = ("numpy", "jit", "alone", "marginal", "joint")
LARGE = ("jit", "learned")
REORDER = ("jit", "jit+reorder", "learned", "learned+reorder", "learned+check")
GRAPHS = ("uniform", "power law", "community", "loose community", "mesh", "mesh, good order")


def kernels(op):
    from graph_runtime import kernels as k
    return {"edge": k.EDGE_MESSAGE_KERNELS, "linear": k.LINEAR_KERNELS, **k.KERNELS,
            **k.MESSAGE_KERNELS}[op]


def make_args(op, nodes):
    from graph_runtime.graph import random_graph
    rng = np.random.default_rng(0)
    if op == "linear":
        return rng.random((nodes, 16)), rng.random((16, 16))
    graph = random_graph(nodes, nodes * 10, seed=0)
    if op == "degree":
        return graph.indptr, graph.indices
    return graph.indptr, graph.indices, rng.random((nodes, 1) if op == "edge" else nodes)


def compile_in_order(ops):
    seconds = []
    for op in ops:
        args, fn = make_args(op, 10), kernels(op)["jit"]
        start = perf_counter()
        fn(*args)
        seconds.append(perf_counter() - start)
    print(json.dumps(seconds))


def calibrate():
    ops = PROGRAMS["mixed"]
    sequences = [(a,) for a in ops] + list(itertools.permutations(ops, 2)) + [ops, ops[::-1]]
    runs, start = defaultdict(list), perf_counter()
    for _ in range(3):
        for s in sequences:
            out = subprocess.run([sys.executable, "-m", "benchmarks.graph_aware", "--compile",
                                  ",".join(s)], check=True, capture_output=True, text=True).stdout
            runs[s].append(json.loads(out))
    COSTS.write_text(json.dumps(dict(
        seconds=perf_counter() - start,
        compiles={",".join(s): [median(x) for x in zip(*r)] for s, r in runs.items()})))
    costs, data = load_costs()
    for users, c in sorted(costs.components.items(), key=lambda x: -len(x[0])):
        print(f"{c * 1e3:6.1f} ms  {', '.join(sorted(users))}")
    print(f"all seven: predicted {costs.cost(ops) * 1e3:.0f} ms, measured "
          + " / ".join(f"{sum(data[','.join(s)]) * 1e3:.0f}" for s in (ops, ops[::-1])))


def load_costs():
    from graph_runtime.joint import CompileCosts
    data = json.loads(COSTS.read_text())["compiles"]
    alone = {k: v[0] for k, v in data.items() if "," not in k}
    after = {tuple(k.split(",")): v[1] for k, v in data.items() if k.count(",") == 1}
    return CompileCosts.fit(alone, after), data


def joint_worker(case, policy):
    from graph_runtime.joint import JointRuntime
    ops = PROGRAMS[case["name"]]
    steps = [(op, make_args(op, 3_000)) for op in ops]
    runtime = JointRuntime(costs=load_costs()[0], joint=policy == "joint",
                           marginal=policy != "alone")
    start = perf_counter()
    if policy in ("numpy", "jit"):
        calls = [(kernels(op)[policy], args) for op, args in steps]
    else:
        calls = [(runtime.wrap(kernels(op)["numpy"], kernels(op)["jit"], size_of(op), op), args)
                 for op, args in steps]
    for _ in range(case["calls"]):
        for fn, args in calls:
            fn(*args)
    seconds = perf_counter() - start
    return dict(seconds=seconds, info=[op for op in ops if kernels(op)["jit"].signatures])


def make_graph(kind, nodes):
    """Built once and kept on disk: shuffling a large graph takes seconds."""
    from graph_runtime import graph as g
    path = OUT / "graphs" / f"{kind.replace(' ', '_').replace(',', '')}_{nodes}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        graph = {"uniform": lambda: g.random_graph(nodes, nodes * 10),
                 "power law": lambda: g.powerlaw_graph(nodes, nodes * 10, 2.1),
                 "community": lambda: g.shuffled(g.community_graph(nodes)),
                 "loose community": lambda: g.shuffled(
                     g.community_graph(nodes, size=2_000, inside=0.7)),
                 "mesh": lambda: g.shuffled(g.mesh_graph(nodes)),
                 "mesh, good order": lambda: g.mesh_graph(nodes)}[kind]()
        np.savez(path, indptr=graph.indptr, indices=graph.indices)
    data = np.load(path)
    return g.CSRGraph(data["indptr"], data["indices"])


def reorder_worker(case, policy):
    import scipy.sparse.csgraph  # noqa: F401  (like NumPy and Numba: loaded, not timed)
    from graph_runtime.learned import LearnedRuntime
    from graph_runtime.reorder import ReorderedKernel
    kind, nodes, op = case["name"].split(":")
    graph, k = make_graph(kind, int(nodes)), kernels(op)
    x = np.random.default_rng(0).random((int(nodes), 16) if op == "edge" else int(nodes))
    start = perf_counter()
    learned = LearnedRuntime(compile_seconds=GUESS).wrap(k["numpy"], k["jit"], size_of(op))
    state = ""
    if policy in ("jit", "learned"):
        fn = k["jit"] if policy == "jit" else learned
        for _ in range(case["calls"]):
            out = fn(graph.indptr, graph.indices, x)
    else:
        fn = ReorderedKernel(graph, learned, check=policy == "learned+check",
                             at_once=policy == "jit+reorder", adopt=case["suite"] == "adopt")
        for _ in range(case["calls"]):
            out = fn(x)
        state = fn.state
        if fn.in_new_order:  # map the last result back
            result, out = out, np.empty_like(out)
            out[fn.order] = result
    seconds = perf_counter() - start
    np.testing.assert_allclose(out, k["jit"](graph.indptr, graph.indices, x))
    return dict(seconds=seconds, info=state)


def all_cases():
    for name in PROGRAMS:
        for n in (30, 100, 300, 1_000, 3_000, 10_000):
            yield dict(suite="joint", name=name, calls=n), JOINT
    for kind in GRAPHS:
        for n in (10, 50):
            yield dict(suite="large", name=f"{kind}:1000000:edge", calls=n), LARGE
        for nodes, op, counts in ((100_000, "aggregate", (10, 100, 1_000)),
                                  (100_000, "edge", (10, 100, 1_000)),
                                  (1_000_000, "aggregate", (10, 100, 500)),
                                  (1_000_000, "edge", (10, 50))):
            for n in counts:
                yield dict(suite="reorder", name=f"{kind}:{nodes}:{op}", calls=n), REORDER
                if n > 10 or (nodes, op) == (1_000_000, "edge"):
                    yield dict(suite="adopt", name=f"{kind}:{nodes}:{op}", calls=n), REORDER


def load():
    """{(suite, name, calls): {policy: median seconds}}"""
    runs = defaultdict(lambda: defaultdict(list))
    for line in RUNS.open():
        r = json.loads(line)
        runs[(r["suite"], r["name"], r["calls"])][r["policy"]].append(r["seconds"])
    return {case: {p: median(v) for p, v in by.items()} for case, by in runs.items()}


def ratios(data, suite):
    """Time over the best of the suite's fixed policies."""
    fixed = dict(joint=("numpy", "jit"), reorder=("jit", "jit+reorder"),
                 adopt=("jit", "jit+reorder"), large=("jit",))[suite]
    return {case: {p: t / min(by[f] for f in fixed) for p, t in by.items()}
            for case, by in data.items() if case[0] == suite}


def report():
    data, lines = load(), []
    for suite, policies in (("joint", JOINT), ("large", LARGE), ("reorder", REORDER), ("adopt", REORDER)):
        table = ratios(data, suite)
        if not table:
            continue
        lines += [f"## {suite}: time relative to the better fixed policy", "",
                  "| case | N | best (s) | " + " | ".join(policies) + " |",
                  "|---" * (3 + len(policies)) + "|"]
        for case, row in table.items():
            best = data[case][policies[0]] / row[policies[0]]
            lines.append(f"| {case[1]} | {case[2]:,} | {best:.3g} | "
                         + " | ".join(f"{row[p]:.2f}x" for p in policies) + " |")
        for label, f in (("geo. mean", geometric_mean), ("worst", max)):
            lines.append(f"| **{label}** | | | " + " | ".join(
                f"{f([r[p] for r in table.values()]):.2f}x" for p in policies) + " |")
        lines.append("")
    text = "\n".join(lines)
    (OUT / "report.md").write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", choices=("calibrate", "run", "report"))
    parser.add_argument("--suite", choices=("joint", "large", "reorder", "adopt"))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--max-seconds", type=float, default=float("inf"))
    parser.add_argument("--worker")
    parser.add_argument("--compile")
    args = parser.parse_args()
    if args.compile:
        return compile_in_order(args.compile.split(","))
    if args.worker:
        r = json.loads(args.worker)
        work = joint_worker if r["suite"] == "joint" else reorder_worker
        return print("RESULT " + json.dumps(work(r, r["policy"])))
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command == "run":
        if args.suite != "joint":  # the joint programs use small graphs of their own
            for kind, nodes in itertools.product(GRAPHS, (100_000, 1_000_000)):
                make_graph(kind, nodes)
        run_cases("benchmarks.graph_aware", RUNS, [
            dict(**case, policy=p, trial=t) for t in range(args.trials)
            for case, policies in all_cases() if args.suite in (None, case["suite"])
            for p in policies], args.max_seconds)
    else:
        {"calibrate": calibrate, "report": report}[args.command]()


if __name__ == "__main__":
    main()
