"""Choosing a backend when costs are unknown or change: LearnedRuntime in fresh processes.

  calibrate  fit a cost model for the four kernels and record how long that took
  run        all cases (resumes; --max-seconds stops early, --suite picks one suite)
  overhead   per-call cost of each runtime around an (almost) empty kernel
  report     tables, written to results/learned/report.md

Suites:
  steady   one input repeated N times: four kernels, three sizes
  dynamic  costs that change during the run: growing / shrinking graphs, and a
           dense kernel whose faster backend flips from JIT to NumPy
  busy     other processes load every core, from the start or from call N/4 on
  program  four kernels one after another, sharing one runtime

Policies:
  numpy, jit        always that backend
  counter-100       compile after 100 calls
  static-ski        break-even threshold computed once, for the first input
  calibrated        StreamRuntime: offline cost model, evaluated for each input
  learned           LearnedRuntime: no model, compile cost guessed as 0.15 s
  learned-low/high  the same with the guess 10x too small / too large
  learned-every     times every call, instead of sampling short ones
  learned-stay      never goes back to NumPy after compiling
  learned-high-sep  (program) learned-high without sharing observed compile costs
Every policy is charged its own overhead. Calibration time is reported apart.
"""
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median
from time import perf_counter, time
from types import SimpleNamespace
import numpy as np

OUT = Path(os.environ.get("RESULTS", "results")) / "learned"
MODEL, RUNS = OUT / "costmodel.json", OUT / "runs.jsonl"
WIDTH = 16  # feature width of the edge and linear kernels
GUESS = 0.15
THREAD_ENV = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                               "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
OPS = ("aggregate", "edge", "linear", "degree")
BASE = ("numpy", "jit", "counter-100", "calibrated", "learned")
VARIANTS = ("learned-low", "learned-high", "learned-every", "learned-stay")
MAX_SECONDS_PER_RUN = 10.0  # skip cases whose slower fixed backend would exceed this


def kernels(op):
    from graph_runtime import kernels as k
    return {"edge": k.EDGE_MESSAGE_KERNELS, "linear": k.LINEAR_KERNELS, **k.KERNELS}[op]


def make_args(op, nodes, seed):
    from graph_runtime.graph import random_graph
    rng = np.random.default_rng(seed)
    if op == "linear":
        return rng.random((nodes, WIDTH)), rng.random((WIDTH, WIDTH))
    graph = random_graph(nodes, nodes * 10, seed=seed)
    features = {"aggregate": (nodes,), "edge": (nodes, WIDTH)}.get(op)
    return (graph.indptr, graph.indices) + ((rng.random(features),) if features else ())


def size_of(op):
    if op == "linear":
        return lambda x, w: x.size
    return lambda indptr, indices, *_: indptr.size + indices.size


def shape(op, args):
    """(nodes, edges) as the cost model sees them; dense inputs have no edges."""
    return (len(args[0]), 0) if op == "linear" else (len(args[0]) - 1, len(args[1]))


def make_case(case, seed):
    """Phases of one run: [(op, inputs, calls per input)]."""
    suite, name, n = case["suite"], case["name"], case["calls"]
    if suite in ("steady", "busy"):
        op, nodes = name.split(":")[:2]
        return [(op, [make_args(op, int(nodes), seed)], n)]
    if suite == "program":
        return [(op, [make_args(op, 3_000, seed)], n) for op in OPS]
    if name == "flip":  # many tiny batches, then large ones
        return [("linear", [make_args("linear", 4, seed)], n),
                ("linear", [make_args("linear", 20_000, seed)], n // 200)]
    sizes = [int(v) for v in np.geomspace(100, 100_000, 40)]
    inputs = [make_args("aggregate", v, seed + i) for i, v in enumerate(sizes)]
    return [("aggregate", inputs[::-1] if name == "shrink" else inputs, n // len(sizes))]


def all_cases(model):
    for op in OPS:
        for nodes in (30, 3_000, 50_000):
            for n in (10, 100, 1_000, 10_000):
                cost = model.estimate(op, nodes, 0 if op == "linear" else nodes * 10)
                if n * max(cost.numpy_seconds, cost.jit_seconds) <= MAX_SECONDS_PER_RUN:
                    yield dict(suite="steady", name=f"{op}:{nodes}", calls=n), BASE + VARIANTS
    for name, counts in (("grow", (400, 4_000)), ("shrink", (400, 4_000)),
                         ("flip", (100_000, 400_000))):
        for n in counts:
            policies = BASE + (() if name == "flip" else ("static-ski",)) + ("learned-stay",)
            yield dict(suite="dynamic", name=name, calls=n), policies
    for start in ("start", "mid"):
        for op in ("aggregate", "edge"):
            for n in (30, 100, 300):
                yield dict(suite="busy", name=f"{op}:50000:{start}", calls=n), BASE
    for n in (100, 1_000, 10_000):
        yield (dict(suite="program", name="four kernels", calls=n),
               BASE + ("learned-high", "learned-high-sep"))


def make_caller(policy, model):
    """policy -> function(op, first input) -> callable for that operation."""
    from graph_runtime import runtime as rt
    from graph_runtime.learned import LearnedRuntime
    if policy in ("numpy", "jit"):
        return lambda op, first: kernels(op)[policy]
    if policy == "counter-100":
        def counted(op, first):
            numpy, jit, calls = kernels(op)["numpy"], kernels(op)["jit"], 0

            def call(*args):
                nonlocal calls
                calls += 1
                return (numpy if calls <= 100 else jit)(*args)
            return call
        return counted
    if policy in ("calibrated", "static-ski"):
        for op in OPS:
            rt.KERNELS[op] = kernels(op)  # these runtimes look kernels up by name

        def as_graph(op, args):
            nodes, edges = shape(op, args)
            return SimpleNamespace(num_nodes=nodes, indices=range(edges))
        if policy == "static-ski":
            return lambda op, first: rt.OnlineRuntime(model).kernel(op, as_graph(op, first))
        stream, graphs = rt.StreamRuntime(model), {}

        def streamed(op, first):
            def call(*args):
                # Applications hold graph objects already: build each only once.
                graph = graphs.get(id(args[0]))
                if graph is None:
                    graph = graphs[id(args[0])] = as_graph(op, args)
                return stream.run(op, graph, *args)
            return call
        return streamed
    guess = GUESS * (0.1 if "low" in policy else 10 if "high" in policy else 1)
    new = lambda: LearnedRuntime(compile_seconds=guess, revise="stay" not in policy,
                                 sample_every=1 if "every" in policy else None)
    shared = new()
    return lambda op, first: (new() if policy.endswith("-sep") else shared).wrap(
        kernels(op)["numpy"], kernels(op)["jit"], size_of(op))


def start_hogs():
    """One memory-copying process per core, stopped until the returned pids get SIGCONT."""
    code = ("import numpy as np, os, signal\na = np.ones(4_000_000); b = a.copy()\n"
            "print('ready', flush=True)\nos.kill(os.getpid(), signal.SIGSTOP)\n"
            "while True: np.copyto(b, a)")
    hogs = [subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
            for _ in range(os.cpu_count())]
    for h in hogs:
        h.stdout.readline()
    return hogs


def worker(case, policy, seed):
    from graph_runtime.costmodel import CostModel
    caller = make_caller(policy, CostModel.load(MODEL))
    phases = make_case(case, seed)
    hogs, wake_at = [], -1
    if case["suite"] == "busy":
        hogs = start_hogs()
        wake_at = 0 if case["name"].endswith("start") else case["calls"] // 4
    seconds = []
    try:
        fns = {}
        for op, inputs, repeat in phases:
            if wake_at == 0:
                for h in hogs:
                    h.send_signal(signal.SIGCONT)
            start = perf_counter()
            if op not in fns:
                fns[op] = caller(op, inputs[0])
            fn = fns[op]
            if wake_at > 0:
                for _ in range(wake_at):
                    fn(*inputs[0])
                for h in hogs:
                    h.send_signal(signal.SIGCONT)
                repeat -= wake_at
            for args in inputs:
                for _ in range(repeat):
                    out = fn(*args)
            seconds.append(perf_counter() - start)
            np.testing.assert_allclose(out, kernels(op)["numpy"](*inputs[-1]))
    finally:
        for h in hogs:
            h.kill()
            h.wait()
    compiled = [op for op in fns if kernels(op)["jit"].signatures]
    print("RESULT " + json.dumps(dict(phase_seconds=seconds, compiled=compiled)))


def calibrate():
    """Same procedure as graph_runtime.calibrate, for this benchmark's kernels."""
    from graph_runtime.costmodel import CostModel
    start = perf_counter()
    rows, compile_seconds = [], {}
    for op in OPS:
        for i, nodes in enumerate((10, 100, 1_000, 10_000, 100_000)):
            args = make_args(op, nodes, 1_000 + i)
            for backend in ("numpy", "jit"):
                fn, times = kernels(op)[backend], []
                fn(*args)
                for _ in range(5):
                    t = perf_counter()
                    fn(*args)
                    times.append(perf_counter() - t)
                v, e = shape(op, args)
                rows.append(dict(operation=op, backend=backend, nodes=v, edges=e,
                                 steady_median_seconds=median(times)))
        compile_seconds[op] = median(
            float(subprocess.run([sys.executable, "-m", "benchmarks.learned", "--compile", op],
                                 check=True, capture_output=True, text=True).stdout)
            for _ in range(3))
    model = CostModel.fit(rows, compile_seconds)
    seconds = perf_counter() - start
    model.save(MODEL)
    (OUT / "calibration.json").write_text(json.dumps(dict(seconds=seconds)))
    print(f"Calibrated four kernels in {seconds:.1f} s; compile {compile_seconds}")


def compile_once(op):
    args = make_args(op, 10, 0)
    fn = kernels(op)["jit"]
    start = perf_counter()
    fn(*args)
    print(perf_counter() - start)


def overhead():
    """Microseconds each runtime adds to a call, against calling the kernel directly."""
    from graph_runtime.costmodel import CostModel
    from graph_runtime.learned import LearnedRuntime
    model = CostModel.load(MODEL)
    op, args = "aggregate", make_args("aggregate", 10, 0)
    noop = lambda *a: None
    jit = kernels(op)["jit"]
    fake = SimpleNamespace(signatures=[], compile=lambda s: None)
    variants = {"learned, untimed call": dict(sample_every=10**9),
                "learned, timed call": dict(sample_every=1)}

    def cost(fn, calls=100_000):
        best = float("inf")
        for _ in range(7):
            t = perf_counter()
            for _ in range(calls):
                fn(*args)
            best = min(best, perf_counter() - t)
        return best / calls * 1e6
    bare, out = cost(noop), {}
    for name, kw in variants.items():
        out[name + ", before compiling"] = cost(LearnedRuntime(
            compile_seconds=1e9, **kw).wrap(noop, fake, size_of(op))) - bare

    class Compiled:
        signatures = [1]

        def __call__(self, *a):
            return None
    bare_compiled = cost(Compiled())
    out["learned, timed call, after compiling"] = cost(LearnedRuntime(
        sample_every=1).wrap(noop, Compiled(), size_of(op))) - bare_compiled
    from graph_runtime import runtime as rt
    rt.KERNELS[op] = dict(numpy=noop, jit=fake)
    graph = SimpleNamespace(num_nodes=10, indices=range(100))
    model.compile_seconds[op] = 1e9
    stream = rt.StreamRuntime(model)
    out["calibrated (StreamRuntime)"] = cost(lambda *a: stream.run(op, graph, *a)) - bare
    rt.KERNELS[op]["jit"] = jit
    (OUT / "overhead.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(f"{k}: {v:.2f} us")


def run(args):
    from graph_runtime.costmodel import CostModel
    run_cases("benchmarks.learned", RUNS, [
        dict(**case, policy=p, trial=t) for t in range(args.trials)
        for case, policies in all_cases(CostModel.load(MODEL))
        if args.suite in (None, case["suite"]) for p in policies], args.max_seconds)


def run_cases(module, path, cases, max_seconds):
    """Run each case in a fresh `python -m module --worker`, skipping those in `path`."""
    lock = path.with_name("lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # two copies would disturb each other
    key = lambda r: (r["suite"], r["name"], r["calls"], r["policy"], r["trial"])
    done = {key(json.loads(line)) for line in path.open()} if path.exists() else set()
    todo = [r for r in cases if key(r) not in done]
    started = time()
    for i, r in enumerate(todo, 1):
        if time() - started > max_seconds:
            print(f"Stopped with {len(todo) - i + 1} runs left; rerun to resume.")
            return
        slept = True
        while slept:
            wall, awake = time(), perf_counter()
            out = subprocess.run([sys.executable, "-m", module, "--worker", json.dumps(r)],
                                 env={**os.environ, **THREAD_ENV}, check=True,
                                 capture_output=True, text=True).stdout
            # On macOS perf_counter stops while the machine sleeps and time() does not.
            slept = (time() - wall) - (perf_counter() - awake) > 0.5
            if slept:
                print("The machine slept during a run: repeating that run.", flush=True)
        r.update(json.loads(out.split("RESULT ", 1)[1]))
        with path.open("a") as file:
            file.write(json.dumps(r) + "\n")
    print(f"All {len(todo)} runs done.")


def load():
    """{(suite, name, calls): {policy: median over trials of [seconds per phase]}}"""
    runs = defaultdict(lambda: defaultdict(list))
    for line in RUNS.open():
        r = json.loads(line)
        runs[(r["suite"], r["name"], r["calls"])][r["policy"]].append(r["phase_seconds"])
    return {case: {p: [median(x) for x in zip(*trials)] if case[0] == "program"
                   else [median(sum(t) for t in trials)] for p, trials in by.items()}
            for case, by in runs.items()}


def ratios(data, suite):
    """{case: {policy: time / best fixed backend}}; `program` picks the best per kernel."""
    return {case: {p: sum(s) / sum(map(min, zip(by["numpy"], by["jit"])))
                   for p, s in by.items()}
            for case, by in data.items() if case[0] == suite}


def report():
    data = load()
    lines = []
    for suite in ("steady", "dynamic", "busy", "program"):
        table = ratios(data, suite)
        if not table:
            continue
        policies = list(dict.fromkeys(p for row in table.values() for p in row))
        lines += [f"## {suite}: time relative to the best fixed backend", "",
                  "| case | N | " + " | ".join(policies) + " |", "|---" * (2 + len(policies)) + "|"]
        for (_, name, n), row in table.items():
            lines.append(f"| {name} | {n:,} | " + " | ".join(
                f"{row[p]:.2f}x" if p in row else "" for p in policies) + " |")
        for label, f in (("geo. mean", geometric_mean), ("worst", max)):
            lines.append(f"| **{label}** | | " + " | ".join(
                f"{f([r[p] for r in table.values() if p in r]):.2f}x" for p in policies) + " |")
        lines.append("")
    if (OUT / "calibration.json").exists():
        s = json.loads((OUT / "calibration.json").read_text())["seconds"]
        lines += [f"Offline calibration for the four kernels: {s:.1f} s (not included above).", ""]
    if (OUT / "overhead.json").exists():
        lines += ["| overhead per call | us |", "|---|---|"]
        lines += [f"| {k} | {v:.2f} |" for k, v in
                  json.loads((OUT / "overhead.json").read_text()).items()]
    text = "\n".join(lines) + "\n"
    (OUT / "report.md").write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", choices=("calibrate", "run", "overhead", "report"))
    parser.add_argument("--suite", choices=("steady", "dynamic", "busy", "program"))
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--max-seconds", type=float, default=float("inf"))
    parser.add_argument("--worker")
    parser.add_argument("--compile")
    args = parser.parse_args()
    if args.worker:
        r = json.loads(args.worker)
        return worker(r, r["policy"], 100 + r["trial"])
    if args.compile:
        return compile_once(args.compile)
    OUT.mkdir(parents=True, exist_ok=True)
    {"calibrate": calibrate, "overhead": overhead, "report": report,
     "run": lambda: run(args)}[args.command]()


if __name__ == "__main__":
    main()
