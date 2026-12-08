"""Cost-aware dispatch: decide once per workload, then call the chosen kernel.

Deciding per call would cost microseconds of Python per call, more than some
kernels themselves, so callers plan once for an expected number of calls.
AdaptiveRuntime needs that call count up front; OnlineRuntime does not.
"""
import math
from dataclasses import dataclass, field, replace
from time import perf_counter
from graph_runtime.costmodel import CostModel
from graph_runtime.background import BackgroundCompile, ThreadCompile
from graph_runtime.kernels import CACHED_JIT, KERNELS
from graph_runtime.selector import choose_backend


@dataclass
class Decision:
    operation: str
    backend: str
    expected_calls: int
    compiled: bool
    overhead_seconds: float


@dataclass
class AdaptiveRuntime:
    model: CostModel
    decisions: list = field(default_factory=list)

    def plan(self, operation, graph, expected_calls):
        """Return the kernel to call `expected_calls` times on `graph`."""
        start = perf_counter()
        # Numba compiles per signature; all inputs here share one signature.
        compiled = bool(KERNELS[operation]["jit"].signatures)
        cost = self.model.estimate(operation, graph.num_nodes, len(graph.indices))
        backend = choose_backend(cost, expected_calls, compiled=compiled)
        self.decisions.append(Decision(operation, backend, expected_calls, compiled,
                                       perf_counter() - start))
        return KERNELS[operation][backend]

    def run(self, operation, graph, features=None, expected_calls=1):
        args = (graph.indptr, graph.indices) + ((features,) if operation == "aggregate" else ())
        return self.plan(operation, graph, expected_calls)(*args)


def ski_rental_threshold(cost):
    """NumPy calls whose extra cost over JIT adds up to one compilation.

    Renting (NumPy) until then and buying (compiling) after is the classic
    deterministic ski-rental policy: with accurate costs, its total is within 2x
    of the best choice made knowing the call count. None means JIT never pays.
    """
    gain = cost.numpy_seconds - cost.jit_seconds
    return math.ceil(cost.compile_seconds / gain) if gain > 0 else None


@dataclass
class OnlineRuntime:
    """Pick backends without knowing how many calls will follow.

    Starts each workload on NumPy and switches to JIT after a number of calls:
    the cost model's ski-rental threshold by default, or `fixed_threshold` calls
    for every workload, like the invocation counters of JVM-style tiered JITs.

    With `background="process"` (or True), compilation runs in another process
    while NumPy keeps serving calls. Two ski-rental decisions replace one: spawn
    the compiler once predicted NumPy time exceeds the spawn cost, and switch
    once the extra NumPy time exceeds the cost of loading the compiled code (and
    compilation has finished). With `background="thread"`, a thread of this
    process compiles; the only cost to the caller is NumPy slowed by contention
    meanwhile, so the thread starts once the extra NumPy time exceeds that cost,
    and the switch happens as soon as compilation finishes (nothing to load).
    Call close() to stop unfinished compilers.

    With `measure=True` (inline compilation only), each NumPy call is timed and
    the time lost is its measured duration minus the predicted JIT latency, so
    errors in the predicted NumPy latency no longer move the switch point; only
    the JIT latency and compile cost are still predicted.
    """
    model: CostModel
    fixed_threshold: int | None = None
    background: bool | str = False
    measure: bool = False
    jobs: list = field(default_factory=list)

    def switch_point(self, operation, graph):
        if self.fixed_threshold is not None:
            return self.fixed_threshold
        cost = self.model.estimate(operation, graph.num_nodes, len(graph.indices))
        return ski_rental_threshold(cost)

    def kernel(self, operation, graph):
        """Return a callable that counts calls and switches backend at the threshold."""
        if self.background:
            return self.background_kernel(operation, graph)
        if self.measure:
            return self.measured_kernel(operation, graph)
        kernels = KERNELS[operation]
        if kernels["jit"].signatures:  # already compiled: nothing left to amortize
            return kernels["jit"]
        threshold = self.switch_point(operation, graph)
        if threshold is None:
            return kernels["numpy"]
        if threshold == 0:
            return kernels["jit"]
        numpy, jit = kernels["numpy"], kernels["jit"]
        calls = 0

        def call(*args):
            nonlocal calls
            calls += 1
            return (numpy if calls <= threshold else jit)(*args)
        return call

    def measured_kernel(self, operation, graph):
        numpy, jit = KERNELS[operation]["numpy"], KERNELS[operation]["jit"]
        if jit.signatures:
            return jit
        cost = self.model.estimate(operation, graph.num_nodes, len(graph.indices))
        jit_seconds, compile_seconds = cost.jit_seconds, cost.compile_seconds
        lost, current = 0.0, numpy

        def call(*args):
            nonlocal lost, current
            if current is numpy and lost >= compile_seconds:
                current = jit
            if current is jit:
                return jit(*args)
            start = perf_counter()
            out = numpy(*args)
            lost += perf_counter() - start - jit_seconds
            return out
        return call

    def background_kernel(self, operation, graph):
        thread = self.background == "thread"
        numpy = KERNELS[operation]["numpy"]
        target = KERNELS[operation]["jit"] if thread else CACHED_JIT[operation]
        if target.signatures:
            return target
        cost = self.model.estimate(operation, graph.num_nodes, len(graph.indices))
        costs = self.model.background
        if thread:
            spawn_after = ski_rental_threshold(
                replace(cost, compile_seconds=costs["thread_overhead_seconds"][operation]))
            switch_after = 0
            if spawn_after is None:
                return numpy
            start = lambda: ThreadCompile(operation, target)
        else:
            switch_after = ski_rental_threshold(
                replace(cost, compile_seconds=costs["load_seconds"][operation]))
            if switch_after is None:
                return numpy
            spawn_after = math.ceil(costs["spawn_seconds"] / cost.numpy_seconds)
            start = lambda: BackgroundCompile(operation)
        cached = target
        calls, job, current = 0, None, numpy

        def call(*args):
            nonlocal calls, job, current
            calls += 1
            if current is numpy:
                if job is None:
                    if calls > spawn_after:
                        job = start()
                        self.jobs.append(job)
                elif calls > switch_after and job.ready():
                    current = cached
            return current(*args)
        return call

    def close(self):
        for job in self.jobs:
            job.cancel()


@dataclass
class StreamRuntime:
    """Backend choice for a stream of calls on changing graphs (e.g. GNN mini-batches).

    Numba compiles once per type signature, so one compilation serves every later
    graph. Per-graph policies restart their count on each new graph and may never
    compile; this runtime instead accumulates, per operation, the time each NumPy
    call is predicted to lose to JIT on that call's graph, and compiles once the
    total reaches a threshold (ski rental with varying rent).

    The threshold is the compile cost unless the application supplies
    `hint_calls`, a predicted total number of calls, which may be wrong (e.g.
    early stopping). Following learning-augmented ski rental (Purohit, Svitkina
    and Kumar, NeurIPS 2018), with trust `trust` (lambda in [0, 1]): if the hint
    predicts that compiling pays off, compile at lambda x compile cost of lost
    time, else at compile cost / lambda. trust=1 ignores the hint; trust=0 obeys
    it outright (compile at once or never, like AdaptiveRuntime). With exact
    costs and unit rent this is (1 + lambda)-competitive when the hint is right
    and (1 + 1/lambda)-competitive when it is wrong. `fixed_threshold` instead
    compiles after that many calls of the operation, across graphs.
    """
    model: CostModel
    hint_calls: int | None = None
    trust: float = 1.0
    fixed_threshold: int | None = None
    lost: dict = field(default_factory=dict)  # operation -> predicted seconds lost to NumPy
    calls: dict = field(default_factory=dict)  # operation -> calls so far
    # (operation, V, E) -> (gain, compile seconds): estimating costs ~1 us per call,
    # a third of a tiny graph's NumPy call, and mini-batch shapes repeat.
    estimates: dict = field(default_factory=dict)

    def threshold(self, operation, compile_seconds, calls, lost):
        if self.hint_calls is None or self.trust == 1.0:
            return compile_seconds
        mean_gain = lost / calls if calls else 0.0
        if mean_gain * self.hint_calls >= compile_seconds:  # hint says compiling pays off
            return self.trust * compile_seconds
        return compile_seconds / self.trust if self.trust > 0 else math.inf

    def run(self, operation, graph, *args):
        kernels = KERNELS[operation]
        if kernels["jit"].signatures:
            return kernels["jit"](*args)
        calls = self.calls.get(operation, 0) + 1
        lost = self.lost.get(operation, 0.0)
        self.calls[operation] = calls
        if self.fixed_threshold is not None:
            use_jit = calls > self.fixed_threshold
        else:
            key = (operation, graph.num_nodes, len(graph.indices))
            if (estimate := self.estimates.get(key)) is None:
                cost = self.model.estimate(*key)
                estimate = self.estimates[key] = (max(0.0, cost.numpy_seconds - cost.jit_seconds),
                                                  cost.compile_seconds)
            gain, compile_seconds = estimate
            # The hint test includes this call's gain, so a first-call decision is possible.
            use_jit = lost >= self.threshold(operation, compile_seconds, calls, lost + gain)
            if not use_jit:
                self.lost[operation] = lost + gain
        return (kernels["jit"] if use_jit else kernels["numpy"])(*args)
