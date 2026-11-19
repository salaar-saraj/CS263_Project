"""Cost-aware dispatch: decide once per workload, then call the chosen kernel.

Deciding per call would cost microseconds of Python per call, more than some
kernels themselves, so callers plan once for an expected number of calls.
AdaptiveRuntime needs that call count up front; OnlineRuntime does not.
"""
import math
from dataclasses import dataclass, field, replace
from time import perf_counter
from graph_runtime.costmodel import CostModel
from graph_runtime.background import BackgroundCompile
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

    With `background=True`, compilation runs in another process while NumPy
    keeps serving calls. Two ski-rental decisions replace one: spawn the
    compiler once predicted NumPy time exceeds the spawn cost, and switch once
    the extra NumPy time exceeds the cost of loading the compiled code (and
    compilation has finished). Call close() to stop unfinished compilers.
    """
    model: CostModel
    fixed_threshold: int | None = None
    background: bool = False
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

    def background_kernel(self, operation, graph):
        numpy, cached = KERNELS[operation]["numpy"], CACHED_JIT[operation]
        if cached.signatures:
            return cached
        cost = self.model.estimate(operation, graph.num_nodes, len(graph.indices))
        costs = self.model.background
        switch_after = ski_rental_threshold(
            replace(cost, compile_seconds=costs["load_seconds"][operation]))
        if switch_after is None:
            return numpy
        spawn_after = math.ceil(costs["spawn_seconds"] / cost.numpy_seconds)
        calls, job, current = 0, None, numpy

        def call(*args):
            nonlocal calls, job, current
            calls += 1
            if current is numpy:
                if job is None:
                    if calls > spawn_after:
                        job = BackgroundCompile(operation)
                        self.jobs.append(job)
                elif calls > switch_after and job.ready():
                    current = cached
            return current(*args)
        return call

    def close(self):
        for job in self.jobs:
            job.cancel()
