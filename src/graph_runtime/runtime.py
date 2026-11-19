"""Cost-aware dispatch: decide once per workload, then call the chosen kernel.

Deciding per call would cost microseconds of Python per call, more than some
kernels themselves, so callers plan once for an expected number of calls.
AdaptiveRuntime needs that call count up front; OnlineRuntime does not.
"""
import math
from dataclasses import dataclass, field
from time import perf_counter
from graph_runtime.costmodel import CostModel
from graph_runtime.kernels import KERNELS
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
    """
    model: CostModel
    fixed_threshold: int | None = None

    def switch_point(self, operation, graph):
        if self.fixed_threshold is not None:
            return self.fixed_threshold
        cost = self.model.estimate(operation, graph.num_nodes, len(graph.indices))
        return ski_rental_threshold(cost)

    def kernel(self, operation, graph):
        """Return a callable that counts calls and switches backend at the threshold."""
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
