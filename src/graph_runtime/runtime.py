"""Cost-aware dispatch: decide once per workload, then call the chosen kernel.

Deciding per call would cost microseconds of Python per call, more than some
kernels themselves, so callers plan once for an expected number of calls.
"""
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
