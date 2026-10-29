"""Initial policy. Calibration/model fitting belongs outside this module."""
from dataclasses import dataclass


@dataclass(frozen=True)
class CostEstimate:
    numpy_seconds: float
    jit_seconds: float
    compile_seconds: float

    def __post_init__(self):
        from math import isfinite
        if any(not isfinite(v) or v < 0 for v in
               (self.numpy_seconds, self.jit_seconds, self.compile_seconds)):
            raise ValueError("Costs must be finite and nonnegative")


def choose_backend(cost: CostEstimate, expected_calls: int, *, compiled=False) -> str:
    """Minimize estimated total cost; ties favor NumPy.

    Estimates must match operation, workload, dtype, and machine. Compilation
    state is per Numba signature, not per graph instance.
    """
    if expected_calls < 1:
        raise ValueError("expected_calls must be positive")
    jit_total = (0 if compiled else cost.compile_seconds) + expected_calls * cost.jit_seconds
    return "jit" if jit_total < expected_calls * cost.numpy_seconds else "numpy"
