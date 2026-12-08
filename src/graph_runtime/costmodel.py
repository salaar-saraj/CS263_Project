"""Fit per-backend latency models from benchmark rows.

Steady latency is modeled as a + b*V + c*E with nonnegative coefficients,
fitted to minimize relative error (timings span ~6 orders of magnitude).
JIT compile cost is a per-operation constant: median of first call minus
steady latency. Models are only valid for the machine that produced the rows.
"""
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
import numpy as np
from graph_runtime.selector import CostEstimate

FEATURES = ("intercept", "nodes", "edges")


def fit_nonnegative(X, y):
    """Relative-error least squares; drop features with negative weights and refit."""
    active = list(range(X.shape[1]))
    while True:
        A = X[:, active] / y[:, None]
        coef, *_ = np.linalg.lstsq(A, np.ones_like(y), rcond=None)
        if (coef >= 0).all():
            full = np.zeros(X.shape[1])
            full[active] = coef
            return full
        active.pop(int(np.argmin(coef)))


@dataclass
class CostModel:
    latency: dict  # operation -> backend -> [a, b, c]
    compile_seconds: dict  # operation -> seconds
    # Background compilation (calibrate.py): spawn_seconds, plus per operation
    # load_seconds (first call from Numba's cache), ready_seconds (spawn to done),
    # thread_ready_seconds and thread_overhead_seconds (NumPy time lost meanwhile).
    background: dict = field(default_factory=dict)

    def predict(self, operation, backend, num_nodes, num_edges):
        a, b, c = self.latency[operation][backend]
        return a + b * num_nodes + c * num_edges

    def estimate(self, operation, num_nodes, num_edges) -> CostEstimate:
        return CostEstimate(numpy_seconds=self.predict(operation, "numpy", num_nodes, num_edges),
                            jit_seconds=self.predict(operation, "jit", num_nodes, num_edges),
                            compile_seconds=self.compile_seconds[operation])

    @classmethod
    def fit(cls, rows, compile_seconds=None):
        """Fit from benchmark rows; compile costs come from cold first calls
        unless given per operation."""
        groups = {}
        for r in rows:
            groups.setdefault((r["operation"], r["backend"]), []).append(r)
        latency, fitted_compile = {}, {}
        for (op, backend), rs in groups.items():
            X = np.array([[1.0, float(r["nodes"]), float(r["edges"])] for r in rs])
            y = np.array([float(r["steady_median_seconds"]) for r in rs])
            latency.setdefault(op, {})[backend] = fit_nonnegative(X, y).tolist()
            if backend == "jit" and compile_seconds is None:
                fitted_compile[op] = median(float(r["first_call_seconds"])
                                            - float(r["steady_median_seconds"]) for r in rs)
        return cls(latency, compile_seconds or fitted_compile)

    def save(self, path):
        Path(path).write_text(json.dumps(dict(features=FEATURES, latency=self.latency,
                                              compile_seconds=self.compile_seconds,
                                              background=self.background), indent=2))

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        return cls(data["latency"], data["compile_seconds"], data.get("background", {}))


def read_rows(path):
    with Path(path).open() as file:
        return list(csv.DictReader(file))
