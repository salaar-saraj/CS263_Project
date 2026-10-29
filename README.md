# Cost-aware graph runtime

Class project investigating when Numba's execution speed repays compilation
cost. Python is the correctness baseline; NumPy and Numba are selection targets.

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
python -m benchmarks.run --operation aggregate --nodes 1000 --edges 10000 --calls 10
```

Run each benchmark command in a fresh process to capture cold compilation.
Results go to `results/benchmark.csv`; choose a different `--output` for each run
because the command overwrites that file.

## Structure

- `src/graph_runtime/graph.py`: reproducible CSR graph generation.
- `src/graph_runtime/kernels.py`: Python, NumPy, and Numba implementations.
- `src/graph_runtime/selector.py`: estimated-total-cost decision rule.
- `benchmarks/run.py`: correctness check and single-workload timing harness.
- `tests/`: backend agreement, edge cases, and selector decisions.
- `docs/experiment-plan.md`: methodology and remaining research work.
- `results/`: generated measurements, ignored by Git.

## Runtime decision

For N expected calls, choose JIT when:

`compile_cost + N * jit_latency < N * numpy_latency`

Set compilation cost to zero when the required signature is already compiled.
The initial selector accepts supplied cost estimates. Workload-based model
fitting, automatic dispatch, end-to-end selector evaluation, sweep automation,
and plots are subsequent project milestones; this starter does not claim an
implemented adaptive runtime yet.

## Suggested milestones

1. Literature review and shared graph semantics.
2. Correct kernels and trustworthy cold/warm measurements.
3. Calibration model and integrated runtime selector.
4. Held-out evaluation, graphs, report, and demo.
