# Cost-aware graph runtime

Class project investigating when Numba's execution speed repays compilation
cost. Python is the correctness baseline; NumPy and Numba are selection targets.

## Setup

Requires Python 3.10+ (Numba does not support the macOS system Python 3.9;
`brew install python@3.12` works).

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
python -m benchmarks.run --operation aggregate --nodes 1000 --edges 10000
```

`benchmarks.run` measures one workload in one process (so JIT starts cold) and
appends a row per backend to `--output`. Totals for 1/10/100/1000 calls are
prefix sums of a single cold call sequence, capped by `--budget` seconds.

## Sweeps

```sh
python -m benchmarks.sweep --grid quick      # ~30 s
python -m benchmarks.sweep --grid full       # V up to 1e6, E/V in {2,10,50}, 5 trials
python -m benchmarks.summarize results/sweep_full/results.csv
```

Each sweep writes `results/sweep_<grid>/results.csv` plus `metadata.json`
(versions, CPU, thread settings, git commit). Workloads run serially with
single-threaded math libraries; reruns skip completed workloads.

## Structure

- `src/graph_runtime/graph.py`: reproducible CSR graph generation.
- `src/graph_runtime/kernels.py`: Python, NumPy, and Numba implementations.
- `src/graph_runtime/selector.py`: estimated-total-cost decision rule.
- `benchmarks/run.py`: correctness check and single-workload timing harness.
- `benchmarks/sweep.py`: fresh-process sweep over the workload grid.
- `benchmarks/summarize.py`: medians, break-even calls, and winners per workload.
- `tests/`: backend agreement, edge cases, and selector decisions.
- `docs/experiment-plan.md`: methodology and remaining research work.
- `results/`: generated measurements, ignored by Git.

## Runtime decision

For N expected calls, choose JIT when:

`compile_cost + N * jit_latency < N * numpy_latency`

Set compilation cost to zero when the required signature is already compiled.
The initial selector accepts supplied cost estimates. Workload-based model
fitting, automatic dispatch, end-to-end selector evaluation, and plots are
subsequent project milestones; this starter does not claim an implemented
adaptive runtime yet.

## Suggested milestones

1. Literature review and shared graph semantics.
2. Correct kernels and trustworthy cold/warm measurements.
3. Calibration model and integrated runtime selector.
4. Held-out evaluation, graphs, report, and demo.
