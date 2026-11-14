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
python -m benchmarks.evaluate                # fit cost model, test selector
python -m benchmarks.endtoend                # real AdaptiveRuntime runs (~20 min)
```

Each sweep writes `results/sweep_<grid>/results.csv` plus `metadata.json`
(versions, CPU, thread settings, git commit). Workloads run serially with
single-threaded math libraries; reruns skip completed workloads.

Run sweeps in a foreground terminal on a plugged-in machine. On macOS, sweeps
launched as background jobs measured large workloads up to 2.7x slower, and
unevenly across backends (JIT more than NumPy), which skews break-even points.

## Structure

- `src/graph_runtime/graph.py`: reproducible CSR graph generation.
- `src/graph_runtime/kernels.py`: Python, NumPy, and Numba implementations.
- `src/graph_runtime/selector.py`: estimated-total-cost decision rule.
- `src/graph_runtime/costmodel.py`: latency/compile-cost model fitted from sweep rows.
- `src/graph_runtime/runtime.py`: `AdaptiveRuntime`, which plans a backend per workload.
- `benchmarks/run.py`: correctness check and single-workload timing harness.
- `benchmarks/sweep.py`: fresh-process sweep over the workload grid.
- `benchmarks/summarize.py`: medians, break-even calls, and winners per workload.
- `benchmarks/evaluate.py`: held-out evaluation of the cost model and selector.
- `benchmarks/endtoend.py`: fresh-process runs of `AdaptiveRuntime` on unseen workloads.
- `tests/`: backend agreement, edge cases, and selector decisions.
- `docs/experiment-plan.md`: methodology and remaining research work.
- `results/`: generated measurements, ignored by Git.

## Runtime decision

For N expected calls, choose JIT when:

`compile_cost + N * jit_latency < N * numpy_latency`

Set compilation cost to zero when the required signature is already compiled.
`costmodel.py` learns the costs from sweep measurements: steady latency as
`a + b·V + c·E` per backend (nonnegative, fitted for relative error) and
compile cost as a per-operation constant. `AdaptiveRuntime.plan` checks
whether Numba has already compiled the kernel, applies the rule once per
workload, and returns the kernel to call. Deciding once rather than per call
matters: planning costs ~1 µs, more than a small degree-count call.

## Progress

| | Milestone | Status |
|---|---|---|
| 1 | Environment, kernels (Python / NumPy / Numba), correctness tests | ✅ Done |
| 2 | Cold-start benchmark harness, fresh-process sweep, summary script | ✅ Done |
| 2b | Full sweep: 2 ops × 5 sizes × 3 densities × 5 trials (150 runs) | ✅ Done |
| 3 | Calibrated cost model + automatic dispatch | ✅ Done |
| 4a | Held-out selector evaluation vs fixed strategies and oracle | ✅ Done |
| 4b | End-to-end selector runs on unseen sizes, densities, near break-even | ✅ Done |
| 4c | Calibration cost, plots | 🔲 Next |
| 5 | Literature survey, report, demo | 🔲 |

## Results so far

Full sweep, Apple M5, Python 3.12.16, NumPy 2.5.4, Numba 0.68.1, single
thread, 5 trials each (median shown; trial-to-trial spread is typically 5%).
Reproduce with the commands under [Sweeps](#sweeps).

### Neighbor aggregation: JIT wins, but only once its compile cost is repaid

Compiling the JIT kernel costs a roughly fixed **~130 ms**. After that it runs
**2–10× faster** than NumPy per call:

| JIT speedup per call | E/V = 2 | E/V = 10 | E/V = 50 |
|---|---|---|---|
| V = 100 | 5.0× | 7.7× | 9.2× |
| V = 1,000 | 4.7× | 10.0× | 9.0× |
| V = 10,000 | 3.7× | 7.1× | 9.0× |
| V = 100,000 | 2.0× | 5.3× | 8.6× |
| V = 1,000,000 | 1.8× | 5.2× | 6.5× |

Whether that pays off depends on how many calls share the compile cost.
**Break-even** is the number of calls after which cold JIT's total time beats
NumPy's:

| Break-even calls | E/V = 2 | E/V = 10 | E/V = 50 |
|---|---|---|---|
| V = 100 | 70,010 | 25,700 | 6,009 |
| V = 1,000 | 20,639 | 3,307 | 686 |
| V = 10,000 | 3,006 | 361 | 68 |
| V = 100,000 | 310 | 36 | 7 |
| V = 1,000,000 | 31 | 4 | **1** |

The fastest backend for a given total workload (E/V = 10) therefore shifts
from NumPy to JIT as graphs grow and calls increase:

| Fastest overall | 1 call | 10 calls | 100 calls | 1,000 calls |
|---|---|---|---|---|
| V = 100 | NumPy | NumPy | NumPy | NumPy |
| V = 1,000 | NumPy | NumPy | NumPy | NumPy |
| V = 10,000 | NumPy | NumPy | NumPy | **JIT** |
| V = 100,000 | NumPy | NumPy | **JIT** | **JIT** |
| V = 1,000,000 | NumPy | **JIT** | **JIT** | **JIT** |

Memory also favors JIT: NumPy's aggregation allocates O(E) temporaries
(808 MB peak at V = 10⁶, E = 5×10⁷) versus O(V) for JIT (8 MB).

### Degree counting: JIT never pays off

CSR degree is a single `np.diff`, which is already optimal. JIT ties NumPy at
large sizes and saves under 1 µs per call at small sizes, so break-even is
**~100,000 to over a million calls** everywhere. NumPy wins at every measured
call count.

### What this means

- **Neither fixed strategy is best everywhere.** Always-NumPy loses badly on
  large, repeated aggregation; always-JIT wastes ~130 ms on small or one-off
  work. That gap is what a cost-aware selector can capture.
- **The decision depends on work per call × number of calls.** Break-even
  falls roughly in proportion to edge count, so a model in terms of V and E
  should predict it well.
- **JIT only helps where NumPy has overhead to remove.** Aggregation needs
  several NumPy passes and temporaries that a fused loop avoids; degree
  counting does not.

### Cost-aware selector on held-out workloads

The cost model is fitted on V ∈ {100, 10⁴, 10⁶} (trials 0–2) and tested on
V ∈ {10³, 10⁵} (trials 3–4), so no test timing is used for fitting. Each
test case is a workload plus a call count N ∈ {1, 10, 100, 1000}: 12
workloads × 4 = 48 cases. The selector is charged the measured cold total of
the backend it picks, plus its planning overhead.

| Strategy | Time vs oracle (geo. mean) | Worst case | Summed time |
|---|---|---|---|
| **Cost-aware selector** | **1.01×** | **1.05×** | **5.53 s** |
| Always NumPy | 1.16× | 8.11× | 31.31 s |
| Always JIT | 89.89× | 5,872× | 10.11 s |
| Oracle (best per case) | 1.00× | 1.00× | 5.53 s |

- The selector picked the oracle's backend in **48/48** cases. Its only
  loss is the ~1 µs planning overhead, which is the 1.05× worst case on the
  tiniest workloads.
- Predicted break-even points track measured ones for aggregation (e.g. 38
  predicted vs 36 measured at V = 10⁵, E = 10⁶; 8 vs 7 at E = 5×10⁶).
- Latency prediction error is 6–9% (median) except JIT aggregation (27%),
  whose cost depends on memory behavior that a linear model only roughly
  captures. Those errors did not change any decision, because the winner is
  usually decided by a wide margin.

Full report: `results/evaluation/report.md` after running
`python -m benchmarks.evaluate`.

### End-to-end: the real runtime on unseen workloads

Here `AdaptiveRuntime` itself runs, each strategy in its own fresh process
(cold JIT), 3 trials per case (median shown). The workloads are harder than
the held-out test above:

- **New densities**: E/V = 5 and 25, absent from the sweep.
- **Extrapolation**: V = 30 and V = 3×10⁶, outside the training range.
- **Near break-even**: for each workload, N at half and double the model's
  predicted break-even, where a wrong guess costs time.

43 cases (8 workloads × 4–6 call counts), 387 processes, using the cost model
fitted only on the training split.

| Strategy | Time vs best fixed backend (geo. mean) | Worst case |
|---|---|---|
| **Adaptive runtime** | **1.02×** | **1.55×** |
| Always NumPy | 1.37× | 5.46× |
| Always JIT | 4.71× | 7,216× |

- **41/43 correct picks.** Both misses were near-ties costing about 1%:
  V = 3×10⁶, E = 3×10⁷ at N = 1 (NumPy 0.171 s vs JIT 0.168 s), and degree
  counting at 79,108 calls, where JIT and NumPy differ by about 1%.
- **Break-even predictions held up.** In 6 of 7 aggregation workloads, NumPy
  won at half the predicted break-even and JIT won at double it, including
  both sizes outside the training range. In the seventh (V = 3×10⁶,
  E = 3×10⁷), JIT already edges out NumPy at N = 1, the near-tie above.
- **Overhead is visible only on microsecond workloads.** The 1.55× worst case
  is V = 30 with one call: 26 µs vs 17 µs. The first planning call in a fresh
  process costs ~10 µs; it disappears by 100 calls.

Full table: `results/endtoend/report.md`.

### Measurement lessons

- The Numba version of the degree kernel was originally a list comprehension,
  which compiles poorly (3× slower than NumPy). A preallocated loop fixed it;
  kernel quality directly changes conclusions.
- A sweep run as a macOS background job measured large workloads up to 2.7×
  slower, and JIT more than NumPy. Those results were discarded; all numbers
  above come from foreground runs. (The end-to-end run was briefly moved to
  the background by a tool timeout; the affected workload was discarded and
  rerun in the foreground.)

## Next steps

1. **Calibration cost.** Measure how few calibration runs the model needs,
   and report that cost alongside the savings.
2. **Other graph shapes.** All graphs so far are uniform random. Test skewed
   (power-law) degree distributions, which change memory access patterns.
3. **Plots.** Total time vs. call count (the crossover) and a winner heatmap
   over V × E/V.
4. **Extensions if time allows.** Vector features (V×F, closer to GNNs),
   `parallel=True` in Numba, and online re-estimation of costs during a run.
5. **Write-up.** Literature survey (Numba, PyPy, CPython's JIT, tiered JVM/V8
   compilation, GNN scatter/gather kernels), report, and demo.
