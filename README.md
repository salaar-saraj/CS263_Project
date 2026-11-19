# Cost-aware graph runtime

Class project investigating when Numba's execution speed repays compilation
cost. Python is the correctness baseline; NumPy and Numba are selection targets.

**Findings so far**

- JIT compilation costs a fixed ~130 ms; after that, JIT neighbor aggregation
  runs 2–10× faster than NumPy. Break-even ranges from **1 call to 70,000
  calls** depending on graph size, so neither backend is right everywhere.
- A cost model fitted on a few graph sizes picks the faster backend in 41/43
  end-to-end cases on unseen graphs, within 2% of hindsight on average.
- Without knowing the call count in advance, a **ski-rental** policy (run NumPy
  until the extra time spent equals one compilation, then switch) stays within
  its 2× guarantee (worst 1.74× measured), while fixed call-count thresholds
  like tiered JITs use reach 50× (measured) to 990× (replayed).
- **Compiling in a background process** cuts the longest pause from ~135 ms
  to ~55 ms (2.4× shorter), at the price of 5–11% more total time:
  responsiveness, not throughput, is what background compilation buys here.

![Online policies vs best fixed backend](docs/figures/online.svg)

## Setup

Requires Python 3.10+ (Numba does not support the macOS system Python 3.9;
`brew install python@3.12` works).

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,plots]'
python -m pytest
python demo.py      # watch the runtime switch backends (calibrates on first run)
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
python -m benchmarks.endtoend --suite online # policies not told N (~7 min)
python -m benchmarks.pauses                  # pause lengths, inline vs background (~1 min)
python -m benchmarks.plots                   # README figures -> docs/figures/
```

Long runs accept `--max-seconds` to stop cleanly; rerunning resumes.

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
- `src/graph_runtime/calibrate.py`: ~8 s on-machine calibration (no sweep needed).
- `src/graph_runtime/background.py`: compile in a child process via Numba's disk cache.
- `src/graph_runtime/runtime.py`: `AdaptiveRuntime` (told N) and `OnlineRuntime`
  (ski-rental or fixed-threshold switching, not told N).
- `benchmarks/run.py`: correctness check and single-workload timing harness.
- `benchmarks/sweep.py`: fresh-process sweep over the workload grid.
- `benchmarks/summarize.py`: medians, break-even calls, and winners per workload.
- `benchmarks/evaluate.py`: held-out evaluation of the cost model and selector.
- `benchmarks/endtoend.py`: fresh-process runs of both runtimes on unseen workloads.
- `benchmarks/pauses.py`: longest single-call pause, inline vs background compilation.
- `benchmarks/plots.py`: figures for this README, plus the policy replay summary.
- `docs/figures/`: generated SVG figures (committed).
- `demo.py`: three scenarios showing when the runtime does and does not compile.
- `tests/`: backend agreement, edge cases, selector, runtimes, and calibration.
- `docs/experiment-plan.md`: the original plan, with how each item was handled.
- `results/`: generated measurements, ignored by Git.

## Runtime decision

For N expected calls, choose JIT when:

`compile_cost + N * jit_latency < N * numpy_latency`

Set compilation cost to zero when the required signature is already compiled.
`costmodel.py` learns the costs from sweep measurements: steady latency as
`a + b·V + c·E` per backend (nonnegative, fitted for relative error) and
compile cost as a per-operation constant. Calibration is offline and once per
machine: either fit to a sweep, or run `python -m graph_runtime.calibrate
<model.json>` (~5.5 s; see [Calibration cost](#calibration-cost)).
`AdaptiveRuntime.plan` checks
whether Numba has already compiled the kernel, applies the rule once per
workload, and returns the kernel to call. Deciding once rather than per call
matters: planning costs ~1 µs, more than a small degree-count call.

A real program rarely knows N in advance. `OnlineRuntime` handles that case: it
starts on NumPy and switches to JIT after a fixed number of calls, set by
either:

- **ski rental** (default): `ceil(compile_cost / (numpy_latency − jit_latency))`
  calls, the point where the extra time spent on NumPy equals one compilation.
  With accurate costs, this is guaranteed to finish within 2× of the best
  choice made with hindsight, whatever N turns out to be.
- **a fixed counter** (`fixed_threshold`): the same number of calls for every
  workload, like the invocation counters in tiered JIT compilers.

With `background=True`, compilation runs in a child process (`background.py`)
that writes Numba's on-disk cache; the main process keeps calling NumPy and
later loads the compiled code instead of compiling it. Two cost-aware decisions
replace one:

- **Spawn** the compiler once the predicted NumPy time spent so far exceeds the
  cost of spawning a process (~1.5 ms).
- **Switch** to JIT once ski rental says so, using the cost of loading from the
  cache (~52 ms) in place of the compile cost, and only after the child has
  finished.

## Progress

| | Milestone | Status |
|---|---|---|
| 1 | Environment, kernels (Python / NumPy / Numba), correctness tests | ✅ Done |
| 2 | Cold-start benchmark harness, fresh-process sweep, summary script | ✅ Done |
| 2b | Full sweep: 2 ops × 5 sizes × 3 densities × 5 trials (150 runs) | ✅ Done |
| 3 | Calibrated cost model + automatic dispatch | ✅ Done |
| 4a | Held-out selector evaluation vs fixed strategies and oracle | ✅ Done |
| 4b | End-to-end selector runs on unseen sizes, densities, near break-even | ✅ Done |
| 4c | Online selection when N is unknown: ski rental vs fixed counters | ✅ Done |
| 4d | README figures | ✅ Done |
| 4e | Calibration cost, trial uncertainty, updated experiment plan | ✅ Done |
| 4f | Demo script | ✅ Done |
| 4g | Background compilation: total time and pause lengths | ✅ Done |
| 5 | Literature survey, report, demo | 🔲 |

## Results so far

Full sweep, Apple M5, Python 3.12.16, NumPy 2.5.4, Numba 0.68.1, single
thread, 5 trials each (median shown). Trial-to-trial spread, (max − min) /
median, is 5% for steady latency (worst 30%); end-to-end totals of 1 ms or
more vary 2–5% (worst 19%, apart from one cold-compile outlier). Spreads are
in the `summarize.py` output and the end-to-end reports.
Reproduce with the commands under [Sweeps](#sweeps).

### Neighbor aggregation: JIT wins, but only once its compile cost is repaid

Compiling the JIT kernel costs a roughly fixed **~130 ms**. After that it runs
**2–10× faster** than NumPy per call. The two curves below cross where JIT's
savings have repaid its compile cost, much later for a small graph than for a
large one:

![Cold total time vs calls, NumPy vs JIT](docs/figures/crossover.svg)

| JIT speedup per call | E/V = 2 | E/V = 10 | E/V = 50 |
|---|---|---|---|
| V = 100 | 5.0× | 7.7× | 9.2× |
| V = 1,000 | 4.7× | 10.0× | 9.0× |
| V = 10,000 | 3.7× | 7.1× | 9.0× |
| V = 100,000 | 2.0× | 5.3× | 8.6× |
| V = 1,000,000 | 1.8× | 5.2× | 6.5× |

Whether that pays off depends on how many calls share the compile cost.
**Break-even** is the number of calls after which cold JIT's total time beats
NumPy's. It spans more than four orders of magnitude across the sweep:

<img src="docs/figures/breakeven.svg" alt="Break-even calls by graph size and density" width="520">

<details><summary>Break-even table</summary>

| Break-even calls | E/V = 2 | E/V = 10 | E/V = 50 |
|---|---|---|---|
| V = 100 | 70,010 | 25,700 | 6,009 |
| V = 1,000 | 20,639 | 3,307 | 686 |
| V = 10,000 | 3,006 | 361 | 68 |
| V = 100,000 | 310 | 36 | 7 |
| V = 1,000,000 | 31 | 4 | **1** |

</details>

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

### Online selection: when the call count is unknown

Every result above told the selector N. Here, the policies only see calls as
they happen:

- **Ski rental:** uses the cost model to set a per-workload switch point.
- **counter-100 and counter-1000:** switch after a fixed number of calls,
  regardless of workload.

**Replayed** over 400 call counts from 1 to 10⁵ on the 12 held-out sweep
workloads, using measured first-call and steady latencies:

| Policy | Knows N? | Worst case vs best fixed | Geo. mean |
|---|---|---|---|
| Told N in advance (`AdaptiveRuntime`) | yes | 1.25× | 1.00× |
| **Ski rental (`OnlineRuntime`)** | **no** | **2.03×** | **1.07×** |
| Counter, 1,000 calls | no | 116× | 1.95× |
| Counter, 100 calls | no | 990× | 3.72× |
| Always NumPy | no | 8.58× | 1.50× |
| Always JIT | no | 5,749× | 9.81× |

**Measured** end to end in fresh processes on unseen workloads (E/V = 5 and
25, V from 30 to 3×10⁵, N from 1 to 10⁴): 22 cases × 6 policies × 3 trials =
396 processes, using the quick-calibrated model:

| Policy | Worst case vs best fixed | Geo. mean |
|---|---|---|
| **Ski rental** | **1.74×** | **1.10×** |
| Ski rental, background compile (next section) | 2.04× | 1.19× |
| Counter, 1,000 calls | 5.31× | 1.40× |
| Counter, 100 calls | 50.2× | 1.56× |
| Always NumPy | 5.25× | 1.34× |
| Always JIT | 8,997× | 14.36× |

What this shows (see the figure at the top):

- **Ski rental is the only policy without N whose worst case is bounded.** It
  peaks just after the break-even point, as the theory predicts: it has paid
  for both NumPy calls and a compilation. The replayed worst case of 2.03× is
  slightly over the 2× bound because the cost model's estimates are not exact.
- **Any fixed counter is wrong in both directions.** Counter-100 compiles too
  early on small work (30× on V = 10³, E = 10⁴; 990× on tiny degree counts
  where a call takes 1 µs). Counter-1000 compiles too late on large work (8× at
  V = 10⁵, E = 5×10⁶). Break-even ranges from 1 to 70,000 calls here, so no
  single threshold fits all workloads; the threshold has to depend on the
  workload's costs.
- **Not knowing N costs little on average.** Ski rental averages 1.07×
  (replay) and 1.10× (measured), against 1.00× for the selector that is told N.
- The measured 1.65× for ski rental on V = 30 with one call is overhead on a
  17 µs workload (the switching wrapper and first-call planning), not a wrong
  decision.

Full table: `results/online/report.md`.

### Background compilation: shorter pauses, not less total time

Production JIT runtimes compile in background threads. Python's GIL rules out
a thread doing real work in parallel here, so `OnlineRuntime(background=True)`
uses a child process instead. The child compiles into Numba's on-disk cache;
the main process keeps running NumPy, then loads the cached code. Calibration
measures the costs involved (each in a fresh process with an empty cache):

| Cost | Inline compile | Background compile |
|---|---|---|
| Main thread blocked for | ~136 ms (compile) | ~52 ms (load from cache) + ~1.5 ms (spawn) |
| JIT available after | ~136 ms | ~280 ms (child must start Python and import Numba) |

Measured end to end (online suite above, same session, 3 trials):

| Policy | Worst case vs best fixed | Geo. mean |
|---|---|---|
| Ski rental, inline compile | 1.74× | 1.10× |
| Ski rental, background compile | 2.04× | 1.19× |

![Inline vs background compilation: total time and longest pause](docs/figures/pauses.svg)

- **Total time gets slightly worse.** JIT becomes available ~150 ms later, and
  those extra NumPy calls cost more than the ~80 ms of blocking saved. Spawning
  a compiler that ends up unused also costs 1–3 ms, which shows on small runs
  (2.04× worst case: V = 30, 1,000 calls, 5.8 ms vs 2.9 ms).
- **The longest pause gets much shorter.** In every workload the longest single
  call drops from 133–138 ms to 52–59 ms (`benchmarks/pauses.py`), because the
  program never waits for compilation, only for loading the result. For a
  latency-sensitive program, such as one serving requests, that matters more
  than total time; it is the same trade production runtimes make.
- **What limits it:** the remaining ~52 ms is the same for both operations,
  so it is mostly Numba's one-time setup in the main process, not the kernel.
  The ~280 ms delay is mostly the child starting Python and importing Numba.
  A long-lived compile server, or warming Numba up at program start, would
  attack both; that is left as future work.

Full table: `results/pauses/report.md`.

### Calibration cost

The cost model needs only a handful of measurements. `calibrate.py` times 5
warm calls per backend on 6 graphs, and measures each compile cost as the
median of 3 fresh processes. That takes **~5.5 s** (~8 s including the
background-compilation costs), against ~10 minutes for the full sweep, and its
model performs the same on held-out workloads:

| Model source | Time | Held-out picks | Ski-rental worst / mean (replay) |
|---|---|---|---|
| Full sweep, training split | ~10 min | 48/48 | 2.03× / 1.07× |
| Quick calibration | ~5.5 s | 48/48 | 2.03× / 1.08× |

The compile cost has to be measured in a fresh process per operation: the
first compilation in any process also pays Numba's one-time initialization,
so timing two operations in one process overstated the first one (230 ms vs
~105 ms).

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

1. **Write-up.** Literature survey (Numba, PyPy, CPython's JIT, tiered JVM/V8
   compilation and background compilation, ski rental and online algorithms,
   GNN scatter/gather kernels), report, and demo.

Future work, not planned for this project:

2. **A long-lived compile server** (or warming up Numba at program start) to
   remove most of background compilation's ~280 ms delay and ~52 ms load.
3. **Other graph shapes.** All graphs so far are uniform random. Test skewed
   (power-law) degree distributions, which change memory access patterns.
4. **Other extensions.** Vector features (V×F, closer to GNNs),
   `parallel=True` in Numba, and online re-estimation of costs during a run.
