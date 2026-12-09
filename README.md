# When to Compile: cost-aware JIT decisions for Python graph kernels

## Demo

**Demo 1: the race.** Five policies compute 1,000 graph neural network layers. Replay of
measured runs, slowed 3×. "Hand-picked" was told the best backend for each kernel in advance.

![Demo 1: five policies race to compute 1,000 layers; our runtime takes 0.78 s, always NumPy 4.40 s](docs/slides/google_slides/race_loop.gif)

**Demo 2: the decision.** Our runtime starts on NumPy, then compiles only the edge messages
at around layer 36 and leaves the matrix multiplication on NumPy. Replay of measured runs.

![Demo 2: total time over 300 layers, with the moment our runtime compiles](docs/slides/google_slides/decision_loop.gif)

**Demo 3: splitting the compile cost.** Kernels that share compile work can pay for it together,
much earlier than alone. Illustration: compile costs are measured, equal time per kernel is assumed.

![Demo 3: five kernels deciding alone need about 200 ms each, together 81 ms each](docs/slides/google_slides/joint_loop.gif)

To run the real thing: `python demo_learned.py` (see [Build, deploy and reproduce](#build-deploy-and-reproduce)).

## Overview

CS 263 final project, Salaar Saraj. Numba makes graph kernels faster, but compiling costs
about 130 ms, and a program does not know how many calls are coming. This project measures
when compiling pays off and provides a runtime that decides while the program runs.

## Build, deploy and reproduce

### 1. Build

Needs Git and Python 3.10 or newer (on macOS: `brew install python@3.12`). No GPU or other
services. Developed on macOS (Apple M5); not tested on Linux or Windows.

```sh
git clone https://github.com/salaar-saraj/CS263_Project.git && cd CS263_Project
python3.12 -m venv .venv && source .venv/bin/activate   # or any Python 3.10+
python -m pip install -e '.[dev]'
python -m pytest            # expect: 85 passed
python demo_learned.py      # live demo; press Enter to start each of the three scenes
```

### 2. Deploy: use the runtime in another project

It is a Python library, so deploying it means installing it:

```sh
python -m pip install "git+https://github.com/salaar-saraj/CS263_Project.git"
```

```python
from graph_runtime.graph import random_graph
from graph_runtime.kernels import KERNELS
from graph_runtime.learned import LearnedRuntime
import numpy as np

graph, features = random_graph(10_000, 100_000), np.ones(10_000)
runtime = LearnedRuntime()
aggregate = runtime.wrap(KERNELS["aggregate"]["numpy"], KERNELS["aggregate"]["jit"],
                         size=lambda indptr, indices, x: indptr.size + indices.size)
out = aggregate(graph.indptr, graph.indices, features)  # picks a backend on every call
```

### 3. Reproduce the results

```sh
./reproduce.sh tables   # under 1 min: rebuild the main tables and GIFs from data/, no measuring
./reproduce.sh          # about 5 min: tests, demo, and one trial of the two main studies
./reproduce.sh full     # about 15 min: the same with five trials, as reported
```

Tables are printed next to the reported worst cases. Figures go to `results/figures/`.
To measure each main result separately:

| Result | Commands | Time | Reported |
|---|---|---|---|
| GNN layer (demos 1 and 2) | `python -m benchmarks.timeline run`<br>`python -m benchmarks.timeline plot --out-dir results/figures` | 5 min | worst case 1.63× (`learned`), 2.91× (`counter-100`) |
| Kernels deciding together (demo 3) | `python -m benchmarks.graph_aware calibrate`<br>`python -m benchmarks.graph_aware run --suite joint --trials 5`<br>`python -m benchmarks.graph_aware report` | 7 min | worst case 1.93× (`alone`), 1.55× (`joint`) |
| Unknown and changing costs | `python -m benchmarks.learned calibrate`<br>`python -m benchmarks.learned run`<br>`python -m benchmarks.learned report` | 1 h or more | worst case 1.7× steady, 1.8× changing, 2.8× busy CPU |
| Background compilation | `python -m graph_runtime.calibrate results/costmodel_quick.json`<br>`python -m benchmarks.pauses` | 1–2 min | longest pause about 130 ms (`ski`), 10–38 ms (`bgt-ski`) |

The earlier experiments are under [All experiments](#all-experiments).

**Getting comparable numbers.** Plug the machine in, close other programs and keep the lid open.
Absolute times depend on the machine, so compare the ordering and rough size of the ratios.
Single trials are noisy. Runs can be stopped and restarted: finished ones are kept. The reported
"unknown and changing costs" numbers were measured at commit `1729c2f`, before a later change to
how the runtime probes NumPy.

## What is new here

"Worst case" is time relative to the best fixed choice, over all tested settings.

| Contribution | Result | Code | Measured by |
|---|---|---|---|
| Learns costs while running, no calibration | worst case 1.7×, against 200× for "compile after 100 calls" (steady inputs) | `learned.py` | `benchmarks/learned.py` |
| Goes back to NumPy when Numba is slower | 7.4× → 1.8× | `learned.py` | `benchmarks/learned.py` |
| Kernels that share compile work decide together | 1.93× → 1.55× | `joint.py` | `benchmarks/graph_aware.py` |
| Compiles in a background thread despite the GIL | longest pause 130 ms → 10–38 ms | `background.py`, `runtime.py` | `benchmarks/pauses.py` |

[Contribution and related work](#contribution-and-related-work) says which parts are
established techniques. Slides and script for the talk are in `docs/slides/`.

## Findings

- JIT compilation costs a fixed ~130 ms; after that, JIT neighbor aggregation
  runs 2–10× faster than NumPy. Break-even ranges from **1 call to 70,000
  calls** depending on graph size, so neither backend is right everywhere.
- A cost model fitted on a few graph sizes picks the faster backend in 41/43
  end-to-end cases on unseen graphs, within 2% of hindsight on average.
- Without knowing the call count in advance, a **ski-rental** policy (run NumPy
  until the extra time spent equals one compilation, then switch) stayed within
  1.81× of the best fixed backend in every measured case. Its 2× bound assumes
  exact costs; with the model's estimates the replayed worst case is 2.03×.
  Fixed call-count thresholds, a simplified version of tiered JITs' invocation
  counters, reached 46× (measured) and 990× (replayed).
- **On changing graphs** (GNN-style mini-batch streams), counting per graph
  breaks: the count restarts with every graph, so it compiles too late or never
  (up to 4× slower). Accumulating predicted savings **across graphs**, since one
  compilation serves them all, keeps the worst case at 1.79×.
- **When the program supplies a call-count hint** (e.g. epochs × batches) that
  early stopping can make wrong, *learning-augmented* ski rental trades off
  both cases with one trust parameter. In a trace-driven replay, obeying the
  hint is 1.01× when it is right but 87× when it is wrong; trust 0.5 is 1.40×
  and 2.03×.
- **Compiling in a background thread works despite the GIL.** Numba spends most
  of its compile time in LLVM with the GIL released, so NumPy keeps running.
  This was the best policy measured: the longest pause dropped from ~130 ms to
  10–38 ms, and total time fell 2–20% on the workloads that switch to JIT
  (most near break-even). A child process instead cut pauses less (~55 ms)
  and cost 6–12% more time.
- **About 45–56 ms of each "compile" is Numba's one-time setup.** Compiling
  both kernels in one process costs 160 ms, not the 222 ms their separate
  compile costs add up to, so compile costs are shared, not additive.
- **Robustness:** a model of V and E alone predicts break-even on power-law
  graphs as well as on uniform ones (within ~4%). Measuring NumPy latency
  while it runs makes ski rental immune to NumPy-latency errors: 1.67× worst
  case with a model that is 4× wrong, against 3.27× when predicting it.
- **Scope:** for plain sum aggregation, SciPy's precompiled sparse product
  (`A @ X`) is as fast as the Numba kernel with nothing to compile, so JIT
  never pays against it. JIT's trade-off matters for kernels with no library
  equivalent: on an EdgeConv-style message, JIT is 2.4–23× faster than NumPy,
  with break-even between 1 and 950 calls.

- **When costs are unknown or change during the run,** a runtime that learns them
  (no calibration, only a guess of the compile cost) had a worst case of 1.7× on
  steady inputs, 1.8× on changing inputs and 2.8× on a loaded CPU. The calibrated
  policy had 2.4×, 1.8× and 4.8×. The weak point is the guess: 10× too low gave 12.9×.

See [Contribution and related work](#contribution-and-related-work) for which
parts are established techniques and which are this project's.

![Online policies vs best fixed backend](docs/figures/online.svg)

## All experiments

`reproduce.sh` covers the main studies. The commands below rerun the others. To measure
one workload: `python -m benchmarks.run --operation aggregate --nodes 1000 --edges 10000`.
It runs in one process (so JIT starts cold) and appends a row per backend to `--output`.
Totals for 1/10/100/1000 calls are prefix sums of a single cold call sequence, capped by
`--budget` seconds. `demo.py` shows the earlier, calibrated runtime.

Calibrate once before `pauses`, `structure`, `stream` and the online suite. `evaluate`,
`sensitivity` and `plots` need the full sweep: run it, or use the included measurements with
`cp -R data/. results/`.

```sh
python -m graph_runtime.calibrate results/costmodel_quick.json   # about 10 s
python -m benchmarks.sweep --grid quick      # ~30 s
python -m benchmarks.sweep --grid full       # V up to 1e6, E/V in {2,10,50}, 5 trials
python -m benchmarks.summarize results/sweep_full/results.csv
python -m benchmarks.evaluate                # fit cost model, test selector
python -m benchmarks.endtoend                # real AdaptiveRuntime runs (~20 min)
python -m benchmarks.endtoend --suite online # policies not told N (~7 min)
python -m benchmarks.pauses                  # pause lengths, inline vs background (~1 min)
python -m benchmarks.stream measure          # per-graph latencies for the stream replay
python -m benchmarks.stream run              # mini-batch streams, fresh processes (~2 min)
python -m benchmarks.stream report           # stream results + hinted replay
python -m benchmarks.anatomy                 # one-time setup vs per-kernel compile cost
python -m benchmarks.structure               # uniform vs power-law graphs (~1 min)
python -m benchmarks.features                # feature width; NumPy vs SciPy vs JIT
python -m benchmarks.sensitivity             # cost-model error vs worst case (replay)
python -m benchmarks.endtoend --suite sensitivity --model <model.json> --out-dir <dir>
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

- `src/graph_runtime/graph.py`: reproducible CSR graphs, uniform and power-law.
- `src/graph_runtime/kernels.py`: Python, NumPy, and Numba kernels: scalar
  degree and aggregation, vector-feature aggregation (plus SciPy), and an
  EdgeConv-style message.
- `src/graph_runtime/selector.py`: estimated-total-cost decision rule.
- `src/graph_runtime/costmodel.py`: latency/compile-cost model fitted from sweep rows.
- `src/graph_runtime/calibrate.py`: ~10 s on-machine calibration (no sweep needed).
- `src/graph_runtime/background.py`: compile in a background thread, or in a
  child process via Numba's disk cache.
- `src/graph_runtime/runtime.py`: `AdaptiveRuntime` (told N), `OnlineRuntime`
  (ski-rental or fixed-threshold switching, not told N), and `StreamRuntime`
  (changing graphs; savings accumulated across graphs; optional call-count hint).
- `src/graph_runtime/learned.py`: `LearnedRuntime` (no calibration; times calls,
  learns costs, and can return to NumPy after compiling).
- `benchmarks/learned.py`: unknown and changing costs, with the cost of measuring.
- `src/graph_runtime/joint.py`: `JointRuntime`, compiling groups of kernels that share cost.
- `src/graph_runtime/reorder.py`: experimental graph renumbering, with a check for when it helps.
- `benchmarks/timeline.py`: a GNN layer under five policies, traced as it runs.
- `benchmarks/graph_aware.py`: joint compilation, million-node graphs, renumbering.
- `benchmarks/animations.py`: the GIFs in the talk.
- `benchmarks/overnight.sh`: every `learned` and `graph_aware` measurement (macOS, about 3 h).
- `benchmarks/run.py`: correctness check and single-workload timing harness.
- `benchmarks/sweep.py`: fresh-process sweep over the workload grid.
- `benchmarks/summarize.py`: medians, break-even calls, and winners per workload.
- `benchmarks/evaluate.py`: held-out evaluation of the cost model and selector.
- `benchmarks/endtoend.py`: fresh-process runs of both runtimes on unseen workloads.
- `benchmarks/pauses.py`: longest single-call pause, inline vs background compilation.
- `benchmarks/stream.py`: mini-batch-like streams (real runs) and the hinted replay.
- `benchmarks/anatomy.py`: compile cost split into one-time setup and per-kernel work.
- `benchmarks/structure.py`: uniform vs power-law graphs at equal V and E.
- `benchmarks/features.py`: feature width, SciPy baseline, EdgeConv-style message.
- `benchmarks/sensitivity.py`: replay with injected cost-model errors.
- `benchmarks/plots.py`: figures for this README, plus the policy replay summary.
- `docs/figures/`: generated SVG figures (committed).
- `demo.py`: three scenarios showing when the runtime does and does not compile.
- `tests/`: backend agreement, edge cases, selector, runtimes, and calibration.
- `docs/experiment-plan.md`: the original plan, with how each item was handled.
- `demo_learned.py`: the learned runtime's choices, live, against both fixed backends.
- `reproduce.sh`: installation check and main results in one command.
- `data/`: the measurements behind the reported numbers. `data/learned` and
  `data/reorder_preliminary` were taken before the last change to probing in `learned.py`.
- `results/`: new measurements, ignored by Git.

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

`background="thread"` compiles in a background thread while the caller keeps
calling NumPy. The only cost to the caller is NumPy slowed by GIL contention
(calibrated: ~48 ms of lost NumPy time for aggregation). So the thread starts
once ski rental, with that cost as the buy price, says so, and the runtime
switches as soon as compilation finishes. `background="process"` compiles in a
child process (`background.py`) that writes Numba's on-disk cache; the main
process later loads the compiled code instead of compiling it. Two cost-aware
decisions replace one:

- **Spawn** the compiler once the predicted NumPy time spent so far exceeds the
  cost of spawning a process (~1.5 ms).
- **Switch** to JIT once ski rental says so, using the cost of loading from the
  cache (~52 ms) in place of the compile cost, and only after the child has
  finished.

`measure=True` times each NumPy call and counts the time actually lost
(measured NumPy time minus predicted JIT time) instead of a predicted loss, so
errors in the predicted NumPy latency no longer move the switch point.

`OnlineRuntime` decides per graph. When every call can bring a different graph,
as with GNN mini-batches, `StreamRuntime.run(op, graph, *args)` is used instead.
Numba compiles once per type signature, so one compilation serves every later
graph. Each NumPy call therefore adds its predicted saving for *that* graph
(NumPy latency − JIT latency) to a running total for the operation, and the
kernel is compiled once the total reaches a threshold. That is ski rental with
a rent that varies per call. The threshold is the compile cost unless the
program passes `hint_calls`, a predicted total call count, with a trust λ ∈
[0, 1] (learning-augmented ski rental, Purohit et al. 2018):

- if the hint predicts that compiling pays off, compile at λ × compile cost;
- otherwise compile at compile cost ÷ λ.

λ = 1 ignores the hint and λ = 0 obeys it outright.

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
| 4h | Changing graphs: cumulative ski rental on mini-batch streams | ✅ Done |
| 4i | Call-count hints that may be wrong: learning-augmented ski rental | ✅ Done |
| 4j | Background compilation in a thread; compile cost anatomy | ✅ Done |
| 4k | Graph structure (power law), feature vectors, SciPy baseline | ✅ Done |
| 4l | Cost-model error sensitivity; measured NumPy latency | ✅ Done |
| 4m | Unknown and changing costs, learned at run time; overhead of learning | ✅ Done |
| 4n | Joint compilation; GNN layer study; million-node graphs | ✅ Done |
| 5 | Related work (below) | ✅ Done |
| 6 | Final slides and script | ✅ Done |

## Results so far

Full sweep, Apple M5, Python 3.12.16, NumPy 2.5.4, Numba 0.68.1, single
thread, 5 trials each (median shown). Trial-to-trial spread, (max − min) /
median, is 5% for steady latency (worst 30%); end-to-end totals of 1 ms or
more vary 2–5% (worst 19%, apart from one cold-compile outlier). Spreads are
in the `summarize.py` output and the end-to-end reports.
Reproduce with the commands under [All experiments](#all-experiments).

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
25, V from 30 to 3×10⁵, N from 1 to 10⁴): 22 cases × 7 policies × 3 trials =
462 processes, using the quick-calibrated model:

| Policy | Worst case vs best fixed | Geo. mean |
|---|---|---|
| **Ski rental, background thread** (next section) | **1.76×** | **1.06×** |
| **Ski rental** | **1.81×** | **1.08×** |
| Ski rental, child process (next section) | 1.98× | 1.18× |
| Counter, 1,000 calls | 5.17× | 1.35× |
| Counter, 100 calls | 46.3× | 1.51× |
| Always NumPy | 5.17× | 1.34× |
| Always JIT | 8,333× | 14.15× |

What this shows (see the figure at the top):

- **Ski rental is the only policy without N whose worst case stays small.** It
  peaks just after the break-even point, as the theory predicts: it has paid
  for both NumPy calls and a compilation. Its 2× bound assumes exact costs; the
  replayed worst case of 2.03× is slightly over it because the cost model's
  estimates are not exact. The bound is a property of the policy under that
  assumption, not a guarantee for this implementation.
- **Any fixed counter is wrong in both directions.** These counters are a
  simplified baseline; production tiered JITs (e.g. HotSpot) also use
  profiling, compile queues and load. Counter-100 compiles too
  early on small work (30× on V = 10³, E = 10⁴; 990× on tiny degree counts
  where a call takes 1 µs). Counter-1000 compiles too late on large work (8× at
  V = 10⁵, E = 5×10⁶). Break-even ranges from 1 to 70,000 calls here, so no
  single threshold fits all workloads; the threshold has to depend on the
  workload's costs.
- **Not knowing N costs little on average.** Ski rental averages 1.07×
  (replay) and 1.08× (measured), against 1.00× for the selector that is told N.
- The measured 1.54× for ski rental on V = 30 with one call is overhead on a
  17 µs workload (the switching wrapper and first-call planning), not a wrong
  decision.

Full table: `results/online/report.md`.

### Background compilation: a thread beats a process

Production JIT runtimes compile in background threads. I first assumed
Python's GIL rules that out and used a child process; measuring showed the
assumption was wrong. Numba spends most of its compile time inside LLVM
(through llvmlite) with the GIL released, so a thread compiles while the main
thread keeps running NumPy. Calibrated costs, each in a fresh process:

| | Inline compile | Child process | **Background thread** |
|---|---|---|---|
| Main thread blocked / slowed by | ~136 ms (compile) | ~52 ms load + ~1.5 ms spawn | **~48 ms of NumPy slowed by contention** |
| JIT available after | ~136 ms | ~280 ms | **~185 ms** |
| First JIT call | compiles | loads from cache | **just runs** |

All three use ski rental to decide when to start, so only the mechanism
differs. Measured end to end (online suite above, same session, 3 trials):

| Policy | Worst case vs best fixed | Geo. mean |
|---|---|---|
| Ski rental, compile inline | 1.81× | 1.08× |
| Ski rental, child process | 1.98× | 1.18× |
| **Ski rental, background thread** | **1.76×** | **1.06×** |

![Inline vs background compilation: total time and longest pause](docs/figures/pauses.svg)

- **The thread wins on both total time and pauses.** On the workloads that
  switch to JIT, it is 2–20% faster than compiling inline, because
  compilation overlaps with NumPy on a second core. The gain is largest near
  break-even (12–20%), where the compile is a big share of the total, and
  small in long runs (2–6%). Its longest single call is
  10–38 ms, against 127–131 ms inline. In the largest case, 38 ms is just one
  ordinary NumPy call (36 ms), so the compile itself causes no pause.
- **The child process only trades throughput for pauses.** It is 6–12%
  slower in total, because JIT arrives ~150 ms later (the child must start
  Python and import Numba) and loading from the cache still costs ~52 ms.
  Its longest pause is 51–57 ms.
- **The thread's cost is GIL contention, and it depends on the caller.**
  Numba's Python-level type inference holds the GIL, so callers making many
  tiny calls wait to get it back. The NumPy time lost is ~48 ms for aggregation
  (4 ms calls) but ~73 ms for degree counting (11 µs calls).

Full table: `results/pauses/report.md`.

### Changing graphs: mini-batch streams

GNN training calls the same kernel on a different sampled subgraph each
iteration. Each stream here is 64 subgraphs with heavy-tailed sizes (Pareto
node counts, average degree 2–25), called in random order, N ∈ {10, …, 10⁴}
calls. There are three streams, tiny (V = 30–300), small (V = 10³–10⁴) and
mixed (V = 10³–10⁵); every run is a fresh process, 3 trials (median shown):

![Policies on mini-batch streams](docs/figures/stream.svg)

| Policy | Counts... | Worst case vs best fixed | Geo. mean |
|---|---|---|---|
| **Ski rental across graphs (`StreamRuntime`)** | **lost time, across graphs** | **1.79×** | **1.16×** |
| Ski rental per graph (`OnlineRuntime`) | lost time, per graph | 3.98× | 1.34× |
| Counter, 1,000 calls | calls, across graphs | 2.39× | 1.15× |
| Counter, 100 calls | calls, across graphs | 20.4× | 1.40× |
| Always NumPy | – | 4.22× | 1.31× |
| Always JIT | – | 1,361× | 11.9× |

- **Per-graph counting breaks on streams.** Each graph is seen only N/64
  times, so the per-graph count rarely reaches that graph's threshold. On the
  small stream it never compiles, even at 10⁴ calls (3.95×).
- **Counting across graphs fixes it,** and ski rental across graphs is the only
  policy that stays under 2× on all three streams.
- **Counters are only right by luck.** Counter-100 happens to suit the small
  and mixed streams (≤ 1.09×) but is 20× on tiny graphs, where compiling never
  pays. Counter-1000 also compiles needlessly on tiny graphs once the stream is
  long (2.4× at 10⁴ calls), and too late on the others (1.35–1.43×).
- On tiny graphs, the per-call decision itself is overhead (3 µs calls).
  Caching each shape's estimate brought it from 1.2× to 1.03–1.05× at 1,000
  calls or more.

### Call-count hints that may be wrong

A training loop often knows a planned call count (epochs × batches per
epoch), but early stopping, or extra epochs, makes it wrong. Obeying the hint
(`AdaptiveRuntime`'s approach) is best when the hint is right and unbounded
when it is not; ignoring it (ski rental) gives up the gain. `StreamRuntime`'s
trust parameter interpolates. This is evaluated by trace-driven replay over the
three streams: decisions use the cost model, and each call is charged its
graph's measured latency. Planned N ∈ {100, 1,000, 10,000} and actual calls
from 1/100 to 10× the plan. The replay matches the real stream runs within
6% median, 15% worst, for runs of 2 ms or more. (Shorter runs are dominated by
per-call Python overhead the replay does not model.)

![Trust in a call-count hint vs worst case](docs/figures/hints.svg)

| Trust λ | Worst, hint exact | Theory (exact costs) | Worst, any hint error | Theory | Geo. mean |
|---|---|---|---|---|---|
| 0 (obey the hint) | 1.01× | 1× | **87×** | unbounded | 1.36× |
| 0.25 | 1.20× | ≤ 1.25× | 3.48× | ≤ 5× | 1.12× |
| **0.5** | **1.40×** | ≤ 1.5× | **2.03×** | ≤ 3× | **1.08×** |
| 1 (ignore the hint) | 1.80× | ≤ 2× | 1.80× | ≤ 2× | 1.10× |

- **The trade-off follows the theory.** Every worst case is within its
  textbook bound (bar estimation error: obeying an exact hint gives 1.01×, not
  1×), even with estimated costs and per-call rents that vary.
- **λ = 0.5 is a good default here.** It cuts the exact-hint worst case from
  1.80× to 1.40× and has the best average (1.08×), while never exceeding about
  2× when the hint is off by up to 100× in either direction.
- **Obeying hints blindly is dangerous.** When training stops at 1% of the
  planned calls, the obey-the-hint policy has compiled for nothing (87×).

### Compile cost anatomy

Where does the ~130 ms go? Each condition is a fresh process, 5 trials
(`benchmarks/anatomy.py`):

| Order of first calls | 1st compile | 2nd compile | Total |
|---|---|---|---|
| aggregate alone | aggregate 124 ms | – | 124 ms |
| trivial function, then aggregate | trivial 56 ms | aggregate 80 ms | 136 ms |
| degree, then aggregate | degree 98 ms | aggregate 61 ms | 160 ms |
| aggregate, then degree | aggregate 124 ms | degree 35 ms | 160 ms |

- **~45–56 ms is one-time setup.** A trivial function compiles almost nothing
  yet costs 56 ms, and aggregate compiled after it drops from 124 to 80 ms.
- **Compile costs are shared, not additive.** Both kernels in one process
  cost 160 ms, against 222 ms for their separate costs added up. Whichever
  kernel compiles first pays the setup.
- This explains the ~52 ms that loading from Numba's cache costs (mostly the
  same setup), and it means a per-kernel compile cost overstates every
  compilation after the first. A runtime that manages several kernels should
  charge the setup once (`JointRuntime` does).

### Graph structure: V and E are enough

The cost model only sees V and E. On power-law graphs (`powerlaw_graph`,
Chung–Lu style; at tail exponent 2.1 the top 1% of nodes hold 49% of edges,
against 2% for uniform graphs), warm latencies at the same V and E barely
move (E/V = 10, 3 seeds, `benchmarks/structure.py`):

| V | NumPy, power law vs uniform | JIT, power law vs uniform | Break-even, uniform → power law 2.1 |
|---|---|---|---|
| 10⁴ | 0.96–0.98× | 0.86–0.91× | 352 → 365 calls |
| 10⁵ | 0.98–1.02× | 1.05–1.11× | 35 → 35 |
| 10⁶ | 0.97–1.00× | 1.02–1.15× | 3 → 4 |

Skew changes JIT latency by at most ~15% and break-even by at most ~4%, so the
V-and-E model carries over to skewed graphs. One weakness showed up: the
quick-calibrated model underestimates JIT latency at V ≥ 10⁵ by 29–43%. That
does not change decisions there, because NumPy is ~5× slower.

### Feature vectors and library kernels

GNN layers aggregate a vector of F features per node. Here the NumPy version
gathers rows and sums each node's segment (`np.add.reduceat`), and a SciPy
baseline does the same sum as a sparse-dense product `A @ X` in precompiled
C++, with nothing to compile (`benchmarks/features.py`, warm medians, E/V = 10):

![JIT speedup by feature width](docs/figures/features.svg)

| V | F | JIT vs NumPy | Break-even vs NumPy | JIT vs SciPy | Break-even vs SciPy |
|---|---|---|---|---|---|
| 10⁴ | 1 | 1.4× | 3,914 calls | 0.57× | never |
| 10⁴ | 16 | 8.1× | 80 | 0.99× | never |
| 10⁴ | 64 | 27.9× | 6 | 0.95× | never |
| 10⁵ | 16 | 22.2× | 2 | 0.95× | never |

The scalar kernel used everywhere above behaves the same way: the JIT kernel
is 0.86–1.10× as fast as SciPy's `A @ x` for V = 10⁴–10⁶.

- **Against NumPy, JIT's advantage grows with feature width,** up to ~28×,
  and break-even falls to a handful of calls. NumPy's gather-then-sum
  materializes an E × F temporary.
- **Against a precompiled library kernel, JIT never pays.** Sum aggregation
  is exactly a sparse-dense matrix product, and SciPy's is as fast as Numba's
  loop, with no compile cost. For this operation the right backend is the
  library kernel, which needs no selector.
- **JIT still matters for kernels without a library equivalent.** An
  EdgeConv-style message, Σ max(0, x_u − x_v), depends on both endpoints, so it
  is not a matrix product. There, JIT is 2.4–23× faster than NumPy, with
  break-even between 1 and 950 calls (compile 196 ms):

| V | F | NumPy | JIT | JIT speedup | Break-even |
|---|---|---|---|---|---|
| 10⁴ | 1 | 0.355 ms | 0.148 ms | 2.4× | 950 calls |
| 10⁴ | 16 | 3.91 ms | 0.383 ms | 10.2× | 56 |
| 10⁴ | 64 | 30.7 ms | 1.31 ms | 23.5× | 7 |
| 10⁵ | 1 | 4.02 ms | 1.57 ms | 2.6× | 81 |
| 10⁵ | 16 | 115 ms | 5.18 ms | 22.3× | 2 |

So the project's trade-off is real, but its scope is custom kernels that a
library does not already provide.

### Cost-model error: measure what you are already running

Ski rental's bound assumes exact costs. Injecting a multiplicative error c
into one predicted quantity (replay on the held-out workloads, N = 1–10⁵,
`benchmarks/sensitivity.py`):

![Worst case under cost-model error](docs/figures/sensitivity.svg)

| Error factor c | 1/10 | 1/4 | 1/2 | 1 | 2 | 4 | 10 |
|---|---|---|---|---|---|---|---|
| NumPy latency off by c, predicted | 8.58× | 5.51× | 3.03× | 2.03× | 3.10× | 5.46× | 12.6× |
| NumPy latency off by c, **measured** | 1.95× | 1.95× | 1.95× | 1.95× | 1.95× | 1.95× | 1.95× |
| Compile cost off by c | 10.2× | 4.64× | 2.81× | 2.03× | 2.75× | 3.93× | 5.90× |
| Theory: 1 + max(c, 1/c) | 11× | 5× | 3× | 2× | 3× | 5× | 11× |

- **Errors cost what the theory predicts.** A switch point off by a factor c
  gives a worst case close to 1 + max(c, 1/c).
- **Measuring removes the NumPy part entirely.** The runtime is calling NumPy
  anyway, so it can time those calls (`OnlineRuntime(measure=True)`). The
  worst case then stays at 1.95× for any error in the NumPy estimate.
- **Confirmed end to end** with deliberately miscalibrated models (NumPy
  coefficients ×0.25 and ×4; 3 workloads × N ∈ {10, 30, 100} × 3 trials each):

| Model | Ski rental, predicted (worst / mean) | Ski rental, measured (worst / mean) |
|---|---|---|
| Correct | 1.76× / 1.24× | 1.73× / 1.23× |
| NumPy 4× too low | 3.17× / 1.41× | **1.67× / 1.24×** |
| NumPy 4× too high | 3.27× / 1.41× | **1.67× / 1.22×** |

Compile-cost errors remain, which is why calibration measures the compile
cost in fresh processes (and why a cold-disk outlier, 238 ms vs ~130 ms,
matters).

### Unknown and changing costs: learning while running

The policies above need a model calibrated beforehand. `LearnedRuntime` does not:

- **Before compiling,** it times NumPy calls and compiles once the *total* NumPy
  time reaches the compile cost C. JIT speed cannot be observed before
  compiling, and this rule does not need it. With an exact C, it is still within 2×
  of the better fixed backend, apart from one call of overshoot and the cost of
  timing and probing (argument in `learned.py`, checked with a simulated clock
  in `tests/test_learned.py`).
- **After compiling,** it keeps latencies per input size and uses the faster
  backend for each size. It re-times the other backend only when that costs at most
  2% of the time spent since the last check.
- **Short calls are sampled,** so that timing costs about 2% of their latency.

Four kernels: aggregation, an EdgeConv-style message (width 16), degree, and the
dense update `X @ W`, where NumPy's BLAS is 12–16× *faster* than the compiled loop
on 3,000 nodes or more. 2,540 fresh-process runs, 5 trials each, medians:

![Unknown and changing costs](docs/figures/learned.svg)

| Worst case (geo. mean) vs best fixed backend | Compile after 100 calls | Calibrated | Learned |
|---|---|---|---|
| Steady: 4 kernels × 3 sizes × up to 10⁴ calls | 200× (3.24×) | 2.4× (1.28×) | **1.7× (1.15×)** |
| Dynamic: graphs grow or shrink; faster backend flips | 9.1× (2.40×) | 1.8× (1.53×) | **1.8× (1.39×)** |
| Busy: a memory-copying process per core | 13× (3.20×) | 4.8× (1.88×) | **2.8× (1.24×)** |
| Program: four kernels in sequence | 2.1× (1.61×) | 1.9× (1.37×) | **1.7× (1.32×)** |

For `program`, the reference is the best backend for each kernel.

- **Calibration can be wrong where it matters.** On the large message kernel
  (50,000 nodes, 500,000 edges), NumPy took 52 ms per call, but the linear model
  predicted 17.5 ms. The calibrated policy expected break-even at 12 calls, and it
  was at about 4. Measuring the calls avoids this.
- **Returning to NumPy matters.** When the dense kernel moved from tiny to large
  inputs after compiling, staying on JIT cost 7.4×, and being able to return 1.8×.
- **A busy machine changes the trade-off, not just the speed.** Compiling
  aggregation slowed about 3.5× (0.18 → 0.6 s) and its calls only about 2×. A compile
  cost assumed from a quiet machine is then too low, and the runtime compiles too
  early. This is the learned policy's worst case (2.8×).
- **Measuring is cheap only if sampled.** Timing a call adds 0.26 µs before
  compiling and 0.65 µs after; an untimed call adds 0.09 µs. Timing every call of a
  0.7 µs kernel made 10,000 calls 1.45× slower, and sampling 1.15×. Offline
  calibration of the four kernels took 5.7 s, which is not charged to the calibrated
  policy above and is longer than most of these runs.

Limits of this result:

- **The compile-cost guess still matters.** The default (0.15 s) is close to the true
  0.14–0.20 s on this machine. A guess 10× too low had a worst case of 12.9×, and
  one 10× too high 4.5×, in line with the 1 + max(c, 1/c) bound.
- **Learning the compile cost from earlier kernels showed no benefit** in the
  four-kernel program with a guess 10× too high (3.54× with or without sharing). The
  first kernel never reached the inflated threshold, so there was nothing to share.
- **Busy-machine runs are noisy** (median trial spread 23%, against 6% for steady),
  so small differences there mean little.

### Calibration cost

The cost model needs only a handful of measurements. `calibrate.py` times 5
warm calls per backend on 6 graphs, and measures each compile cost as the
median of 3 fresh processes. That takes **~5.5 s** (~10 s including the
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

## A GNN layer, and kernels that share compile work

`benchmarks/timeline.py` runs a GNN layer (a custom message per edge, then a matrix
multiplication) at two graph sizes and six lengths, 5 trials each. `LearnedRuntime`
compiled only the messages in every run where it compiled. Worst case against the best
fixed choice, which includes picking each kernel's backend by hand:

| Our runtime | Compile after 100 calls | Always NumPy | Always Numba |
|---|---|---|---|
| **1.63×** | 2.91× | 8.82× | 71.3× |

These 12 settings miss one bad case: a program that ends just after the runtime compiles.
In a single run on battery, 30 layers at 10,000 nodes crossed the threshold near the end and
took 3.0× the best choice, because the real compile cost (about 0.21 s) is above the 0.15 s guess.

Kernels also share compile work: compiling seven in one process takes 0.48 s, against
about 1.34 s (fitted) in separate ones. `JointRuntime` (`joint.py`) compiles a group once its
total NumPy time covers the group's shared cost. Worst case over two programs and six lengths,
5 trials: 1.93× deciding alone, 1.80× alone but aware of shared costs, **1.55× together**.
It is not always better (at 1,000 rounds it compiled too early: 1.55× against 1.13×), and
it needs compile costs measured in advance. The argument for its 2× bound is in `joint.py`.

On million-node graphs one NumPy call can cost more than compiling. For vector messages
on six graph types, the worst case against always Numba was 5.5× (one trial, on battery).
After a change that skips a second slow call it is 3.4× (median of 3 trials; one read 4.95×),
and at most 1.75× on the other five types. Graph renumbering (`reorder.py`) is
experimental, with one trial so far.

## Contribution and related work

**The decision rule is not new.** Two lines of work reach the same threshold.

- *Adaptive optimization in virtual machines.* SELF-93 (Hölzle and Ungar, 1996)
  started with a fast compiler and recompiled frequently called methods. Jalapeño,
  later Jikes RVM (Arnold et al., 2000), replaced counters with sampling and a
  cost–benefit model. As described by Tian et al. (2011), it assumes a method will run
  for as long as it has already run, and weighs `T_past × (1 − 1/speedup)` against the
  compile cost. With one optimization level, that quantity is the time lost by
  not having compiled, so the condition is the same as our break-even rule.
- *Online algorithms.* Ski rental (Karlin et al., 1988) gives that rule its 2×
  guarantee. Hong (2006) models dynamic compilation as a generalization of ski
  rental, with the same two-method threshold, c₂ / (p₁ − p₂) calls. That analysis
  assumes set-up and processing costs are known in advance. Purohit et al. (2018) add
  predictions that may be wrong, which we use for call-count hints.

How this project differs from these systems:

| | Cost of compiling | Speed after compiling | If compiling was a mistake |
|---|---|---|---|
| HotSpot tiered compilation | implicit in call and loop thresholds | not estimated | not decided by measured speed |
| Jikes RVM | model: compile rate × method size | constant speedup per level | not part of this model |
| Hong (2006) | known | known | cannot happen |
| `OnlineRuntime`, `StreamRuntime` | calibrated | calibrated, by graph size | stays on JIT |
| `LearnedRuntime` | guessed, then observed | not needed to decide; measured after | returns to NumPy |

Input size matters more here than in a VM's setting: one array kernel's cost per call
varies by orders of magnitude with the graph, so a call count says little about time.
Our `counter-100` baseline is a simple fixed counter, not a model of HotSpot, which
combines invocation and loop counts, several tiers and compile-queue length.

On background compilation, Kulkarni (2011) found that more aggressive policies help on
multi-core machines but not on single-core ones. Our thread result is consistent with
that: compiling overlaps with NumPy on a second core.

References:

- M. Arnold, S. Fink, D. Grove, M. Hind, P. F. Sweeney. Adaptive optimization in the
  Jalapeño JVM. OOPSLA 2000. [doi](https://doi.org/10.1145/353171.353175)
- U. Hölzle, D. Ungar. Reconciling responsiveness with performance in pure
  object-oriented languages. ACM TOPLAS 18(4), 355–400, 1996.
- E. S. Hong. The online specialization problem. DMTCS 8, 97–120, 2006.
  [pdf](https://dmtcs.episciences.org/359/pdf)
- A. R. Karlin, M. S. Manasse, L. Rudolph, D. D. Sleator. Competitive snoopy caching.
  Algorithmica 3, 77–119, 1988.
- P. A. Kulkarni. JIT compilation policy for modern machines. OOPSLA 2011, 773–788.
  [doi](https://doi.org/10.1145/2048066.2048126)
- M. Purohit, Z. Svitkina, R. Kumar. Improving online algorithms via ML predictions.
  NeurIPS 2018. [page](https://proceedings.neurips.cc/paper/2018/hash/73a427badebe0e32caa2e1fc7530b7f3-Abstract.html)
- K. Tian, E. Z. Zhang, X. Shen. A step towards transparent integration of
  input-consciousness into dynamic program optimizations. OOPSLA 2011.
  [pdf](https://people.cs.rutgers.edu/zz124/assets/pdf/oopsla11.pdf)

What this project contributes:

1. **A measured characterization** of NumPy vs Numba for graph kernels. It
   covers compile cost (and its anatomy: ~45–56 ms of one-time setup, shared
   across kernels), break-even across four orders of magnitude, robustness to
   skewed graph structure, the effect of feature width, and two negative
   results: degree counting, and sum aggregation against a library kernel.
2. **Cost-aware switching for Python graph kernels,** with a cheap calibrated
   model (~10 s per machine), evaluated in fresh processes on unseen graphs.
   The model can measure NumPy latency while running, which makes it immune
   to NumPy-latency errors (1.67× worst case with a 4× wrong model, against
   3.27× when predicting).
3. **Evidence that the natural per-graph policy breaks on changing graphs.**
   Because Numba compiles per type signature, savings must be pooled across
   graphs. Pooling keeps the worst case under 2× where per-graph counting
   reaches ~4×.
4. **Learning-augmented ski rental applied to compilation decisions,** with
   call-count hints whose errors come from early stopping. Consistency and
   robustness in the trace-driven replay (validated against real runs) match
   the theoretical bounds.
5. **Background compilation for Numba in a thread.** Contrary to the usual
   GIL assumption, a thread overlaps most of compilation with NumPy. It cut
   the longest pause from ~130 ms to 10–38 ms and was also the fastest policy
   in total time. A child process was measured as an alternative.

6. **Compilation decisions without calibrated costs,** including a rule that does not
   need JIT speed, returning to NumPy when JIT is slower, and the measured cost of
   learning. The main finding is which unknown matters: NumPy speed can be measured
   cheaply and JIT speed is not needed for the bound, but the compile cost cannot be
   observed in advance and shifts under load.

Expected from the model, against found by measuring:

| Expected before running anything | Found by experiment |
|---|---|
| Larger graphs break even sooner | SciPy matches JIT for plain sums, so compiling never pays there |
| Ski rental stays near 2× | Compiling in a Python thread works despite the GIL |
| A fixed counter fails on some inputs | CPU load slows compiling more than running (3.5× vs about 2×, aggregation) |
| Wrong cost estimates hurt | The learned policy did as well as or better than the calibrated one in worst case |
| | Hub-heavy graphs move break-even by only about 4% |
| | Compile costs are shared: two kernels take 160 ms, not 222 ms |

Limitations: one machine (Apple M5), single-threaded kernels; synthetic graphs
(uniform and Chung–Lu power law); a few kernels (sum aggregation, scalar and
vector, an EdgeConv-style message, degree); simplified counters as the
tiered-JIT baseline; theoretical bounds assume exact costs. For sum
aggregation a precompiled library kernel (SciPy) is as fast as JIT, so the
trade-off studied here applies to kernels with no library equivalent. The
references above were checked for existence and for the claims cited, but Arnold,
Hölzle, Karlin and Kulkarni only through abstracts or later papers.

## Next steps

Research directions these results open up (not planned for this project):

1. **Contention-aware background compilation.** A compiling thread's cost to
   the caller depends on how often the caller needs the GIL (48 ms lost for
   4 ms calls, 73 ms for 11 µs calls). A runtime could choose when to compile,
   or tune the interpreter's GIL switch interval, to bound pauses under a
   latency target.
2. **When is compilation needed at all?** For operations that match a library
   kernel (sum aggregation is `A @ X`), the best backend needs no compiler.
   Recognizing such kernels automatically, and keeping JIT for the rest
   (custom messages), would combine library dispatch with cost-aware
   compilation.
3. **Learned hints.** Predict training length (for example, from
   early-stopping behavior across runs) and feed the prediction, with a
   calibrated trust, to the learning-augmented policy.
4. **Other extensions.** Estimating the compile cost under load (for example from how
   much NumPy calls have slowed) or saving it between runs, learning together with
   background compilation, multi-threaded kernels (`parallel=True`), more machines, and
   real graph datasets.
