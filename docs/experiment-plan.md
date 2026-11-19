# Experiment plan and status

Each item is the original plan, followed by what was done. Numbers come from
the README and the `results/` reports; all measurements were taken on one
Apple M5 machine, single-threaded, in foreground processes.

1. **Survey** Python interpreter overhead, vectorization, Numba specialization,
   profiling-guided execution, and adaptive runtime selection. Record sources
   and distinguish prior work from this project's contribution.
   *Status: open (report). Add ski rental / online algorithms and tiered JIT
   compilation (JVM, V8), which turned out to be the closest prior work.*

2. **Fix semantics**: directed CSR multigraphs, out-degree, scalar neighbor
   sums, float64 features, int64 indices, duplicate edges and self-loops kept.
   *Done. `graph.py`, `kernels.py`; agreement and hand-computed tests in
   `tests/`.*

3. **Sweep V, E/V, and expected calls**, multiple seeds, graph generation
   outside timing. Report E/V as average out-degree.
   *Done. V ∈ {10², …, 10⁶}, E/V ∈ {2, 10, 50}, 5 trials with distinct seeds,
   totals for N ∈ {1, 10, 100, 1000} from one cold call sequence per process
   (`benchmarks/sweep.py`).*

4. **Measure first JIT invocation in fresh processes**; first call minus warm
   latency is an estimate of compilation, not an isolated compiler measurement.
   Record versions, CPU, OS, thread settings, and memory use.
   *Done. `metadata.json` per sweep; peak memory via tracemalloc. Compile
   estimate ≈ 105 ms (degree) and 130 ms (aggregation). The first compilation in
   a process also pays Numba's one-time initialization, so compile cost is
   measured once per operation in its own process.*

5. **Fit per-operation latency estimates** from calibration workloads using V
   and E. Hold out sizes and seeds; never calibrate on test timings.
   *Done. `costmodel.py`: latency `a + b·V + c·E` (nonnegative,
   relative-error fit) plus a constant compile cost. Fitted on V ∈ {10², 10⁴,
   10⁶}, trials 0–2; tested on V ∈ {10³, 10⁵}, trials 3–4.*

6. **Connect predictions to the selector and dispatch**; include prediction
   and selection time and calibration cost; state whether calibration is
   offline or charged to the application.
   *Done. `AdaptiveRuntime` (told N) charges its ~1 µs planning time;
   `OnlineRuntime` (not told N) charges its per-call wrapper. Calibration is
   offline, once per machine: `python -m graph_runtime.calibrate` takes
   ~5.5 s (6 graphs × 5 calls per backend, plus 3 fresh-process compile
   measurements per operation), against ~10 min for the full sweep. Its model
   makes the same decisions on held-out data (48/48) as the sweep-fitted
   model. Not charged to the application.*

7. **Compare** always-Python, always-NumPy, always-JIT, selector, and a
   measured oracle; report cold totals, warm latency, break-even, regret, and
   uncertainty over trials.
   *Done. Held-out replay (`evaluate.py`), fresh-process end-to-end runs
   (`endtoend.py`), and online policies (`endtoend.py --suite online`).
   Always-Python is reported in the sweep but not as a selection target: it
   wins only single calls on 100-node degree counts. Uncertainty: trial spread
   ((max − min) / median) is reported per workload (`summarize.py`) and per
   strategy (end-to-end reports). Steady latency spread is 5% median, 30% worst.
   End-to-end totals ≥ 1 ms vary 2–5% (median) and at most 19%, except one
   cold-compile outlier (238 ms vs 124–137 ms).*

## Added during the project

8. **Online selection without knowing N.** Ski rental (switch at the cost
   model's break-even) vs fixed call-count thresholds. Ski rental's worst case
   is 1.74× measured and 2.03× replayed; fixed counters reach 50× and 990×.

9. **Background compilation.** A child process compiles into Numba's disk
   cache while NumPy serves calls; spawn and switch are each ski-rental
   decisions. Longest pause 133–138 ms → 52–59 ms; total time +5–11%
   (geo. mean 1.19× vs 1.10× for inline ski rental). The JIT arrives ~150 ms
   later because the child must start Python and import Numba.

## Notes

- Degree counting in CSR is a difference of row pointers, so NumPy stays best;
  this is reported as a negative result.
- NumPy aggregation allocates O(E) temporaries (808 MB at E = 5×10⁷) vs O(V)
  for JIT (8 MB).
- Background processes on macOS distorted timings by up to 2.7×; all reported
  numbers come from foreground runs.
