# Experiment plan

1. Survey Python interpreter overhead, vectorization, Numba specialization,
   profiling-guided execution, and adaptive runtime selection. Record sources
   and distinguish prior work from this project's contribution.
2. Fix semantics: directed CSR multigraphs, out-degree, scalar neighbor sums,
   float64 features, int64 indices, duplicate edges and self-loops retained.
3. Sweep V, E/V, and expected calls (e.g. 1, 10, 100, 1000). Use multiple seeds.
   Report E/V as average out-degree; E/V² is edge intensity for these multigraphs,
   not simple-graph density. Keep graph generation outside timing.
4. Measure first JIT invocation in fresh processes. First-call time includes
   compilation, dispatch, and execution; first-call minus warm latency is an
   estimate, not an isolated compiler measurement. Record Python/NumPy/Numba
   versions, CPU, OS, thread settings, and memory use.
5. Fit per-operation latency estimates from calibration workloads using V and E.
   Hold out workload sizes/seeds for evaluation. Never calibrate on test timings.
6. Connect predictions to choose_backend and dispatch to the selected kernel.
   Include prediction/selection time and calibration cost in reported totals;
   state whether calibration is offline or charged to the application.
7. Compare always-Python, always-NumPy, always-JIT, selector, and a measured
   oracle. Report cold total, warm latency, break-even calls, and selector regret
   against the best fixed backend per workload. Include uncertainty over trials.

Degree counting in CSR is already a difference of row pointers, so NumPy may
remain best. This is a useful negative result. Aggregation's NumPy implementation
allocates O(E) temporary storage; measure memory as well as latency.
