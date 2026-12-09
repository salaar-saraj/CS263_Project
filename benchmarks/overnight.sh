#!/bin/bash
# All benchmarks.learned and benchmarks.graph_aware measurements, about 3 hours. Run in a
# Terminal window with the lid open, the charger plugged in and other apps closed. Safe to
# stop (Ctrl-C) and start again: finished runs are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
if ! pmset -g batt | grep -q "AC Power"; then echo "Plug in the charger first."; exit 1; fi
if ioreg -r -k AppleClamshellState | grep -q '"AppleClamshellState" = Yes'; then
  echo "Open the lid first."; exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1
bench() { echo "== $* (started $(date +%H:%M))"; caffeinate -dis .venv/bin/python -m "$@"; }
if [ ! -f results/learned/runs.jsonl ]; then
  bench benchmarks.learned calibrate
  bench benchmarks.learned overhead
fi
if [ ! -f results/graph_aware/runs.jsonl ]; then bench benchmarks.graph_aware calibrate; fi
bench benchmarks.graph_aware run --suite joint --trials 5
for suite in steady dynamic program; do bench benchmarks.learned run --suite $suite --trials 5; done
for suite in adopt reorder; do bench benchmarks.graph_aware run --suite $suite --trials 3; done
bench benchmarks.learned run --suite busy --trials 5  # last: it heats the machine
bench benchmarks.learned report > /dev/null
bench benchmarks.graph_aware report > /dev/null
echo "ALL DONE $(date +%H:%M)"
