#!/bin/bash
# All benchmarks.learned measurements, about 1.5-2 hours. Run in a Terminal window with
# the lid open and the charger plugged in. Safe to stop (Ctrl-C) and start again.
set -euo pipefail
cd "$(dirname "$0")/.."
if ! pmset -g batt | grep -q "AC Power"; then echo "Plug in the charger first."; exit 1; fi
if ioreg -r -k AppleClamshellState | grep -q '"AppleClamshellState" = Yes'; then
  echo "Open the lid first."; exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1
bench() { caffeinate -dis .venv/bin/python -m benchmarks.learned "$@"; }
if [ ! -f results/learned/runs.jsonl ]; then bench calibrate; bench overhead; fi
for suite in steady dynamic program busy; do  # busy last: it heats the machine
  echo "== $suite (started $(date +%H:%M))"
  bench run --suite "$suite" --trials "${TRIALS:-10}"
done
bench report
