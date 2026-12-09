#!/bin/bash
# Check the installation and reproduce the main results. Needs: pip install -e '.[dev]'
#   ./reproduce.sh          tests, demo, and one trial of the two main studies (about 5 min)
#   ./reproduce.sh full     the same with five trials, as reported (about 15 min)
#   ./reproduce.sh tables   only rebuild tables and figures from the measurements in data/
# New measurements go to results/, figures to results/figures. Rerunning resumes.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-quick}
case $mode in quick) trials=1 ;; full) trials=5 ;; tables) trials=0 ;;
  *) echo "usage: ./reproduce.sh [quick|full|tables]"; exit 1 ;; esac
PY=python; if [ -x .venv/bin/python ]; then PY=.venv/bin/python; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1
step() { printf '\n=== %s\n' "$*"; }
if [ $mode = tables ]; then
  export RESULTS=data
else
  step "Tests"; $PY -m pytest -q
  step "Demo: the runtime's choices"; $PY demo_learned.py --no-wait
  step "Measuring the GNN layer"; $PY -m benchmarks.timeline run --trials $trials
  step "Measuring compile costs and joint compilation"
  if [ ! -f results/graph_aware/compile_costs.json ]; then $PY -m benchmarks.graph_aware calibrate; fi
  $PY -m benchmarks.graph_aware run --suite joint --trials $trials
fi
step "GNN layer (reported worst cases: numpy 8.82x, jit 71.3x, counter-100 2.91x, learned 1.63x)"
$PY -m benchmarks.timeline plot --out-dir results/figures
step "Joint compilation (reported worst cases: alone 1.93x, marginal 1.80x, joint 1.55x)"
$PY -m benchmarks.graph_aware report
if [ $mode = tables ]; then step "Unknown and changing costs"; $PY -m benchmarks.learned report; fi
step "Animations"; $PY -m benchmarks.animations --out-dir results/figures
