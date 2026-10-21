#!/bin/bash
# 4-player ID tracker measurement on Antony's Mac: detect -> vision -> eval (one job, resumable per point).
# nice 20; paths contain "VamosFootage" so the yield watcher moves it to background QoS while Antony uses the Mac.
# Private outputs (crops, truth, models trained on this match) stay under $OUT and are never committed.
set -euo pipefail
OUT="${OUT:-$HOME/VamosFootage/pid/run1}"; PY="${PY:-$HOME/venvs/rfdetr/bin/python}"; CODE="${CODE:-$HOME/VamosFootage/pid/ocv}"
export PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 PYTHONPATH="$CODE:$CODE/tools/player_id"
mkdir -p "$OUT"
for step in ${STEPS:-detect vision eval}; do
  [ -f "$OUT/.$step.done" ] && { echo "skip $step"; continue; }
  echo "$(date '+%F %T') $step"; nice -n 20 "$PY" -W ignore "$CODE/tools/player_id/pid_run.py" "$step" --out "$OUT"; date '+%F %T' > "$OUT/.$step.done"
done
