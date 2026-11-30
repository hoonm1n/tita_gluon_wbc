#!/usr/bin/env bash
# TRAINING_SIM. Open the matched scratch pair only after the four ST2 arms finish and fail.
set -euo pipefail
base=$(realpath "$1")
training="$HOME/venvs/tita_mjlab/bin/python"
while :; do
    count=0
    if [[ -f "$base/analysis/st2_summary.csv" ]]; then
        count=$(awk -F, '$1 ~ /^(legacy|observation|reward|both)_s42$/ {n++} END {print n+0}' "$base/analysis/st2_summary.csv")
    fi
    if [[ "$count" = 12 ]]; then
        break
    fi
    sleep 15
done
if "$training" - "$base" <<'PY'
import csv,sys
from pathlib import Path
with (Path(sys.argv[1])/'analysis/st2_summary.csv').open() as stream:
    rows=list(csv.DictReader(stream))
arms={r['policy'] for r in rows}
sys.exit(0 if any(all(r['promotable'] == 'True' for r in rows if r['policy'] == a) for a in arms) else 1)
PY
then
    echo 'ST2 has a three-domain candidate. Scratch gate closed.'
    exit 0
fi
echo 'All four ST2 treatments missed the joint promotion gate. Starting matched scratch pair.'
for arm in legacy both; do
    label="scratch_${arm}_s42"
    "$training" test/train_velocity_prioritized_stop.py "$base/train/$label" "$arm" \
        --steps 85000 --initialization scratch > "$base/train/$label.log" 2>&1
    bash test/queue_velocity_prioritized_stop.sh "$base" "$label"
done
