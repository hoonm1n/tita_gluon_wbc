#!/usr/bin/env bash
# TRAINING_SIM. Enter the Height curriculum after the matched CU0 decision.
set -eo pipefail
base=$(realpath "$1")
training="$HOME/venvs/tita_mjlab/bin/python"
while :; do
    count=0
    if [[ -f "$base/analysis/screen.csv" ]]; then
        count=$(awk -F, '$1 ~ /^(original|plateau)_s42_10000$/ {n++} END {print n+0}' "$base/analysis/screen.csv")
    fi
    if [[ "$count" = 6 ]]; then
        break
    fi
    sleep 12
done
if "$training" - "$base" <<'PY'
from pathlib import Path
import csv, sys
with (Path(sys.argv[1])/'analysis/screen.csv').open() as stream:
    rows = list(csv.DictReader(stream))
for arm in ('original_s42_10000','plateau_s42_10000'):
    results = [row for row in rows if row['policy'] == arm]
    if len(results)==3 and all(row['passes_height_development']=='True' for row in results):
        print('CU0 Height candidate:',arm)
        sys.exit(0)
sys.exit(1)
PY
then
    echo 'CU0 produced a candidate for Height deadline verification.'
    exit 0
fi
echo 'CU0 had no joint Height and protection pass. Starting Height-only range comparison.'
bash test/queue_progressive_posture.sh "$base"     height_small_s42:2500 height_small_s42:5000 height_small_s42:7500     height_small_s42:10000 height_full_s42:10000 > "$base/cu1_eval_queue.log" 2>&1 &
eval_pid=$!
for arm in height_small height_full; do
    "$training" test/train_progressive_posture.py "$base/train/${arm}_s42" "$arm" > "$base/train/${arm}_s42.log" 2>&1
done
wait "$eval_pid"
