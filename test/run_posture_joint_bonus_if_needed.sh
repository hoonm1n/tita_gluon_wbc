#!/usr/bin/env bash
# TRAINING_SIM. Run one matched RW1 arm only when Height gains coexist with speed regression.
set -eo pipefail
base=$(realpath "$1")
training="$HOME/venvs/tita_mjlab/bin/python"
while :; do
    if [[ -s "$base/cu1_decision.log" ]] && rg -q 'Height deadline verification' "$base/cu1_decision.log"; then
        exit 0
    fi
    count=0
    if [[ -f "$base/analysis/screen.csv" ]]; then
        count=$(awk -F, '$1 ~ /^height_small_s42_(2500|5000|7500|10000)$/ || $1=="height_full_s42_10000" {n++} END {print n+0}' "$base/analysis/screen.csv")
    fi
    if [[ "$count" = 15 ]]; then
        break
    fi
    sleep 12
done
"$training" - "$base" <<'PY' > "$base/rw1_decision.json"
import csv, json, sys
from collections import defaultdict
from pathlib import Path
root=Path(sys.argv[1])
with (root/'analysis/screen.csv').open() as stream:
    values=defaultdict(list)
    for row in csv.DictReader(stream):
        values[row['policy']].append(row)
with (root/'analysis/protection_failures.csv').open() as stream:
    speed={(r['policy'],r['domain']) for r in csv.DictReader(stream)
           if r['gate']=='late_regression' and r['axis'] in ('vx','vy','wz')}
result={'arm':None,'reason':'No unresolved matched Height-gain/speed-regression condition'}
pairs=[values[f'height_small_s42_{step}'] for step in (2500,5000,7500,10000)]
passes=[len(rows)==3 and all(int(r['protection_failures'])==0 for r in rows) for rows in pairs]
if any(a and b for a,b in zip(passes,passes[1:])):
    result['reason']='The smaller Height range reached two consecutive protection passes'
elif any(len(rows)==3 and all(r['passes_height_development']=='True' for r in rows) for rows in values.values()):
    result['reason']='An existing checkpoint passed the Height and protection gate'
else:
    for arm in ('plateau','height_full'):
        name=f'{arm}_s42_10000'
        relevant=[r['domain'] for r in values[name] if r['passes_height25']=='True' and (name,r['domain']) in speed]
        if relevant:
            result=dict(arm=arm,control=name,domains=relevant,weight=json.loads((root/'rw1_calibration.json').read_text())['weight'])
            break
print(json.dumps(result,indent=2))
PY
arm=$("$training" - "$base/rw1_decision.json" <<'PY'
import json,sys
print(json.load(open(sys.argv[1]))['arm'] or '')
PY
)
if [[ -z "$arm" ]]; then
    cat "$base/rw1_decision.json"
    exit 0
fi
weight=$("$training" - "$base/rw1_decision.json" <<'PY'
import json,sys
print(json.load(open(sys.argv[1]))['weight'])
PY
)
"$training" test/train_progressive_posture.py "$base/train/rw1_s42" "$arm" \
   --joint-bonus-weight "$weight" > "$base/train/rw1_s42.log" 2>&1
bash test/queue_progressive_posture.sh "$base" rw1_s42:10000
