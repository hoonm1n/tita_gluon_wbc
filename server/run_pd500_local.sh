#!/usr/bin/env bash
# TRAINING_SIM / VALIDATION_SIM. One offline GPU allocation on the workstation.
set -eo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
snapshot=$1
output=$2
archive=$3
frozen_eval=$4
train_python="$HOME/venvs/tita_mjlab/bin/python"
sim_python="$HOME/venvs/tita_wbc_jazzy/bin/python"
heading="$snapshot/tita_gluon_wbc_heading"
checkout="$snapshot/tita_gluon_wbc/third_party/mjlab"
selection="$heading/server/experiments/history_pd500_timestep.json"
manifest="$heading/server/experiments/history_pd500_scratch.json"
initial="$heading/inputs/pd500/initial.npz"
mkdir -p "$output"
source /opt/ros/jazzy/setup.bash
set -u
"$train_python" "$heading/server/pack.py" verify "$snapshot"
uv pip freeze --python "$train_python" | awk 'NF && !/^-e /' | diff -u "$snapshot/requirements.txt" -
TITA_SOURCE_SHA=$(sha256sum "$archive" | cut -d' ' -f1)
export TITA_SOURCE_SHA
export WANDB_MODE=offline
unset WANDB_API_KEY
read -r hz seed < <("$train_python" - "$selection" "$manifest" <<'PY'
import json, sys
from pathlib import Path
selection, manifest = [json.loads(Path(path).read_text()) for path in sys.argv[1:]]
if selection["evidence_status"] != "PASS" or selection["selected_hz"] not in (1000, 2000):
    raise SystemExit("PD500 evaluation requires a validated timestep")
if selection["actor_sha256"] != manifest["actor_sha256"]:
    raise SystemExit("PD500 timestep and manifest references differ")
print(selection["selected_hz"], 84379)
PY
)
for job in main-no_progress main-progress; do
    PYTHONPATH="$heading:$checkout/src" "$train_python" "$heading/server/run.py" "$manifest" "$job" \
        "$output/work/$job" "$output/checkpoints/$job" --backend local --link-local-checkpoints
done

cd "$repo"
export PYTHONPATH="$repo:$repo/third_party/mjlab/src:$repo/sim2sim/sim2sim_ros2_jazzy:${PYTHONPATH:-}"
evaluate_history="$repo/test/evaluate_history_policy.py"
for job in main-no_progress main-progress; do
    policy="$output/checkpoints/$job/model_200000"
    scores="$output/evaluation/$job"
    mkdir -p "$scores/native"
    for step in 25000 50000 75000 100000 125000 150000 175000 200000; do
        "$train_python" "$evaluate_history" native "$output/checkpoints/$job/model_$step" "$initial" \
            "$scores/native/checkpoint_$step" --suite development --seed "$seed" --physics-hz "$hz"
    done
    "$train_python" "$repo/test/evaluate_pd500_native_suites.py" "$policy" "$initial" "$scores/native" \
        --physics-hz "$hz" --suite representative --suite edge --suite combined
    for group in friction mass_com inertia motor sensor delay push; do
        "$train_python" "$evaluate_history" native "$policy" "$initial" "$scores/native/$group" \
            --dr-group "$group" --repeats 64 --seed "$seed" --physics-hz "$hz" \
            --case stop --case forward_nominal --case reverse_high --case left_turn_stop --case combined
    done

    "$train_python" "$repo/isaac_lab/ddt_lab/scripts/flash_sac/export.py" \
        --checkpoint "$policy" --validation_python "$sim_python"
    for suite in representative edge; do
        "$sim_python" "$evaluate_history" sim2sim "$policy" "$initial" "$scores/sim2sim/$suite" \
            --suite "$suite" --seed "$seed" --physics-hz "$hz" --workers 4
    done
    report="$scores/report.json"
    if ! "$train_python" "$repo/test/report_pd500_policy.py" "$scores" "$frozen_eval" "$selection" "$report"; then
        "$train_python" - "$report" <<'PY_REPORT'
import json, sys
from pathlib import Path
if json.loads(Path(sys.argv[1]).read_text())["evidence_status"] != "FAIL":
    raise SystemExit("PD500 evaluation terminated without a policy verdict")
PY_REPORT
    fi
done
printf '[VALIDATION_SIM] Completed both PD500 evaluations in %s\n' "$output/evaluation"
