#!/usr/bin/env bash
# TRAINING_SIM / VALIDATION_SIM. Evaluate frozen ST2 checkpoint files.
set -euo pipefail
base=$(realpath "$1")
shift
test "$#" -gt 0
training="$HOME/venvs/tita_mjlab/bin/python"
validation="$HOME/venvs/tita_wbc_jazzy/bin/python"
initial="$PWD/docs/exp/2026-11-25/posture_height_phase3/eval/B0/sim100"
set +u
source /opt/ros/jazzy/setup.bash
set -u
for label in "$@"; do
    arm="${label%_s*}"
    changed=()
    if [[ "$arm" = observation || "$arm" = both || "$arm" = scratch_both ]]; then
        changed+=(--fixed-observation)
    fi
    step=10000
    if [[ "$arm" = scratch_* ]]; then
        step=85000
    fi
    while :; do
        checkpoint=""
        if [[ -d "$base/train/$label/mj_lab" ]]; then
            checkpoint=$(find "$base/train/$label/mj_lab" -name "model_$step" -type d | head -1)
        fi
        if [[ -n "$checkpoint" && -f "$checkpoint/ddt.json" ]] &&
           rg -q "Completed $step vector steps" "$base/train/$label.log"; then
            break
        fi
        if [[ -f "$base/train/$label.log" ]] && rg -q '\[TRAINING_SIM\] FAIL:' "$base/train/$label.log"; then
            tail -40 "$base/train/$label.log"
            exit 1
        fi
        sleep 12
    done
    mkdir -p "$base/eval/$label"
    if [[ ! -f "$checkpoint/sim2sim/actor/manifest.json" ]]; then
        "$training" test/evaluate_velocity_prioritized_stop.py export --checkpoint "$checkpoint" > "$base/eval/$label/export.log" 2>&1
    fi
    if [[ ! -f "$base/eval/$label/native/manifest.json" ]]; then
        "$training" test/evaluate_velocity_prioritized_stop.py native --checkpoint "$checkpoint" --output "$base/eval/$label/native" --initial "$initial" > "$base/eval/$label/native.log" 2>&1 &
        native_pid=$!
    else
        native_pid=""
    fi
    "$validation" test/evaluate_velocity_prioritized_stop.py sim --checkpoint "$checkpoint" --output "$base/eval/$label" "${changed[@]}" > "$base/eval/$label/sim.log" 2>&1
    if [[ -n "$native_pid" ]]; then
        wait "$native_pid"
    fi
    "$training" test/score_velocity_prioritized_stop.py "$base"
    "$training" test/report_velocity_prioritized_stop.py "$base"
done
