#!/usr/bin/env bash
# TRAINING_SIM / VALIDATION_SIM. Score completed nominal posture candidates.
set -eo pipefail
base=$(realpath "$1")
shift
training="$HOME/venvs/tita_mjlab/bin/python"
validation="$HOME/venvs/tita_wbc_jazzy/bin/python"
initial="$PWD/docs/exp/2026-11-25/posture_height_phase3/eval/B0/sim100"
source /opt/ros/jazzy/setup.bash
for label in "$@"; do
    arm="${label%:*}"
    step="${label#*:}"
    source_log="$base/train/$arm.log"
    while :; do
        checkpoint=""
        if [[ -d "$base/train/$arm/mj_lab" ]]; then
            checkpoint=$(find "$base/train/$arm/mj_lab" -type d -name "model_$step" |head -1)
        fi
        if [[ -n "$checkpoint" && -f "$checkpoint/ddt.json" ]] &&
            rg -q "Successfully saved checkpoint .*model_$step[.]" "$source_log"; then
            break
        fi
        if [[ -f "$source_log" ]] && rg -q '\[TRAINING_SIM\] FAIL:' "$source_log"; then
            tail -30 "$source_log"
            exit 1
        fi
        sleep 10
    done
    output="$base/eval/${arm}_$step"
    mkdir -p "$output"
    if [[ ! -f "$checkpoint/sim2sim/actor/manifest.json" ]]; then
        "$training" test/evaluate_posture_phase1.py "$output" "$checkpoint" export > "$output/export.log" 2>&1
    fi
    if [[ ! -f "$output/native/manifest.json" ]]; then
        "$training" test/evaluate_velocity_prioritized_stop.py native --checkpoint "$checkpoint" \
            --output "$output/native" --initial "$initial" > "$output/native.log" 2>&1 &
        native=$!
    else
        native=""
    fi
    "$validation" test/evaluate_progressive_posture.py sim "$output" "$checkpoint" > "$output/sim.log" 2>&1
    if [[ -n "$native" ]]; then
        wait "$native"
    fi
    "$training" test/score_progressive_posture.py "$base"
    "$training" test/report_progressive_posture.py "$base"
done
