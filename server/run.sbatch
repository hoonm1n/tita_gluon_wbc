#!/usr/bin/env bash
#SBATCH --job-name=tita-run
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --partition=A100-80GB
#SBATCH --qos=hpgpu
#SBATCH --propagate=NONE
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@180
set -eo pipefail
source "/run/slurm/job_env_${SLURM_JOB_ID}"
set -u

project=$1
source_sha=$2
runtime_sha=$3
experiment=$4
jobs=$5
input=$6
resume=$7
if [[ "$runtime_sha" =~ ^build-([0-9]+)$ ]]; then
    build_id=${BASH_REMATCH[1]}
    runtime_sha=$(awk '/^Runtime SHA256 / {print $3}' "$project/logs/build_${build_id}.out")
fi
[[ "$runtime_sha" =~ ^[a-f0-9]{64}$ ]]
scratch=${LOCAL_JOB_BASE:?}
[[ "$scratch" == /local-data/* && "$(ulimit -v)" == unlimited ]]
mkdir -p "$scratch/code" "$scratch/runtime" "$scratch/tmp" "$scratch/cache"
export TMPDIR="$scratch/tmp" XDG_CACHE_HOME="$scratch/cache" WARP_CACHE_PATH="$scratch/cache/warp"
export TITA_SOURCE_SHA="$source_sha" TITA_RUNTIME_SHA="$runtime_sha"
export PYTHONDONTWRITEBYTECODE=1
unset WANDB_API_KEY

IFS=, read -r -a job_rows <<< "$jobs"
job=${job_rows[${SLURM_ARRAY_TASK_ID:-0}]:?}
stage() {
    local path=$1 digest=$2 dest=$3 staged start
    start=$SECONDS
    staged="$scratch/${path##*/}"
    printf '[stage] Copy %s to job SSD\n' "${path##*/}"
    cp "$path" "$staged"
    printf '[stage] Copy completed in %s seconds\n' "$((SECONDS - start))"
    printf '%s  %s\n' "$digest" "$staged" | sha256sum -c
    tar -xzf "$staged" -C "$dest"
    rm -- "$staged"
    printf '[stage] Verified archive unpacked after %s seconds\n' "$((SECONDS - start))"
}
stage "$project/inputs/source-$source_sha.tar.gz" "$source_sha" "$scratch/code"
stage "$project/dist/runtime-$runtime_sha.tar.gz" "$runtime_sha" "$scratch/runtime"
diff -u "$scratch/code/requirements.txt" "$scratch/runtime/requirements.txt"
source_repo="$scratch/code/tita_gluon_wbc"
heading="$scratch/code/tita_gluon_wbc_heading"
export PYTHONPATH="$scratch/runtime/site:$source_repo/third_party/mjlab/src:$source_repo"
python="$scratch/runtime/python/bin/python3.12"
options=()
if [[ "$input" != "-" ]]; then
    mkdir "$scratch/input"
    input_file="$project/results/$input"
    (cd "$(dirname "$input_file")" && sha256sum -c "$(basename "$input_file").sha256")
    tar -xzf "$input_file" -C "$scratch/input"
    options+=(--input "$scratch/input/$(basename "$input_file" .tar.gz)")
fi
if [[ "$resume" != "-" ]]; then options+=(--resume "$resume"); fi
"$python" "$heading/server/run.py" "$heading/server/experiments/$experiment.json" "$job" \
    "$scratch/work" "$project/results/$experiment/$job/$SLURM_JOB_ID" \
    --backend cluster "${options[@]}" &
runner=$!
forward() { kill -s "$1" "$runner" 2>/dev/null || true; }
trap 'forward USR1' USR1
trap 'forward TERM' TERM
set +e
wait "$runner"
rc=$?
if kill -0 "$runner" 2>/dev/null; then wait "$runner"; rc=$?; fi
exit "$rc"
