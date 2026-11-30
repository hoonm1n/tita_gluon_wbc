#!/usr/bin/env bash
#SBATCH --job-name=tita-build
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --partition=cpu-max16
#SBATCH --qos=nogpu
#SBATCH --propagate=NONE
#SBATCH --no-requeue
set -eo pipefail
source "/run/slurm/job_env_${SLURM_JOB_ID}"
set -u

project=$1
source_sha=$2
scratch=${LOCAL_JOB_BASE:?}
[[ "$scratch" == /local-data/* && "$(ulimit -v)" == unlimited ]]
test -w "$project/dist"
export TMPDIR="$scratch/tmp" UV_CACHE_DIR="$scratch/uv-cache" XDG_CACHE_HOME="$scratch/cache"
export UV_PYTHON_INSTALL_DIR="$scratch/python" UV_NO_CONFIG=1 UV_LINK_MODE=copy
mkdir -p "$TMPDIR" "$UV_CACHE_DIR" "$XDG_CACHE_HOME" "$scratch/source" "$scratch/runtime"
bundle="$project/inputs/source-$source_sha.tar.gz"
printf '%s  %s\n' "$source_sha" "$bundle" | sha256sum -c
tar -xzf "$bundle" -C "$scratch/source"

if [[ $(uv --version 2>/dev/null || true) == 'uv 0.10.0'* ]]; then
    uv_bin=$(command -v uv)
else
    url=https://github.com/astral-sh/uv/releases/download/0.10.0/uv-x86_64-unknown-linux-gnu.tar.gz
    curl --fail --silent --show-error --location "$url" -o "$scratch/uv.tar.gz"
    tar -xzf "$scratch/uv.tar.gz" -C "$scratch"
    uv_bin="$scratch/uv-x86_64-unknown-linux-gnu/uv"
fi
sha256sum "$uv_bin"
"$uv_bin" python install --no-bin --no-registry 3.12.3
python=$("$uv_bin" python find --managed-python 3.12.3)
mv "$(dirname "$(dirname "$python")")" "$scratch/runtime/python"
python="$scratch/runtime/python/bin/python3.12"
"$uv_bin" pip install --python "$python" --target "$scratch/runtime/site" \
    --only-binary :all: --torch-backend=cu128 -r "$scratch/source/requirements.txt"

# Both wheels install files under mujoco/. The local interpreter's RECORD hashes
# show that 3.11.0 wins every overlap and core contributes its unique files.
for dist in mujoco-core mujoco; do
    pin=$(awk -v prefix="$dist==" 'index($0,prefix)==1' "$scratch/source/requirements.txt")
    [[ -n "$pin" ]]
    overlay="$scratch/overlay-$dist"
    "$uv_bin" pip install --python "$python" --target "$overlay" \
        --only-binary :all: --no-deps "$pin"
    cp -a --remove-destination "$overlay/mujoco/." "$scratch/runtime/site/mujoco/"
done

# Deliberately validate the runtime at a different prefix from installation.
mv "$scratch/runtime" "$scratch/relocated"
source_repo="$scratch/source/tita_gluon_wbc"
heading="$scratch/source/tita_gluon_wbc_heading"
cd "$source_repo"
export PYTHONPATH="$scratch/relocated/site:$source_repo/third_party/mjlab/src:$source_repo"
export PYTHONDONTWRITEBYTECODE=1
python="$scratch/relocated/python/bin/python3.12"
"$python" "$heading/server/pack.py" verify "$scratch/source"
"$python" -c '
import pathlib, pickle, sys
import torch, warp, mujoco, mujoco_warp
from mjlab.envs import ManagerBasedRlEnv
from mj_lab.flash_sac import runtime
runtime.setup_imports(False)
p = pathlib.Path(sys.argv[1])
with p.open("rb") as stream:
    assert pickle.load(stream).scene.num_envs == 4096
assert mujoco.__version__ == "3.11.0"
print(sys.version, torch.__version__, warp.__version__, mujoco.__version__)
print("Imported FlashSAC and deserialized B0.")
' "$heading/mj_lab/logs/flash_sac/heading_baseline/model_85000/env.pkl"
cp "$scratch/source/requirements.txt" "$scratch/relocated/"
tar -czf "$scratch/runtime.tar.gz" -C "$scratch/relocated" .
hash=$(sha256sum "$scratch/runtime.tar.gz" | cut -d' ' -f1)
target="$project/dist/runtime-$hash.tar.gz"
if [[ ! -e "$target" ]]; then
    cp "$scratch/runtime.tar.gz" "$target.${SLURM_JOB_ID}.partial"
    printf '%s  %s\n' "$hash" "$target.${SLURM_JOB_ID}.partial" | sha256sum -c
    mv -n "$target.${SLURM_JOB_ID}.partial" "$target"
fi
printf 'Runtime SHA256 %s\n' "$hash"
