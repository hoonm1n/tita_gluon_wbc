#!/usr/bin/env bash
# Run on the workstation with a user-authenticated ControlMaster.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
alias_name=ars-cluster
cluster_user=junghoonk
remote_root=/home3/junghoonk/tita

fail() { echo "$*" >&2; exit 1; }
id_token() { [[ "$1" =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]] || fail "Invalid identifier: $1"; }
hash_token() { [[ "$1" =~ ^[a-f0-9]{64}$ ]] || fail "Invalid SHA-256: $1"; }
job_token() { [[ "$1" =~ ^[0-9]+$ ]] || fail "Invalid Job ID: $1"; }
log_use() {
    printf '\n- %s · %s · %s\n' "$(date -Iseconds)" "$cluster_user" "$*" >> "$here/USAGE_LOG.md"
}
require_master() {
    for p in "$HOME/.codex/AGENTS.md" "$HOME/cluster/"{README,CLUSTER_POLICY,CLUSTER_USAGE}.md; do
        [[ -r "$p" ]] || fail "Required policy unavailable: $p"
    done
    ssh -O check "$alias_name" >/dev/null 2>&1 ||
        fail 'ControlMaster unavailable. Open it in the workstation terminal with ssh -MNf ars-cluster.'
}
remote() {
    # ProxyCommand=false prevents a fallback login if the asserted master vanishes.
    ssh -o BatchMode=yes -o ProxyCommand=false -o ConnectTimeout=5 "$alias_name" "$@"
}
check_login() {
    require_master
    remote "test \"\$(id -un)\" = $cluster_user && test \"\$HOME\" = ${remote_root%/tita} && test \"\$(ulimit -v)\" = unlimited" ||
        fail "Remote account, home or virtual-memory limit differs. Inspect preflight."
}
submit() {
    local script=$1 opts=$2 label=$3
    shift 3
    local id
    id=$(remote "sbatch --parsable --chdir=$remote_root $opts /dev/stdin" "$@" < "$script")
    log_use "submitted $label | $id | $opts | $*"
    echo "$id"
}
check_result_path() {
    [[ "$1" =~ ^[[:alnum:]_-]+(/[[:alnum:]_.-]+)+[.]tar[.]gz$ && "$1" != *".."* ]] ||
        fail "Expected a safe path below results/: $1"
}
action=${1:-help}
if (( $# )); then shift; fi
case "$action" in
    pack) python3 -B "$here/pack.py" pack "${1:?output archive required}" ;;
    preflight)
        require_master
        log_use "read-only identity, quota, partitions and Slurm priority configuration"
        remote 'id -un; hostname -s; printenv HOME; ulimit -v; quota -s; sinfo -h -p A100-80GB,cpu-max16 -o "%P %c %G %l" | sort -u; scontrol show config | awk "/^Priority(Type|WeightFair[Ss]hare|DecayHalfLife)/"; sshare -l -u "$USER" || echo "Account FairShare unavailable"'
        ;;
    sync)
        check_login
        file=${1:?source archive required}
        sha=$(sha256sum "$file" | cut -d' ' -f1)
        remote "quota -s && umask 077 && mkdir -p $remote_root/{inputs,dist,results,logs}"
        log_use "sync source $sha"
        rsync -ai --ignore-existing -e 'ssh -o BatchMode=yes -o ProxyCommand=false' -- \
            "$file" "$alias_name:$remote_root/inputs/source-$sha.tar.gz"
        echo "$sha"
        ;;
    build)
        check_login
        sha=${1:?source SHA required}; hash_token "$sha"
        submit "$here/build_env.sbatch" "--output=$remote_root/logs/build_%j.out" \
            build "$remote_root" "$sha"
        ;;
    submit|resume)
        check_login
        sha=${1:?source SHA required}; hash_token "$sha"
        runtime=${2:?runtime SHA or build-JobID required}
        if [[ "$runtime" != build-* ]]; then hash_token "$runtime"
        else job_token "${runtime#build-}"
        fi
        experiment=${3:?manifest name required}; id_token "$experiment"
        rows=${4:?job id required}
        input=${5:--}
        after=${6:--}
        limit=${7:-30}
        goal=${8:--}
        [[ "$limit" =~ ^[1-9][0-9]{0,3}$ && "$limit" -le 4320 ]] || fail 'Invalid wall time in minutes'
        if [[ "$input" != "-" ]]; then check_result_path "$input"; fi
        if [[ "$action" == resume ]]; then
            [[ "$goal" =~ ^[1-9][0-9]*$ && "$input" != "-" ]] || fail 'Resume needs input and total step'
        else
            [[ "$goal" == "-" ]] || fail 'Use resume for a continuation'
        fi
        manifest="$here/experiments/$experiment.json"
        count=$(python3 -B -c '
import json, re, sys
manifest, names = sys.argv[1], sys.argv[2].split(",")
known = {job["id"] for job in json.load(open(manifest))["jobs"]}
if len(names) != len(set(names)) or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", n) or n not in known for n in names):
    raise SystemExit("Invalid or duplicate manifest job IDs")
print(len(names))
' "$manifest" "$rows")
        opts="--output=$remote_root/logs/run_%j.out --time=$limit"
        if (( count > 1 )); then opts="$opts --array=0-$((count-1))%2"; fi
        if [[ "$after" != "-" ]]; then
            job_token "$after"
            opts="$opts --dependency=afterok:$after --kill-on-invalid-dep=yes"
        fi
        submit "$here/run.sbatch" "$opts" "$action $experiment" "$remote_root" "$sha" "$runtime" "$experiment" "$rows" "$input" "$goal"
        ;;
    status|accounting)
        require_master
        job=${1:?Job ID required}; job_token "$job"
        if [[ "$action" == status ]]; then
            log_use "status query $job"
            remote "squeue -j $job -u $cluster_user"
        else
            log_use "accounting query $job"
            remote "sacct -j $job -P --format=JobID,State,ExitCode,ElapsedRaw,AllocTRES,MaxRSS,Submit,Start,End"
        fi
        ;;
    fetch)
        require_master
        item=${1:?relative archive path required}; check_result_path "$item"
        dest=${2:?local destination directory required}
        mkdir -p "$dest"
        name=${item##*/}
        log_use "fetch $item"
        for file in "$item" "$item.sha256"; do
            rsync -ai --ignore-existing -e 'ssh -o BatchMode=yes -o ProxyCommand=false' -- \
                "$alias_name:$remote_root/results/$file" "$dest/"
        done
        (cd "$dest" && sha256sum -c "$name.sha256")
        ;;
    disconnect)
        require_master
        ssh -O exit "$alias_name"
        log_use "closed ControlMaster"
        ;;
    *) echo 'Usage: cluster.sh {preflight|pack|sync|build|submit|resume|status|accounting|fetch|disconnect}' ;;
esac
