"""Run a declared TITA experiment and preserve sealed outputs."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import time

from pack import digest, verify

ROOT = Path(__file__).resolve().parents[1]


def token(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Invalid identifier: {value}")
    return value


def seal(path):
    meta = json.loads((path / "ddt.json").read_text())
    for name, key in (("actor.pt", "actor_sha256"), ("env.pkl", "env_config_sha256"),
                      ("env.yaml", "playback_config_sha256")):
        if digest(path / name) != meta[key]:
            raise ValueError(f"Invalid checkpoint: {path / name}")
    for name in ("agent.json", "critic.pt", "target_critic.pt", "temperature.pt", "agent_state.pt"):
        if not (path / name).stat().st_size:
            raise ValueError(f"Empty checkpoint file: {path / name}")
    if meta["agent"]["normalize_reward"] and not (path / "reward_normalizer.pt").stat().st_size:
        raise ValueError("Empty reward normalizer")
    if meta.get("replay_saved") and not (path / "replay_buffer.pt").stat().st_size:
        raise ValueError("Empty replay buffer")
    if meta.get("recovery_sha256") and digest(path / "recovery.pt") != meta["recovery_sha256"]:
        raise ValueError("Recovery state hash differs")
    return meta


def archive(destination, *paths, without_checkpoints=False, staging=None):
    partial = destination.with_suffix(".partial")
    def retain(member):
        if without_checkpoints and any(re.fullmatch(r"model_\d+", part) for part in Path(member.name).parts):
            return None
        return member

    staging_area = TemporaryDirectory(dir=staging) if staging is not None else nullcontext()
    with staging_area as directory:
        staged = Path(directory) / destination.name if directory else partial
        with staged.open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz", compresslevel=1) as tar:
            for path in paths:
                if path.exists():
                    tar.add(path, arcname=path.name, filter=retain)
        sha = digest(staged)
        if directory:
            # Keep compression and the checksum read on job SSD. Publish one
            # sequential copy, then expose its checksum for verified fetches.
            with staged.open("rb") as source, partial.open("xb") as converted:
                shutil.copyfileobj(source, converted, length=8 * 1024 * 1024)
    partial.rename(destination)
    destination.with_name(destination.name + ".sha256").write_text(f"{sha}  {destination.name}\n")


def run(args):
    manifest = json.loads(args.manifest.read_text())
    job = next(row for row in manifest["jobs"] if row["id"] == args.job)
    pd500 = manifest["experiment_id"] == "tita-history-pd500-scratch-v1"
    if args.link_local_checkpoints and (not pd500 or args.backend != "local" or job["kind"] != "train"):
        raise ValueError("Checkpoint links require local PD500 training")
    b0 = ROOT / manifest["checkpoint"]
    if digest(b0 / "actor.pt") != manifest["actor_sha256"]:
        raise ValueError("B0 hash differs")
    source = ROOT.with_name("tita_gluon_wbc")
    entry = (ROOT / job["entry"]).resolve()
    if not entry.is_relative_to(ROOT):
        raise ValueError("Entry point outside source")
    out = args.work / "output"
    params = {"out": out, "b0": b0, "initial": ROOT / manifest["initial"]}
    if job.get("requires_pd500_timestep"):
        selection = ROOT / "server/experiments/history_pd500_timestep.json"
        if not selection.is_file():
            raise ValueError("The PD500 physics timestep has not been selected")
        selected = json.loads(selection.read_text())
        hz = selected.get("selected_hz")
        suites = {"native/representative", "native/edge", "native/combined",
                  "sim1/representative", "sim1/edge", "sim100/representative", "sim100/edge"}
        results = selected.get("results", {})
        if (hz not in (1000, 2000) or selected.get("rates_hz") != [hz, 2 * hz]
                or selected.get("actor_sha256") != manifest["actor_sha256"]
                or selected.get("evidence_status") != "PASS" or set(results) != suites
                or not all(row["pass_pair"] for row in results.values())
                or (hz == 2000 and not selected.get("prior_rejection_sha256"))):
            raise ValueError("A passing PD500 physics comparison is required")
        params["physics_hz"] = hz
    if args.input:
        seal(args.input)
        params["input"] = args.input.resolve()
    command = [sys.executable, str(entry), *(arg.format_map(params) for arg in job["args"])]
    goal = job.get("step")
    if args.resume is not None:
        if not args.input or job["kind"] != "train":
            raise ValueError("Resume requires a training job and a sealed input checkpoint")
        meta = seal(args.input)
        if args.resume <= meta["step"] or job["seed"] != meta["agent"]["seed"]:
            raise ValueError("Resume requires a later total step and the checkpoint's original seed")
        goal = args.resume
        agent = meta["agent"]
        import yaml

        worlds = yaml.safe_load((args.input / "mjlab_env.yaml").read_text())["scene"]["num_envs"]
        command = [sys.executable, "-m", "mj_lab.scripts.train", "--headless",
                   "--task", meta["task"], "--resume", str(args.input.resolve()),
                   "--steps", str(goal), "--seed", str(job["seed"]),
                   "--num_envs", str(worlds), "--buffer_size", str(agent["buffer_max_length"]),
                   "--min_buffer", str(agent["buffer_min_length"]), "--batch_size",
                   str(agent["sample_batch_size"]), "--updates_per_step", "2",
                   "--save_every", "2500", "--video_interval", "0", "--logger", "wandb",
                   "--wandb_mode", "offline",
                   "--compile" if agent["use_compile"] else "--no-compile",
                   "--amp" if agent["use_amp"] else "--no-amp"]
        if "--experiment-lineage" in job["args"]:
            index = job["args"].index("--experiment-lineage")
            if (meta["task"] != job["args"][job["args"].index("--task") + 1]
                    or meta.get("experiment_lineage") != job["args"][index + 1]):
                raise ValueError("Recovery must belong to the selected experiment job")
            command[command.index("--save_every") + 1] = job["args"][job["args"].index("--save_every") + 1]
            command += ["--experiment-lineage", job["args"][index + 1], "--recovery-every",
                        job["args"][job["args"].index("--recovery-every") + 1]]
    if job.get("native_worktree") and job["kind"] == "train":
        command = [sys.executable, "-m", "mj_lab.scripts.train", *command[2:]] if args.resume is None else command
    args.work.mkdir(parents=True, exist_ok=False)
    args.publish.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    if job.get("native_worktree") or job.get("heading_runtime"):
        checkout = source / "third_party/mjlab"
        env["TITA_MJLAB_CHECKOUT"] = str(checkout)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), str(checkout / "src"), env.get("PYTHONPATH"))))
    env.pop("WANDB_API_KEY", None)
    if args.resume is not None:
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "test"), env.get("PYTHONPATH"))))
    env.update(WANDB_MODE="offline", WANDB_DIR=str(args.work), PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", WANDB_DISABLE_GIT="true")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                          "--format=csv,noheader"], capture_output=True, text=True, check=False).stdout.strip()
    record = dict(
        experiment=manifest["experiment_id"], job=job, argv=command, backend=args.backend,
        execution_domain="TRAINING_SIM" if job["kind"] == "train" else "VALIDATION_SIM",
        slurm_job_id=os.getenv("SLURM_JOB_ID"), slurm_array_id=os.getenv("SLURM_ARRAY_JOB_ID"),
        slurm_task_id=os.getenv("SLURM_ARRAY_TASK_ID"), gpu=gpu, parent_actor=(
            digest(args.input / "actor.pt") if args.input else None if job.get("native_worktree") else manifest["actor_sha256"]),
        source_sha256=os.getenv("TITA_SOURCE_SHA"), runtime_sha256=os.getenv("TITA_RUNTIME_SHA"),
        started=datetime.now(timezone.utc).isoformat(), resume_total_step=args.resume,
        replay_restored=meta.get("replay_saved", False) if args.resume is not None else None,
    )
    start = time.monotonic()
    staging = args.work if pd500 and args.backend == "cluster" else None
    interrupted = False
    published = set()
    train_root = source if args.resume is not None and not job.get("native_worktree") else ROOT
    logs = train_root / "mj_lab/logs/flash_sac"
    before = set(logs.glob("tita_mjlab_*"))

    def checkpoints():
        roots = sorted(set(logs.glob("tita_mjlab_*")) - before)
        roots += sorted(out.glob("mj_lab/logs/flash_sac/tita_mjlab_*"))
        return [p.parent for r in roots for p in sorted(r.glob("model_*/ddt.json"))]

    def publish_checkpoints():
        for path in checkpoints():
            if path in published:
                continue
            try:
                meta = seal(path)
            except (ValueError, OSError, KeyError):
                continue
            if args.link_local_checkpoints:
                (args.publish / path.name).symlink_to(path.resolve(), target_is_directory=True)
            else:
                archive(args.publish / f"model_{meta['step']}.tar.gz", path, staging=staging)
            published.add(path)

    cwd = train_root
    log = args.work / "process.log"
    show_training_progress = job["kind"] == "train" and pd500
    with log.open("w") as stream, log.open() as progress:
        child = subprocess.Popen(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                 start_new_session=True)

        def stop(_signum, _frame):
            nonlocal interrupted
            interrupted = True
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)

        for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, stop)

        def publish_progress():
            if show_training_progress:
                for line in progress:
                    if line.startswith("[TRAINING_SIM] mjlab step="):
                        print(line.rstrip(), flush=True)

        try:
            while child.poll() is None:
                time.sleep(2)
                publish_progress()
                publish_checkpoints()
            publish_progress()
            publish_checkpoints()
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=30)

    artifacts = [out]
    matches = set(re.findall(r"offline-run-\d+_\d+-([A-Za-z0-9]+)", log.read_text()))
    if job["kind"] == "train":
        if args.link_local_checkpoints:
            complete = (args.publish / f"model_{goal}" / "ddt.json").is_file()
        else:
            complete = (args.publish / f"model_{goal}.tar.gz.sha256").is_file()
        paths = (source, ROOT)
        for tree in paths:
            for evidence in (tree / "docs/exp").glob("*/tita_mjlab_*_result.json"):
                if evidence.stat().st_mtime >= time.time() - (time.monotonic() - start) - 2:
                    artifacts.extend(evidence.parent.glob(evidence.name.removesuffix("_result.json") + "*"))
                    for run_id in matches:
                        artifacts.extend((evidence.parent / "wandb").glob(f"offline-run-*-{run_id}"))
        # The B1 wrapper writes W&B/effective logs under ROOT; snapshots were sealed separately.
    else:
        directories = [out / suite for suite in job.get("output_suites", [""])]
        complete = all((folder / "manifest.json").is_file()
                       and (folder / "rollout.npz").is_file()
                       and json.loads((folder / "manifest.json").read_text())["checkpoint_sha256"]
                       == record["parent_actor"] for folder in directories)
    success = child.returncode == 0 and complete and not interrupted
    record.update(returncode=child.returncode, interrupted=interrupted, elapsed_seconds=time.monotonic()-start,
                  evidence_status="PASS" if success else "FAIL",
                  checkpoints=sorted(p.name for p in published))
    record["wandb_run_ids"] = sorted(matches)
    summary = args.work / "run.json"
    summary.write_text(json.dumps(record, indent=2) + "\n")
    archive(args.publish / ("result.tar.gz" if success else "partial-result.tar.gz"),
            summary, log, *artifacts, without_checkpoints=True, staging=staging)
    print(json.dumps(record, indent=2))
    return 0 if success else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("job", type=token)
    parser.add_argument("work", type=Path)
    parser.add_argument("publish", type=Path)
    parser.add_argument("--backend", choices=("local", "cluster"), required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--resume", type=int)
    parser.add_argument("--link-local-checkpoints", action="store_true",
                        help="Publish links to sealed local PD500 checkpoints without duplicating replay files")
    args = parser.parse_args()
    args.work = args.work.resolve()
    args.publish = args.publish.resolve()
    if args.backend == "cluster":
        verify(ROOT.parent)
    sys.exit(run(args))
