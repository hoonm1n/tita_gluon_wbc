"""TRAINING_SIM: verify PD500 smoke archives and estimate Slurm wall time."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
import tarfile

ENVIRONMENTS = 4096
SMOKE_STEPS = 2500
MAIN_STEPS = 200_000


def read_member(archive, suffix):
    matches = [member for member in archive.getmembers() if member.name.endswith(suffix) and member.isfile()]
    if len(matches) != 1:
        raise ValueError(f"Expected one {suffix} in {archive.name}")
    with archive.extractfile(matches[0]) as stream:
        return stream.read()


def verify_smoke(path, reward_group, staging_minutes, *, gpu_name="A100"):
    with tarfile.open(path, "r:gz") as archive:
        run = json.loads(read_member(archive, "run.json"))
        args = json.loads(read_member(archive, "_args.json"))
        result = json.loads(read_member(archive, "_result.json"))
        metrics = [json.loads(line) for line in read_member(archive, "_metrics.jsonl").splitlines()]
    expected = {
        "task": "flat_history_velocity_progress_pd500", "seed": 42, "physics_hz": 2000,
        "reward_group": reward_group, "steps": SMOKE_STEPS, "num_envs": ENVIRONMENTS,
        "buffer_size": 1_000_000, "min_buffer": 100_000, "batch_size": 2048, "n_step": 3,
        "updates_per_step": 2, "resume": None, "warm_start": None,
    }
    if run["evidence_status"] != "PASS" or result["evidence_status"] != "PASS":
        raise ValueError(f"{reward_group} smoke did not pass")
    if any(args.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{reward_group} does not match the experiment settings")
    if not any(gpu_name in info and (gpu_name != "A100" or "80GB" in info)
               for info in run["gpu"].splitlines()):
        raise ValueError(f"{reward_group} smoke did not use the expected {gpu_name} GPU")
    if result["step"] != SMOKE_STEPS or result["updates"] != 4948 or not result["checkpoint_sha256"]:
        raise ValueError(f"{reward_group} checkpoint or learner count differs")
    first = next(row for row in metrics if row["updates"] > 0)
    if (first["step"], first["updates"], first["transitions"], first["replay_size"]) != (27, 2, 110592, 102400):
        raise ValueError(f"{reward_group} warm-up gate differs")
    if metrics[-1]["replay_size"] != 1_000_000:
        raise ValueError(f"{reward_group} replay did not fill")
    if any(not math.isfinite(row["reward_mean"]) for row in metrics):
        raise ValueError(f"{reward_group} has non-finite rewards")
    max_progress = max(row["progress_abs_max"] for row in metrics)
    if (reward_group == "no_progress" and max_progress != 0) or (reward_group == "progress" and max_progress <= 0):
        raise ValueError(f"{reward_group} reward ablation did not execute")
    rate = median(row["transitions_per_second"] for row in metrics[-3:])
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"{reward_group} has no valid throughput measurement")
    smoke_loop_seconds = SMOKE_STEPS * ENVIRONMENTS / metrics[-1]["transitions_per_second"]
    overhead_seconds = max(0, run["elapsed_seconds"] - smoke_loop_seconds)
    forecast_seconds = MAIN_STEPS * ENVIRONMENTS / rate + overhead_seconds + staging_minutes * 60
    wall_minutes = 30 * math.ceil(forecast_seconds * 1.25 / 1800)
    return dict(job_id=run["slurm_job_id"], actor_sha256=result["checkpoint_sha256"],
                transitions_per_second=rate, max_rss_kib=max(row["max_rss_kib"] for row in metrics),
                peak_cuda_device_used_bytes=max(row["cuda_device_used_bytes"] for row in metrics),
                estimated_minutes=forecast_seconds / 60, wall_minutes=wall_minutes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("no_progress", type=Path)
    parser.add_argument("progress", type=Path)
    parser.add_argument("--staging-minutes", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.staging_minutes) or args.staging_minutes < 0:
        parser.error("Staging time must be finite and non-negative")
    results = {name: verify_smoke(getattr(args, name), name, args.staging_minutes)
               for name in ("no_progress", "progress")}
    padded_minutes = max(run["wall_minutes"] for run in results.values())
    estimate = max(run["estimated_minutes"] for run in results.values())
    status = "PASS" if estimate < 4320 else "SUSPICIOUS"
    report = dict(execution_domain="TRAINING_SIM", evidence_status=status, groups=results,
                  wall_minutes=min(padded_minutes, 4320) if status == "PASS" else None,
                  margin_capped=status == "PASS" and padded_minutes > 4320)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
