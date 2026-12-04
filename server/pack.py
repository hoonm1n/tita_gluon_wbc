"""Package the local source and inputs, or verify an extracted package."""
import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
SOURCE = HERE.with_name("tita_gluon_wbc")
EXPERIMENT_TESTS = (
    "train_posture_phase1.py", "train_progressive_posture.py",
    "evaluate_posture_phase1.py", "evaluate_control_characteristics.py",
    "evaluate_sim2sim_heading.py", "evaluate_progressive_posture.py",
    "evaluate_velocity_prioritized_stop.py", "evaluate_velocity_prioritized_pose_rate.py",
    "velocity_prioritized_stop.py", "evaluate_posture_phase3.py",
    "evaluate_native_posture_followup.py", "native_posture_phase1.py",
    "score_progressive_posture.py", "summarize_posture_phase1.py",
    "analyze_velocity_prioritized_stop.py",
    "analyze_posture_root_cause.py", "report_posture_phase1.py",
    "score_velocity_prioritized_stop.py", "train_posture_phase3.py",
    "train_posture_followup.py",
    "evaluate_history_policy.py", "score_history_policy.py", "evaluate_pd500_native_suites.py",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args])


def inventory(root):
    return {
        str(p.relative_to(root)): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and ".git" not in p.relative_to(root).parts
        and p != root / "bundle.json"
    }


def copy(path, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, dest)
    shutil.copymode(path, dest)


def snapshot(repo, dest, include):
    diff = git(repo, "diff", "--binary", "HEAD", "--", *include)
    paths = git(repo, "ls-files", "-z", "--", *include).decode().strip("\0").split("\0")
    for name in filter(None, paths):
        path = repo / name
        if path.is_file():
            copy(path, dest / name)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "source.diff").write_bytes(diff)
    return git(repo, "rev-parse", "HEAD").decode().strip()


def pack(output, python):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tita-pack-") as work:
        root = Path(work)
        heading, source = root / HERE.name, root / SOURCE.name
        common = ("mj_lab", "isaac_lab/ddt_lab/scripts/flash_sac", "sim2sim/robot/tita",
                  "isaac_lab/ddt_lab/ddt_lab/tasks/manager_based/locomotion/robots/tita/agents/flash_sac_cfg.py")
        revisions = {HERE.name: snapshot(HERE, heading, (*common, "sim2sim/sim2sim_ros2_jazzy")),
                     SOURCE.name: snapshot(SOURCE, source, common)}
        for name in EXPERIMENT_TESTS:
            copy(HERE / "test" / name, heading / "test" / name)
        for name in ("mj_lab/robots/tita/common/history_observation.py",
                     "mj_lab/robots/tita/roll_pitch_height/history_env.py",
                     "mj_lab/robots/tita/roll_pitch_height/history_velocity_progress_env.py",
                     "mj_lab/robots/tita/roll_pitch_height/history_pd500_env.py"):
            if (HERE / name).is_file():
                copy(HERE / name, heading / name)
        for p in (HERE / "server").rglob("*"):
            if p.is_file() and p.suffix in {".py", ".sh", ".sbatch", ".json"}:
                copy(p, heading / p.relative_to(HERE))

        manifest = json.loads((heading / "server/experiments/posture.json").read_text())
        b0 = HERE / manifest["checkpoint"]
        for p in b0.rglob("*"):
            if p.is_file():
                copy(p, heading / p.relative_to(HERE))
        for name in ("initial.npz", "policy.npz"):
            path = HERE / "docs/exp/2026-11-24/posture_height_phase1/eval/B0/sim100/stop" / name
            copy(path, heading / manifest["initial"] / "stop" / name)

        pd500 = heading / "server/experiments/history_pd500_scratch.json"
        if pd500.is_file():
            pd500_manifest = json.loads(pd500.read_text())
            reference = Path(pd500_manifest["checkpoint"])
            # Evaluate the frozen policy without staging its training replay.
            source_checkpoint = Path(pd500_manifest["local_reference"])
            for name in ("actor.pt", "critic.pt", "target_critic.pt", "temperature.pt",
                         "agent_state.pt", "env.pkl", "env.yaml", "ddt.json", "agent.json"):
                copy(HERE / source_checkpoint / name, heading / reference / name)
            initial = Path(pd500_manifest["initial"])
            copy(HERE / pd500_manifest["local_initial"], heading / initial)
            selected = HERE / "server/experiments/history_pd500_timestep.json"
            if selected.is_file():
                copy(selected, heading / selected.relative_to(HERE))
            if digest(heading / reference / "actor.pt") != pd500_manifest["actor_sha256"]:
                raise ValueError("PD500 frozen 200K actor hash differs")

        upstream = SOURCE / "third_party/mjlab"
        if git(upstream, "status", "--porcelain"):
            raise ValueError("The mjlab checkout must be clean")
        mjlab = source / "third_party/mjlab"
        subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--no-tags",
                        upstream.as_uri(), mjlab], check=True)
        git(mjlab, "remote", "remove", "origin")
        revision = git(upstream, "rev-parse", "HEAD").decode().strip()
        freeze = subprocess.check_output(["uv", "pip", "freeze", "--python", python], text=True)
        (root / "requirements.txt").write_text("".join(
            line + "\n" for line in freeze.splitlines() if line and not line.startswith("-e ")
        ))
        (root / "bundle.json").write_text(json.dumps(
            {"revisions": revisions, "mjlab": revision, "files": inventory(root)}, indent=2))
        verify(root)
        with output.open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz", compresslevel=3) as tar:
            for p in sorted(root.iterdir()):
                tar.add(p, arcname=p.name)
    print(f"{digest(output)}  {output}")


def verify(root):
    bundle = json.loads((root / "bundle.json").read_text())
    if inventory(root) != bundle["files"]:
        raise ValueError("Bundle inventory differs")
    heading, source = root / HERE.name, root / SOURCE.name
    manifest = json.loads((heading / "server/experiments/posture.json").read_text())
    b0 = heading / manifest["checkpoint"]
    meta = json.loads((b0 / "ddt.json").read_text())
    if digest(b0 / "actor.pt") != manifest["actor_sha256"] or meta["actor_sha256"] != manifest["actor_sha256"]:
        raise ValueError("B0 actor hash differs")
    for path, expected in meta["training_source_sha256"].items():
        if digest(source / path) != expected:
            raise ValueError(f"B0 training source differs: {path}")
    mjlab = source / "third_party/mjlab"
    if git(mjlab, "rev-parse", "HEAD").decode().strip() != bundle["mjlab"]:
        raise ValueError("mjlab revision differs")
    if git(mjlab, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("mjlab source differs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "verify"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--python", type=Path, default=Path.home() / "venvs/tita_mjlab/bin/python")
    args = parser.parse_args()
    if args.action == "pack":
        pack(args.path, args.python)
    else:
        verify(args.path)
