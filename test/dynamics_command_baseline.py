"""DESKTOP_DRY_RUN: freeze B0 and the existing tracking/physical trace inputs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.with_name("tita_gluon_wbc")
B0 = SOURCE / "mj_lab/logs/flash_sac/tita_mjlab_105342_003783/model_85000"
ACTOR_SHA = "011c043642752e3e4adc51f8d401d9dbbce8a9d2d98948f813358fde6eb893a5"
EXP = ROOT / "docs/exp"
TRACES = {
    "reverse_high": EXP / "2026-11-24/posture_height_phase1/eval/B0/sim100/reverse_high",
    "combined": EXP / "2026-11-24/control_characteristics/combined",
    "low_friction_forward": EXP / "2026-11-24/control_characteristics/forward_12--mu=0.2",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def revision(root):
    def git(*args):
        return subprocess.check_output(["git", "-C", root, *args])

    return {"head": git("rev-parse", "HEAD").decode().strip(),
            "tracked_diff_sha256": hashlib.sha256(git("diff", "--binary", "HEAD")).hexdigest()}


def tracking(path):
    with path.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["domain"] == "sim100"
                and r["window"] == "late" and r["ref"] == "applied"
                and r["case"] not in ("sequence", "sequence_mirror")]
    base = {row["case"]: row for row in rows if row["policy"] == "B0"}
    assert len(base) == 21
    result = {}
    for policy in ("B0", "B1_s42_10000", "H1_s42_10000", "H2_s42_10000",
                   "H3_s42_10000", "Z25_s42_10000", "V25_s42_10000"):
        group = {row["case"]: row for row in rows if row["policy"] == policy}
        assert group.keys() == base.keys()
        relative, velocity, posture = 0, 0, 0
        for case, row in group.items():
            fields = ("vx_mae", "vy_mae", "wz_mae")
            errors = [float(row[field]) for field in fields]
            deltas = [value - float(base[case][field]) for value, field in zip(errors, fields)]
            relative += all(x <= bound + 1e-10 for x, bound in zip(deltas, (.01, .01, .02)))
            velocity += all(x <= bound for x, bound in zip(errors, (.10, .08, .12)))
            posture += (float(row["height_mae"]) <= .020 and
                        max(float(row["roll_mae"]), float(row["pitch_mae"])) <= np.deg2rad(3))
        result[policy] = dict(cases=len(group), relative_speed=relative, operational_speed=velocity,
                              posture=int(posture))
    return result


def trace_metrics(path):
    meta = json.loads((path / "manifest.json").read_text())
    assert meta["checkpoint_sha256"] == ACTOR_SHA
    with np.load(path / "policy.npz") as policy, np.load(path / "physics.npz") as physics:
        elapsed = float(policy["t_post"][-1])
        complete = elapsed >= 59.9
        tail = policy["t_post"] >= (50 if complete else elapsed - .1)
        physics_tail = physics["t_post"] >= (50 if complete else elapsed - .1)
        applied = policy["command_applied"][tail][:, [0, 2, 3, 4, 5]]
        measured = policy["body_gt"][tail][:, [0, 5, 6, 7, 9]]
        effort = physics["postclip"][physics_tail][:, [3, 7]]
        contacts = physics["contacts"][physics_tail]
        return dict(
            window="50_to_60_s" if complete else "final_100_ms",
            elapsed_s=elapsed,
            applied_command_mean=applied.mean(axis=0).tolist(),
            tracking_mae=np.abs(measured - applied).mean(axis=0).tolist(),
            peak_abs_wheel_torque_Nm=float(np.abs(effort).max()),
            bilateral_contact_fraction=float((contacts[:, :, 0] > 0).all(axis=1).mean()),
            files={name: digest(path / name) for name in ("manifest.json", "policy.npz", "physics.npz")},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assert digest(B0 / "actor.pt") == ACTOR_SHA
    metadata = json.loads((B0 / "ddt.json").read_text())
    for path, expected in metadata["training_source_sha256"].items():
        assert digest(SOURCE / path) == expected, path
    failure_matrix = EXP / "2026-11-25/posture_tracking_root_cause/failure_matrix.csv"
    manifest = dict(execution_domain="DESKTOP_DRY_RUN", evidence_status="PASS",
                    actor_sha256=ACTOR_SHA, source=revision(SOURCE), experiment=revision(ROOT),
                    b0_files={p.name: digest(p) for p in sorted(B0.iterdir()) if p.is_file()},
                    historical_source=metadata["training_source_sha256"],
                    tracking_source_sha256=digest(failure_matrix), tracking=tracking(failure_matrix),
                    traces={key: trace_metrics(path) for key, path in TRACES.items()})
    payload = json.dumps(manifest, indent=2, allow_nan=False)
    with args.output.open("x") as stream:
        stream.write(payload + "\n")
    print("[DESKTOP_DRY_RUN] PASS: B0 hashes, 21-case re-score and three physical traces")


if __name__ == "__main__":
    main()
