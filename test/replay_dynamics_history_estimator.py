"""DESKTOP_DRY_RUN: replay deployable wheel state estimates against saved truth."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from dynamics_command_baseline import ACTOR_SHA, EXP, TRACES, digest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mj_lab.robots.tita.common.history_observation import fuse_wheels, wheel_kinematics

NATIVE = EXP / "2026-11-24/posture_height_followup/diagnostics"
S1 = EXP / "2026-11-24/posture_height_phase1/eval"
POLICY_TO_MODEL = [0, 2, 4, 6, 1, 3, 5, 7]
B0_Q = torch.tensor([0., .8, -1.5, 0.] * 2)
RMSE_LIMITS = np.array([.08, .012])


def causal_preprocess(q, dq, reset):
    """Estimate leg rates from a local line fit and denoise wheel rate samples."""
    ticks = torch.arange(len(q))[:, None]
    start = torch.where(torch.from_numpy(reset), ticks, 0).cummax(0).values
    index = torch.maximum(ticks[..., None] - torch.arange(5), start[..., None])
    rows = torch.arange(q.shape[1])[None, :, None]
    q_hist, dq_hist = q[index, rows], dq[index, rows]
    time = .02 * (index - ticks[..., None])
    centered = time - time.mean(-1, keepdim=True)
    energy = centered.square().sum(-1, keepdim=True)
    leg_rate = (centered.unsqueeze(-1) * q_hist).sum(-2) / energy.clamp_min(1e-6)
    rates = dq_hist.mean(-2)
    legs = [0, 1, 2, 4, 5, 6]
    blend = torch.where(energy > .002, .65, 0.)
    rates[..., legs] = torch.lerp(rates[..., legs], leg_rate[..., legs], blend)
    return q, rates


def estimate(obs, reset, synthetic_dropout=False, filtered=False):
    obs = torch.from_numpy(np.ascontiguousarray(obs)).float()
    q = obs[..., 9:17][..., POLICY_TO_MODEL] + B0_Q
    dq = obs[..., 17:25][..., POLICY_TO_MODEL] / .05
    gyro, gravity = obs[..., :3] / .25, obs[..., 3:6]
    if filtered:
        q, dq = causal_preprocess(q, dq, reset)
    velocity, height = wheel_kinematics(q, dq, gravity, gyro, torch.full(q.shape[:-1], .0925))
    age = torch.zeros_like(q[..., :2])
    previous = torch.tensor([0., .335]).expand_as(age[0])
    outputs, confidences = [], []
    for t in range(len(age)):
        previous = torch.where(torch.from_numpy(reset[t])[:, None], torch.tensor([0., .335]), previous)
        if synthetic_dropout and 100 <= t % 200 < 105:
            age[t] = .02 * (t % 200 - 99)
            v, h = velocity[t - (t % 200 - 99)], height[t - (t % 200 - 99)]
        else:
            v, h = velocity[t], height[t]
        previous, confidence = fuse_wheels(v, h, age[t], previous)
        outputs.append(previous)
        confidences.append(confidence)
    return torch.stack(outputs).numpy(), torch.stack(confidences).numpy()


def score(obs, truth, reset, bilateral, inputs, synthetic_dropout=False, filtered=False):
    estimated, confidence = estimate(obs, reset, synthetic_dropout, filtered)
    error = estimated - truth
    by_status = {}
    for name, mask in (
        ("all", np.isfinite(truth).all(-1)),
        ("bilateral", bilateral),
        ("other_contact", ~bilateral),
        ("bilateral_high_confidence", bilateral & (confidence.min(-1) >= .5)),
    ):
        mask = mask & np.isfinite(truth).all(-1)
        if mask.any():
            by_status[name] = dict(samples=int(mask.sum()), rmse_vx_height=np.sqrt((error[mask]**2).mean(0)).tolist(),
                                   p95_abs_error_vx_height=np.quantile(np.abs(error[mask]), .95, axis=0).tolist())
    return dict(inputs=inputs, by_status=by_status, synthetic_dropout=synthetic_dropout, filtered=filtered,
                high_confidence_fraction=float((confidence.min(-1) >= .5).mean()),
                bilateral_gate_pass=bool("bilateral" in by_status and
                                         np.all(np.asarray(by_status["bilateral"]["rmse_vx_height"]) <= RMSE_LIMITS)))


def native(path, filtered=False):
    with np.load(path) as raw:
        obs = raw["actor_obs"][1:]
        truth = np.stack((raw["critic_obs"][1:, :, 0] / 2., raw["root_position"][:-1, :, 2]), -1)
        reset = (raw["terminated"][:-1, :obs.shape[1]] | raw["truncated"][:-1, :obs.shape[1]])
        truth[reset] = np.nan
        bilateral = (raw["feet"][:-1] > 0).all(-1)
    return score(obs, truth, reset, bilateral, {path.name: digest(path)}, filtered=filtered)


def sim2sim(path, synthetic_dropout=False, filtered=False):
    with np.load(path / "policy.npz") as policy, np.load(path / "physics.npz") as physics:
        obs = policy["obs"][:, None, :]
        _, ticks = np.unique(physics["policy_tick"], return_index=True)
        ticks = ticks[:len(obs)]
        pos, vel = physics["qpos_pre"][ticks], physics["qvel_pre"][ticks]
        vx = Rotation.from_quat(pos[:, 3:7], scalar_first=True).inv().apply(vel[:, :3])[:, 0]
        truth = np.stack((vx, pos[:, 2]), -1)[:, None, :]
        bilateral = (physics["contacts"][ticks, :, 0] > 0).all(-1)[:, None]
    reset = np.zeros(bilateral.shape, dtype=bool)
    reset[0] = True
    return score(obs, truth, reset, bilateral,
                 {name: digest(path / name) for name in ("policy.npz", "physics.npz")}, synthetic_dropout,
                 filtered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--filtered", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = {f"native_b0_{seed}": native(NATIVE / f"B0_{seed}" / "transitions.npz", args.filtered)
            for seed in (73101, 73102)}
    rows.update({f"sim_b0_{name}": sim2sim(path, filtered=args.filtered) for name, path in TRACES.items()})
    for domain in ("sim1", "sim100"):
        rows[f"{domain}_h3_combined"] = sim2sim(S1 / "H3_s42_10000" / domain / "combined", filtered=args.filtered)
    rows["sim_b0_combined_dropout"] = sim2sim(TRACES["combined"], synthetic_dropout=True, filtered=args.filtered)
    payload = dict(execution_domain="DESKTOP_DRY_RUN", evidence_status="SUSPICIOUS", actor_sha256=ACTOR_SHA,
                   method="saved actor sensor inputs; truth sampled at onset of PD step",
                   bilateral_rmse_limits=RMSE_LIMITS.tolist(), cases=rows)
    with args.output.open("x") as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    for name, row in rows.items():
        print(f"[DESKTOP_DRY_RUN] {name}: {row['by_status'].get('bilateral', {})}", flush=True)


if __name__ == "__main__":
    main()
