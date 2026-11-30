"""DESKTOP_DRY_RUN: isolate rolling-model residual and observation corruption."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dynamics_command_baseline import ACTOR_SHA, digest
from replay_dynamics_history_estimator import NATIVE, POLICY_TO_MODEL, B0_Q, wheel_kinematics


def rolling_candidates(observation):
    obs = torch.from_numpy(np.ascontiguousarray(observation))
    position = obs[..., 9:17][..., POLICY_TO_MODEL] + B0_Q
    velocity = obs[..., 17:25][..., POLICY_TO_MODEL] / .05
    radius = torch.full(obs.shape[:-1], .0925)
    result, _ = wheel_kinematics(position, velocity, obs[..., 3:6], obs[..., :3] / .25, radius)
    return result[..., 0].numpy()


def audit(path):
    with np.load(path) as trace:
        policy, critic = trace["actor_obs"][1:], trace["critic_obs"][1:]
        noisy = policy[..., :25].copy()
        clean = critic[..., 3:28].copy()
        np.testing.assert_allclose(noisy[..., 6:9], clean[..., 6:9], atol=1e-7)
        truth = critic[..., 0] / 2.
        bilateral = (trace["feet"][:-1] > 0).all(-1)
        reset = trace["terminated"][:-1, :policy.shape[1]] | trace["truncated"][:-1, :policy.shape[1]]
    rolling_noisy = rolling_candidates(noisy)
    rolling_clean = rolling_candidates(clean)
    masks = {
        "bilateral": bilateral,
        "near_stopped": bilateral & (np.abs(truth) < .1),
        "moving": bilateral & (np.abs(truth) >= .1),
    }
    result = {}
    for name, mask in masks.items():
        mask &= ~reset
        actual = truth[mask]
        noisy_pair, clean_pair = rolling_noisy[mask], rolling_clean[mask]
        noisy_error = noisy_pair.mean(-1) - actual
        clean_error = clean_pair.mean(-1) - actual
        result[name] = dict(
            samples=len(actual),
            rmse_noisy_vx_m_s=float(np.sqrt(np.mean(noisy_error**2))),
            rmse_same_tick_noise_free_vx_m_s=float(np.sqrt(np.mean(clean_error**2))),
            shared_slip_error_fraction=float(((np.abs(clean_error) > .08) &
                                             (np.abs(clean_pair[:, 0]-clean_pair[:, 1]) < .08)).mean()),
        )
    return dict(input_sha256=digest(path), cohorts=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases = {f"B0_{seed}": audit(NATIVE / f"B0_{seed}" / "transitions.npz") for seed in (73101, 73102)}
    data = dict(execution_domain="DESKTOP_DRY_RUN", evidence_status="SUSPICIOUS", actor_sha256=ACTOR_SHA,
                note="Noise-free critic observations are used only as a diagnostic control.", cases=cases)
    with args.output.open("x") as stream:
        stream.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for name, row in cases.items():
        print(f"[DESKTOP_DRY_RUN] {name}: {row['cohorts']['bilateral']}", flush=True)


if __name__ == "__main__":
    main()
