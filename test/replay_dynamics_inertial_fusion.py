"""VALIDATION_SIM: evaluate causal inertial/rolling velocity on Native sensor traces."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dynamics_command_baseline import ACTOR_SHA, digest
from replay_dynamics_history_estimator import B0_Q, POLICY_TO_MODEL, causal_preprocess, wheel_kinematics


def fuse(obs, specific_force):
    sensor = torch.from_numpy(obs)
    acceleration = torch.from_numpy(specific_force)
    q = sensor[..., 9:17][..., POLICY_TO_MODEL] + B0_Q
    dq = sensor[..., 17:25][..., POLICY_TO_MODEL] / .05
    q, dq = causal_preprocess(q, dq, np.zeros(q.shape[:2], dtype=bool))
    gyro = sensor[..., :3] * 4.
    gravity = torch.nn.functional.normalize(sensor[..., 3:6], dim=-1)
    wheels, _ = wheel_kinematics(q, dq, gravity, gyro, torch.full(q.shape[:2], .0925))
    rolling = wheels.mean(-2)
    compare = torch.linalg.vector_norm(wheels[:, :, 0] - wheels[:, :, 1], dim=-1)
    estimate, filtered_gravity, filtered_gyro = rolling[0], gravity[0], gyro[0]
    predicted = [estimate]
    for tick in range(1, len(sensor)):
        filtered_gravity = torch.nn.functional.normalize(
            torch.lerp(filtered_gravity, gravity[tick], .25), dim=-1)
        filtered_gyro = torch.lerp(filtered_gyro, gyro[tick], .25)
        prediction = estimate + .02*(acceleration[tick-1] + 9.81*filtered_gravity -
                                     torch.linalg.cross(filtered_gyro, estimate))
        agreement = (1. - compare[tick] / .5).clamp(.05, 1.).unsqueeze(-1)
        # Use stronger corrections for vertical/lateral velocity to bound
        # inertial drift. Keep forward corrections gradual during slip.
        rate = agreement * sensor.new_tensor([.06, .14, .25])
        innovation = (rolling[tick] - prediction).clamp(-.8, .8)
        estimate = prediction + rate * innovation
        predicted.append(estimate)
    return rolling[..., 0].numpy(), torch.stack(predicted)[..., 0].numpy()


def score(data, label):
    obs = data[label + "_policy_input"]
    accel = data[label + "_trunk_specific_force"]
    truth = data[label + "_prestep_truth"][..., 0]
    if np.median(np.linalg.norm(accel, axis=-1)) < 5.:
        raise ValueError("The Native specific-force channel was not populated")
    rolling, inertial = fuse(obs, accel)
    valid = np.isfinite(truth)
    transitions = valid & (np.arange(len(truth))[:, None] < 200)
    scores = {}
    for name, mask in (("all", valid), ("first_four_seconds", transitions)):
        scores[name] = dict(samples=int(mask.sum()),
                            rolling_vx_rmse_m_s=float(np.sqrt(np.mean((rolling[mask]-truth[mask])**2))),
                            inertial_vx_rmse_m_s=float(np.sqrt(np.mean((inertial[mask]-truth[mask])**2))))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(args.trace) as data:
        results = {label: score(data, label) for label in (
            "high_reverse_brake", "left_curve_pose", "low_friction_brake")}
    payload = dict(execution_domain="VALIDATION_SIM", evidence_status="SUSPICIOUS",
                   actor_sha256=ACTOR_SHA, input_sha256=digest(args.trace),
                   method="causal body-frame acceleration prediction and rolling residual correction",
                   accel="Native model-defined trunk accelerometer, no hardware noise calibration", cases=results)
    with args.output.open("x") as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    for name, case in results.items():
        print(f"[VALIDATION_SIM] {name}: {case}")


if __name__ == "__main__":
    main()
