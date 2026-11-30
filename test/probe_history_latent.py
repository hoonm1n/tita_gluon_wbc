"""VALIDATION_SIM: recover synchronized physical states from held-out policy traces."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mj_lab.flash_sac import runtime


def load_traces(root, names, encoder):
    observations, latents, labels, groups = [], [], [], []
    for name in names:
        folder = root / name
        if not json.loads((folder / "absolute_scores.json").read_text())["safety"]:
            continue
        with np.load(folder / "policy.npz") as trace:
            # Observation k precedes action k. The previous interval's end is its GT label.
            np.testing.assert_allclose(trace["t_infer_sim"][1:], trace["t_post"][:-1], atol=1e-6)
            ticks = np.arange(20, len(trace["obs"]), 5)
            obs = trace["obs"][ticks]
            truth = trace["body_gt"][ticks - 1][:, [0, 1, 2, 9]]
        with torch.inference_mode():
            latent = encoder(torch.from_numpy(obs).float()[:, :297]).numpy()
        observations.append(obs)
        latents.append(latent)
        labels.append(truth)
        groups.append(np.full(len(obs), name))
    return tuple(np.concatenate(items) for items in (observations, latents, labels, groups))


def ridge(train, targets, test):
    center = train.mean(axis=0)
    scale = train.std(axis=0).clip(min=1e-5)
    x = (train - center) / scale
    y0 = targets.mean(axis=0)
    weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * len(x) * .001,
                              x.T @ (targets - y0))
    return (test - center) / scale @ weights + y0


def features(observations, latents):
    current = observations[:, -35:]
    proprioception = observations[:, :297].reshape(-1, 9, 33)[:, :, :28]
    return {
        "current": current,
        "raw_history": observations,
        "proprioceptive_history": proprioception.reshape(len(observations), -1),
        "latent": latents,
        "current_and_latent": np.concatenate((current, latents), axis=-1),
        "current_proprioception_and_latent": np.concatenate((proprioception[:, -1], latents), axis=-1),
    }


def evaluate(source, target, families):
    x, z, y, groups = source
    other_x, other_z, other_y, other_groups = target
    subset_results = {}
    for name, cases in families.items():
        keep = ~np.isin(groups, cases)
        selected = np.isin(other_groups, cases)
        if not selected.any():
            continue
        train = features(x[keep], z[keep])
        test = features(other_x[selected], other_z[selected])
        values = {}
        for feature, matrix in train.items():
            error = ridge(matrix, y[keep], test[feature]) - other_y[selected]
            values[feature] = np.sqrt(np.mean(error ** 2, axis=0)).tolist()
        subset_results[name] = {"samples": int(selected.sum()), "rmse": values}
    return subset_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("sim2sim", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    runtime.setup_imports(False)
    from export import load_policy

    meta = json.loads((args.checkpoint / "ddt.json").read_text())
    assert runtime.sha256(args.checkpoint / "actor.pt") == meta["actor_sha256"]
    policy = load_policy(args.checkpoint, meta)
    families = {
        "stationary": ["stop", "stop_roll", "stop_pitch", "stop_low", "height_up", "pose_joint", "pose_step_stop"],
        "straight": ["forward_nominal", "reverse_nominal", "forward_high", "reverse_high", "forward_12", "forward_14"],
        "rotation": ["turn_left", "right_nominal", "left_high", "right_high"],
        "curves": ["curve", "curve_right_nominal", "curve_height", "curve_right_high", "combined",
                   "reverse_left", "reverse_right", "pose_step_drive"],
        "transitions": ["sequence", "sequence_mirror", "forward_stop", "reverse_stop", "left_turn_stop",
                        "right_turn_stop", "left_curve_stop", "right_curve_stop"],
    }
    names = [name for cases in families.values() for name in cases]
    data = {domain: load_traces(args.sim2sim / domain, names, policy.actor.temporal_encoder)
            for domain in ("sim1", "sim100")}
    results = {f"{source}_to_{target}": evaluate(data[source], data[target], families)
               for source in data for target in data}
    args.output.write_text(json.dumps({
        "execution_domain": "VALIDATION_SIM",
        "actor_sha256": meta["actor_sha256"],
        "axes": ["body_vx_m_s", "body_vy_m_s", "body_vz_m_s", "base_height_m"],
        "held_out_case_families": families,
        "sample_hz": 10,
        "ridge_penalty_per_sample": .001,
        "results": results,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
