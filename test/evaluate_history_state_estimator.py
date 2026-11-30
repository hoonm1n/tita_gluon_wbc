"""VALIDATION_SIM: score Phase 2 estimator outputs independently of policy tracking."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mj_lab.flash_sac import runtime


def metrics(error):
    if len(error) == 0:
        return None
    return {
        "samples": len(error),
        "rmse": np.sqrt(np.mean(error ** 2, axis=0)).tolist(),
        "bias": error.mean(axis=0).tolist(),
        "p95_absolute": np.quantile(np.abs(error), .95, axis=0).tolist(),
    }


def score_trace(path, actor, scale):
    with np.load(path) as trace:
        # The policy input is pre-action. The previous interval ended at this sensor time.
        np.testing.assert_allclose(trace["t_infer_sim"][1:], trace["t_post"][:-1], atol=1e-6)
        truth = trace["body_gt"][:-1, [0, 1, 2, 9]]
        observation = torch.from_numpy(trace["obs"][1:]).float()
        motion = trace["requested"][:, :3]
        neutral = (motion[1:] == 0).all(axis=1)
        braking = np.zeros(len(truth), dtype=bool)
        switches = np.flatnonzero(neutral & np.any(motion[:-1] != 0, axis=1))
        for tick in switches:
            braking[tick:tick + 75] = neutral[tick:tick + 75]
    with torch.inference_mode():
        _, auxiliary = actor.training_inputs(observation, training=True)
    predictions = auxiliary["state_estimate"].numpy() * scale + np.array([0., 0., 0., .335])
    error = predictions - truth
    return {
        "all": metrics(error),
        "moving_request": metrics(error[~neutral]),
        "braking": metrics(error[braking]),
        "stationary_request": metrics(error[neutral & ~braking]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("traces", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    runtime.setup_imports(False)
    from export import load_policy
    from flash_rl.agents.flashSAC.network import TITA_ESTIMATOR_ARCH, TITA_STATE_SCALES

    meta = json.loads((args.checkpoint / "ddt.json").read_text())
    if meta["agent"].get("actor_arch") != TITA_ESTIMATOR_ARCH:
        parser.error("Expected a Phase 2 history estimator checkpoint")
    if runtime.sha256(args.checkpoint / "actor.pt") != meta["actor_sha256"]:
        raise ValueError("Actor SHA-256 differs")
    actor = load_policy(args.checkpoint, meta).actor
    scale = np.asarray(TITA_STATE_SCALES)
    results = {}
    for path in sorted(args.traces.rglob("policy.npz")):
        manifest = json.loads((path.parent / "manifest.json").read_text())
        if manifest["checkpoint_sha256"] != meta["actor_sha256"]:
            raise ValueError(f"Trace uses a different checkpoint: {path.parent}")
        results[str(path.parent.relative_to(args.traces))] = score_trace(path, actor, scale)
    if not results:
        raise ValueError("No policy traces found")
    args.output.write_text(json.dumps({
        "execution_domain": "VALIDATION_SIM",
        "checkpoint_sha256": meta["actor_sha256"],
        "axes": ["body_vx_m_s", "body_vy_m_s", "body_vz_m_s", "base_height_m"],
        "results": results,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
