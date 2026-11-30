"""VALIDATION_SIM. Paired 39-channel Oracle evaluation and export parity."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

import evaluate_posture_phase1 as phase1

ctrl = phase1.ctrl
DIAGNOSTIC = ("stop", "reverse_high", "curve_height", "curve_right_high", "combined",
              "sequence", "sequence_mirror")


def torch_policy(checkpoint):
    from train_posture_phase3 import phase1 as training
    training.train.runtime.setup_imports(False)
    from export import load_policy
    return load_policy(checkpoint, json.loads((checkpoint / "ddt.json").read_text()))


def onnx_batch(path, obs):
    runner = """
import io, sys
import numpy as np
import onnxruntime as ort
opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
session = ort.InferenceSession(sys.argv[1], sess_options=opts, providers=["CPUExecutionProvider"])
obs = np.load(io.BytesIO(sys.stdin.buffer.read()))
np.save(sys.stdout.buffer, np.concatenate([session.run(None, {"nn_input0": x[None]})[0] for x in obs]))
"""
    stream = io.BytesIO()
    np.save(stream, obs)
    python = Path.home() / "venvs/tita_wbc_jazzy/bin/python"
    result = subprocess.run([str(python), "-c", runner, str(path)], input=stream.getvalue(),
                            stdout=subprocess.PIPE, check=True)
    return np.load(io.BytesIO(result.stdout))


def preflight(out):
    import torch
    from train_posture_phase3 import expanded_actor
    from export import NativeActionPolicy

    parent = torch_policy(phase1.B0)
    actor = type(parent.actor)(len(parent.actor.encoder), 39, parent.actor.embedder.w.w.weight.shape[0], 8)
    actor.load_state_dict(expanded_actor(phase1.B0 / "actor.pt", "cpu"))
    extended = NativeActionPolicy(actor, {name: getattr(parent, name).tolist() for name in
                                        ("action_gain_negative", "action_gain_positive")}).eval()
    initial = ctrl.REPO / "docs/exp/2026-11-24/posture_height_followup/eval/B0"
    samples = []
    for name in DIAGNOSTIC:
        with np.load(initial / "sim100" / name / "policy.npz") as z:
            samples.append(z["obs"][::13])
    obs = torch.from_numpy(np.concatenate(samples))
    vx = torch.linspace(-1.5, 1.5, len(obs))[:, None]
    path = out / "initial_actor.onnx"
    torch.onnx.export(extended, torch.zeros(1, 39), str(path), input_names=["nn_input0"],
                      output_names=["nn_output"], opset_version=17, dynamo=False)
    max_diff = {}
    with torch.no_grad():
        baseline = parent(obs)
        for name, value in (("zero", torch.zeros_like(vx)), ("vx", vx)):
            batch = torch.cat((obs, value), dim=1)
            torch.testing.assert_close(extended(batch), baseline, atol=2e-6, rtol=0)
            exported = onnx_batch(path, batch.numpy())
            np.testing.assert_allclose(exported, baseline.numpy(), atol=1e-5, rtol=1e-4)
            max_diff[name] = float(np.max(np.abs(exported - baseline.numpy())))
    ctrl.output_json(out / "initial_parity.json", dict(execution_domain="DESKTOP_DRY_RUN", evidence_status="PASS",
        actor_sha256=ctrl.sha256(phase1.B0 / "actor.pt"), samples=len(obs), max_abs_action=max_diff))


def export(checkpoint):
    import torch

    cfg_path, _ = ctrl.verify_bundle(phase1.B0)
    cfg = json.loads(cfg_path.read_text())
    cfg["policy"]["path"] = str(cfg_path.parent / "policy.onnx")
    folder = checkpoint / "sim2sim/actor"
    folder.mkdir(parents=True, exist_ok=True)
    onnx_path = folder / "policy.onnx"
    config = folder / "config.json"
    policy = torch_policy(checkpoint)
    torch.onnx.export(policy, torch.zeros(1, 39), str(onnx_path), input_names=["nn_input0"],
                      output_names=["nn_output"], opset_version=17, dynamo=False)
    rng = torch.Generator().manual_seed(42)
    x = torch.randn(256, 39, generator=rng)
    with torch.no_grad():
        ref = policy(x).numpy()
    actual = onnx_batch(onnx_path, x.numpy())
    np.testing.assert_allclose(actual, ref, rtol=1e-4, atol=1e-5)
    ctrl.output_json(config, cfg)
    ctrl.output_json(folder / "manifest.json", dict(execution_domain="VALIDATION_SIM", evidence_status="PASS",
        checkpoint_sha256=ctrl.sha256(checkpoint/"actor.pt"), config_sha256=ctrl.sha256(config),
        onnx_sha256=ctrl.sha256(onnx_path), warmup_actor_sha256=ctrl.sha256(phase1.B0/"actor.pt"),
        inference_input=39, adapter_required=True, simulation_only=True, max_abs_action=float(np.max(np.abs(actual-ref)))))


def simulate(job):
    folder, ckpt, name, variant, mode = job
    import onnxruntime as ort
    sys.path.insert(0, str(ctrl.PACKAGE))
    from sim2sim_ros2_jazzy.adapter import quat_wxyz_to_rotmat

    manifest = folder / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        assert (saved["checkpoint_sha256"], saved["variant"], saved["extension"]) == (
            ctrl.sha256(ckpt/"actor.pt"), variant, mode)
        return
    os.environ["ROS_DOMAIN_ID"] = str(10+os.getpid()%80)
    prepare_base = ctrl.prepare_node
    captured = []

    def prepare(node):
        prepare_base(node)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        node.policy = ort.InferenceSession(str(ckpt / "sim2sim/actor/policy.onnx"),
            sess_options=options, providers=["CPUExecutionProvider"])
        build = node.obs_builder.build
        data = node.env.data

        def extended(state):
            reading = float((quat_wxyz_to_rotmat(data.qpos[3:7]).T @ data.qvel[:3])[0])
            # qvel free joint linear component uses the world frame and base origin.
            captured.append(reading)
            return np.append(build(state), np.float32(reading if mode == "vx" else 0.)).astype(np.float32)

        node.obs_builder.build = extended

    with patch.object(ctrl, "CKPT", ckpt), patch.object(ctrl, "scenarios", return_value=phase1.case_sets()[0]),             patch.object(ctrl, "prepare_node", prepare):
        ctrl.sim_run(folder, name, variant, None, 42, False)
    with np.load(folder/"policy.npz") as z, np.load(folder/"physics.npz") as physics:
        obs, time = z["obs"], z["t_infer_sim"]
        assert obs.shape == (len(time), 39)
        np.testing.assert_array_equal(obs[:, 38], np.asarray(captured[:len(time)], dtype=np.float32) if mode == "vx" else 0)
        first = np.unique(physics["policy_tick"], return_index=True)[1][:len(time)]
        qpos, qvel = physics["qpos_pre"][first], physics["qvel_pre"][first]
        x_world = np.stack([quat_wxyz_to_rotmat(q[3:7])[:, 0] for q in qpos])
        reference = (x_world * qvel[:, :3]).sum(axis=1)
        np.testing.assert_allclose(captured[:len(time)], reference, atol=1e-8, rtol=0)
        np.testing.assert_allclose(time, physics["t_pre"][first], atol=1e-9, rtol=0)
        np.savez_compressed(folder / "oracle_timing.npz", t_pre=time, vx_body_pre=captured[:len(time)], channel=obs[:, 38])
    saved = json.loads(manifest.read_text())
    ctrl.output_json(manifest, dict(saved, extension=mode, simulation_only=True))


def native(out, checkpoint, initial, mode):
    from evaluate_native_posture_followup import evaluate
    import train_posture_phase3 as training

    sample = []
    ground_truth = []
    term = training.observation

    def observe(env, mode):
        value = term(env, mode)
        sample.append(value.cpu().numpy().copy())
        ground_truth.append(training.phase1.mdp.data(env).root_link_lin_vel_b[:, 0].cpu().numpy().copy())
        return value

    with patch.object(training, "MASK_VX", mode == "masked"), patch.object(training, "observation", observe):
        evaluate(out, checkpoint, initial)
    with np.load(out / "draws.npz") as z:
        draws = dict(z)
    first = draws["first_obs"]
    assert first.shape[1] == 39 and len(sample) > 0
    observed = np.stack(sample)[:, :, 0]
    actual = np.stack(ground_truth)
    np.testing.assert_array_equal(observed, actual if mode == "vx" else 0)
    np.savez_compressed(out / "oracle_observation_calls.npz", channel=observed, vx_body=actual, first_obs=first)
    draws["first_obs"] = first[:, :38]
    np.savez_compressed(out / "draws.npz", **draws)
    manifest = out / "manifest.json"
    ctrl.output_json(manifest, dict(json.loads(manifest.read_text()), extension=mode, simulation_only=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("preflight", "export", "native", "sim"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--mode", choices=("zero", "vx", "masked"), default="vx")
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.task == "preflight":
        torch_policy(phase1.B0)  # Initialize the existing export module.
        preflight(args.path)
    elif args.task == "export":
        export(args.path)
    elif args.task == "native":
        native(args.path, args.checkpoint, ctrl.REPO / "docs/exp/2026-11-24/posture_height_followup/eval/B0/sim100", args.mode)
    else:
        cases = DIAGNOSTIC if args.diagnostic else phase1.case_sets()[1]["screen"]
        jobs = [(args.path/domain/name, args.checkpoint, name, variant, args.mode)
                for domain, variant in (("sim100","baseline"), ("sim1","impratio=1")) for name in cases]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(simulate, jobs))


if __name__ == "__main__":
    main()
