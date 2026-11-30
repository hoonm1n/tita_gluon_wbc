"""VALIDATION_SIM / TRAINING_SIM. Nominal 85k stop regression suite."""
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

import evaluate_posture_phase3 as phase3
from evaluate_posture_phase1 import B0, case_sets
from velocity_prioritized_stop import StopState, estimate_velocity

ctrl = phase3.ctrl
BRAKE = {'forward_stop': (.8, 0), 'reverse_stop': (-.8, 0),
         'left_curve_stop': (.8, .8), 'right_curve_stop': (.8, -.8)}
CHECKS = ('stop', 'sequence', 'sequence_mirror', *BRAKE, 'reverse_high',
          'curve_height', 'curve_right_high', 'combined')


def cases():
    definitions, suites = case_sets()
    for name, motion in BRAKE.items():
        definitions[name] = [ctrl.segment(10, motion), ctrl.segment(50)]
    return definitions, {**suites, 'screen': [*suites['screen'], *BRAKE]}


def onnx_batch(path, inputs):
    runner = """
import io
import sys
import numpy as np
import onnxruntime as ort
opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
session = ort.InferenceSession(sys.argv[1], sess_options=opts, providers=["CPUExecutionProvider"])
sample = np.load(io.BytesIO(sys.stdin.buffer.read()))
result = np.concatenate([session.run(None, {"nn_input0": x[None]})[0] for x in sample])
out = io.BytesIO()
np.save(out, result)
sys.stdout.buffer.write(out.getvalue())
"""
    stream = io.BytesIO()
    np.save(stream, inputs)
    validation_python = Path.home()/'venvs/tita_wbc_jazzy/bin/python'
    result = subprocess.run([str(validation_python), '-c', runner, str(path)], input=stream.getvalue(),
                            stdout=subprocess.PIPE, check=True)
    return np.load(io.BytesIO(result.stdout))


def export(checkpoint):
    import torch

    cfg_path, _ = ctrl.verify_bundle(B0)
    cfg = json.loads(cfg_path.read_text())
    cfg['policy']['path'] = str(cfg_path.parent / 'policy.onnx')
    folder = checkpoint / 'sim2sim/actor'
    folder.mkdir(parents=True, exist_ok=False)
    policy = phase3.torch_policy(checkpoint)
    onnx = folder / 'policy.onnx'
    torch.onnx.export(policy, torch.zeros(1, 40), str(onnx), input_names=['nn_input0'],
                      output_names=['nn_output'], opset_version=17, dynamo=False)
    rng = torch.Generator().manual_seed(42)
    sample = torch.randn(256, 40, generator=rng)
    with torch.inference_mode():
        expected = policy(sample).numpy()
    actual = onnx_batch(onnx, sample.numpy())
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    config = folder/'config.json'
    ctrl.output_json(config, cfg)
    ctrl.output_json(folder/'manifest.json', dict(checkpoint_sha256=ctrl.sha256(checkpoint/'actor.pt'),
                     onnx_sha256=ctrl.sha256(onnx), config_sha256=ctrl.sha256(config),
                     max_abs_action=float(np.abs(expected-actual).max()), evidence_status='PASS',
                     execution_domain='VALIDATION_SIM', inference_input=40, simulation_only=True))


def simulate(job):
    return run_sim(*job)


def run_sim(folder, checkpoint, name, variant, changed, definitions=None, drive=None):
    import onnxruntime as ort

    sys.path.insert(0, str(ctrl.PACKAGE))
    from sim2sim_ros2_jazzy.adapter import quat_wxyz_to_rotmat
    prepare_base = ctrl.prepare_node
    os.environ['ROS_DOMAIN_ID'] = str(10+os.getpid()%80)
    samples = []

    def prepare(node):
        prepare_base(node)
        if checkpoint == B0:
            return
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        node.policy = ort.InferenceSession(str(checkpoint/'sim2sim/actor/policy.onnx'),
            sess_options=options, providers=['CPUExecutionProvider'])
        build = node.obs_builder.build
        stop = StopState(np, np.zeros(1, dtype=np.float32))
        dt = node.env.control_dt

        def adapted(state):
            obs = build(state)
            if not changed:
                return np.r_[obs, np.zeros(2, np.float32)]
            rotation = quat_wxyz_to_rotmat(state.base_quat_wxyz)
            gyro = state.base_ang_vel.copy()
            gyro[2] -= node.obs_builder.gyro_bias
            estimate, confidence = estimate_velocity(np, state.joint_pos[None], state.joint_vel[None],
                -rotation[2:3], gyro[None], np.array([.0925]))
            stop.advance(node.requested_command[None], estimate, gyro[2:3], confidence, dt,
                         np.zeros((1,2)), np.zeros(1))
            near, yaw, mode, extra = (v[0] for v in stop.channels())
            obs[33:35] = near, yaw
            samples.append((float(estimate[0,0]), float(confidence[0]), mode, float(stop.distance[0])))
            return np.r_[obs, np.array([mode, extra], np.float32)]

        node.obs_builder.build = adapted

    with (
        patch.object(ctrl, 'CKPT', checkpoint),
        patch.object(ctrl, 'scenarios', return_value=definitions or cases()[0]),
        patch.object(ctrl, 'drive', drive or ctrl.drive),
        patch.object(ctrl, 'prepare_node', prepare),
    ):
        ctrl.sim_run(folder, name, variant, None, 42, False)
    if samples:
        np.savez_compressed(folder/'stop_estimator.npz', samples=samples,
                            fields=('estimated_vx', 'wheel_consistency', 'mode', 'distance_m'))


def native(out, checkpoint, initial):
    import evaluate_native_posture_followup as follow
    import native_posture_phase1 as old

    with patch.object(old, 'case_sets', cases):
        follow.evaluate(out, checkpoint, initial)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('export', 'sim', 'native'))
    parser.add_argument('--checkpoint', type=Path, default=B0)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--initial', type=Path)
    parser.add_argument('--fixed-observation', action='store_true')
    parser.add_argument('--subset', choices=('all','checks','brake'), default='all')
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    if args.task == 'export':
        export(checkpoint)
    elif args.task == 'native':
        native(args.output, checkpoint, args.initial)
    else:
        selected = {'all': cases()[1]['screen'], 'checks': CHECKS, 'brake': BRAKE}[args.subset]
        jobs = [(args.output/domain/name, checkpoint, name, variant, args.fixed_observation)
                for domain, variant in (('sim100', 'baseline'), ('sim1', 'impratio=1'))
                for name in selected if not (args.output/domain/name/'manifest.json').exists()]
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(simulate, jobs))


if __name__ == '__main__':
    main()
