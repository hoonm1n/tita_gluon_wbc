"""TRAINING_SIM. Reuse the Native command batch and record per-substep effort and contacts."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import native_posture_phase1 as native
from mj_lab.robots.tita.common import mdp


def evaluate(folder, checkpoint, initial):
    import mjlab.envs

    make_env = mjlab.envs.ManagerBasedRlEnv
    samples = {}

    def record(**fields):
        for name, value in fields.items():
            samples.setdefault(name, []).append(native.array(value))

    with torch.inference_mode():
        def capture_env(cfg, **kwargs):
            env = make_env(cfg, **kwargs)
            robot = env.scene["robot"]
            data = robot.data
            sim_step = env.sim.step
            limits = torch.zeros_like(data.joint_pos)
            kp, kd = torch.zeros_like(limits), torch.zeros_like(limits)
            for actuator in robot.actuators:
                assert actuator._delay_buffer is None, "Nominal preclip reconstruction requires no delay"
                kp[:, actuator.target_ids] = actuator.stiffness
                kd[:, actuator.target_ids] = actuator.damping
                limits[:, actuator.target_ids] = actuator.force_limit
            assert (limits > 0).all()

            def step():
                raw = (kp * (data.joint_pos_target - data.joint_pos)
                       + kd * (data.joint_vel_target - data.joint_vel) + data.joint_effort_target)
                sim_step()
                eff = data.qfrc_actuator
                torch.testing.assert_close(eff, raw.clamp(-limits, limits), atol=1e-4, rtol=1e-5)
                record(torque=eff, saturated=(raw.abs() > limits + 1e-7))

            substep_metrics = env.metrics_manager.compute_substep

            def metrics():
                substep_metrics()
                record(joint_position=data.joint_pos, joint_velocity=data.joint_vel,
                       base=mdp.contacts(env, "base", history=False).amax(dim=1),
                       knee=mdp.contacts(env, "knees", history=False).amax(dim=1))

            env.sim.step = step
            env.metrics_manager.compute_substep = metrics
            return env

        with patch.object(mjlab.envs, "ManagerBasedRlEnv", capture_env):
            native.evaluate(folder, checkpoint, "screen", initial)
    with np.load(folder / "draws.npz") as data:
        joint_names = data["joint_names"]
    np.savez_compressed(folder / "actuation.npz", joint_names=joint_names,
                        **{name: np.stack(rows) for name, rows in samples.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("initial", type=Path)
    args = parser.parse_args()
    evaluate(args.folder, args.checkpoint, args.initial)
