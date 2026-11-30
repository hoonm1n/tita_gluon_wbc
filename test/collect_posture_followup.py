"""TRAINING_SIM. Collect complete reward streams and deterministic transition samples."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import train_posture_phase1 as phase1


def collect(folder, checkpoint, seed, fixed_reverse=False):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.utils.lab_api.math import euler_xyz_from_quat

    import pickle

    phase1.train.runtime.setup_imports(False)
    from export import load_policy

    runtime = phase1.train.runtime
    checkpoint, meta = runtime.read_checkpoint(checkpoint, task="flat_roll_pitch_height")
    for name, expected in meta["training_source_sha256"].items():
        assert phase1.digest(phase1.SOURCE / name) == expected
    with (checkpoint / "env.pkl").open("rb") as stream:
        cfg = pickle.load(stream)
    cfg.scene.num_envs, cfg.seed = 256, seed
    folder.mkdir(parents=True, exist_ok=False)
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        actor = load_policy(checkpoint, meta).cuda()
        robot = env.scene["robot"]
        data = robot.data
        velocity = env.command_manager.get_term("base_velocity")
        pose = env.command_manager.get_term("base_pose")
        reward_manager = env.reward_manager
        reward_compute = reward_manager.compute
        sample = slice(0, 16)
        columns = {}

        def record(**fields):
            for name, value in fields.items():
                columns.setdefault(name, []).append(value.detach().cpu().numpy().copy())

        def capture(*, dt):
            reward = reward_compute(dt=dt)
            height = data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
            error = height - pose.command[:, 2]
            upright = phase1.mdp.upright(env)
            terms = reward_manager._step_reward
            torch.testing.assert_close(terms.sum(1) * dt, reward, atol=5e-6, rtol=0)
            original_height = terms[:, reward_manager.active_terms.index("base_height_l2")]
            torch.testing.assert_close(cfg.rewards["base_height_l2"].weight * upright * error.square(),
                                       original_height, atol=1e-6, rtol=1e-5)
            roll, pitch, yaw = euler_xyz_from_quat(data.root_link_quat_w)
            record(reward=reward, terms=terms, height_error=error, upright=upright,
                   pose_applied=pose.command, pose_requested=pose.target, velocity_applied=velocity.command,
                   velocity_requested=velocity.target, elapsed_ticks=env.episode_length_buf,
                   root_position=(data.root_link_pos_w - env.scene.env_origins)[sample],
                   rpy=torch.stack((roll, pitch, yaw), dim=1)[sample],
                   body_velocity=data.root_link_lin_vel_b[sample], body_omega=data.root_link_ang_vel_b[sample],
                   joint_position=data.joint_pos[sample], joint_velocity=data.joint_vel[sample],
                   applied_joint_effort=data.qfrc_actuator[sample],
                   feet=phase1.mdp.contacts(env, "feet", history=False)[sample],
                   knees=phase1.mdp.contacts(env, "knees")[sample],
                   anchor=(velocity.position_anchor - env.scene.env_origins)[sample],
                   latch=velocity.position_latched[sample], wheel_error=velocity.wheel_error[sample],
                   heading_integral=velocity.heading_integral[sample])
            return reward

        with torch.no_grad(), patch.object(reward_manager, "compute", capture):
            obs, _ = env.reset()
            for _ in range(1000):
                if fixed_reverse:
                    velocity.target[:] = velocity.command.new_tensor([-.8, 0, 0])
                    velocity.command[:] = velocity.target
                    pose.target[:] = pose.command.new_tensor([0, 0, .335])
                    velocity.time_left.fill_(1e9)
                    pose.time_left.fill_(1e9)
                    obs["policy"][:, 6:9] = velocity.command * velocity.command.new_tensor([2, 2, .25])
                action = actor.actor.get_mean_and_std(obs["policy"], training=False)[0].tanh()
                applied = action * torch.where(action >= 0, actor.action_gain_positive, actor.action_gain_negative)
                record(actor_obs=obs["policy"][sample], critic_obs=obs["critic"][sample],
                       action=action[sample], applied_action=applied[sample])
                next_obs, _, term, trunc, _ = env.step(applied)
                record(terminated=term, truncated=trunc, actor_next=next_obs["policy"][sample],
                       critic_next=next_obs["critic"][sample])
                ids = (term | trunc).nonzero().flatten()
                if len(ids):
                    obs = {key: value.clone() for key, value in next_obs.items()}
                    reset_obs, _ = env.reset(env_ids=ids)
                    for key, value in obs.items():
                        value[ids] = reset_obs[key][ids]
                else:
                    obs = next_obs

        np.savez_compressed(folder / "transitions.npz", **{name: np.stack(value) for name, value in columns.items()})
        phase1.write(folder / "manifest.json", dict(execution_domain="TRAINING_SIM", evidence_status="PASS",
                     checkpoint=str(checkpoint), actor_sha256=meta["actor_sha256"], seed=seed,
                     environments=256, ticks=1000, sample_environments=list(range(16)),
                     fixed_reverse=fixed_reverse, terms=reward_manager.active_terms,
                     dt=env.step_dt, gamma=.99, height_weight=cfg.rewards["base_height_l2"].weight))
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--fixed-reverse", action="store_true")
    args = parser.parse_args()
    collect(args.folder, args.checkpoint, args.seed, args.fixed_reverse)
