"""TRAINING_SIM: velocity progress, transition timing and replay boundaries."""

from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch

from mj_lab.flash_sac import TitaFlashSACEnv, make_native_env, runtime
from mj_lab.robots.tita.common import mdp
from mj_lab.robots.tita.roll_pitch_height.history_env import TitaHistoryEnvCfg, TitaHistoryEstimatorEnvCfg
from mj_lab.robots.tita.roll_pitch_height.history_velocity_progress_env import (
    SCHEMA, WEIGHTS, WIDTHS, TitaHistoryVelocityProgressEnvCfg, progress_rate,
)
from sim2sim_ros2_jazzy.adapter import HistoryObservation, ObsState


def test_progress_sign_and_scale():
    widths = torch.tensor(WIDTHS)
    for command in (torch.zeros(3), torch.tensor([.8, 0., -.8])):
        a, b = command + widths, command + 2 * widths
        torch.testing.assert_close(progress_rate(b, a, command, widths, .02), torch.full((3,), 15.))
        torch.testing.assert_close(progress_rate(a, b, command, widths, .02), torch.full((3,), -15.))
        torch.testing.assert_close(progress_rate(a, a, command, widths, .02), torch.zeros(3))
        torch.testing.assert_close(progress_rate(a, command-widths, command, widths, .02),
                                   torch.zeros(3), atol=1e-5, rtol=0)
        torch.testing.assert_close(progress_rate(a, a, command + .5, widths, .02), torch.zeros(3))


def test_task_configuration_scope():
    cfg = TitaHistoryVelocityProgressEnvCfg(4)
    phase1 = TitaHistoryEnvCfg(4)
    removed = {"history_hold_position", "history_hold_heading"}
    assert set(cfg.rewards) == set(phase1.rewards) - removed | {"progress_vx", "progress_vy", "progress_yaw"}
    assert all(cfg.rewards[name] == phase1.rewards[name] for name in set(phase1.rewards) - removed)
    assert cfg.events == phase1.events
    assert cfg.commands["base_pose"] == phase1.commands["base_pose"]
    assert cfg.episode_length_s == 40.
    for legacy in (phase1, TitaHistoryEstimatorEnvCfg(4)):
        assert removed <= legacy.rewards.keys()
        assert "heading_error" in legacy.observations["policy"].terms
    for group in cfg.observations.values():
        assert not {"heading_error", "wheel_position_error", "heading_drift_error"} & group.terms.keys()


def test_native_reward_timing_terminal_and_reset():
    cfg = TitaHistoryVelocityProgressEnvCfg(4, play=True)
    cfg.scripted_fraction = 0.
    cfg.episode_length_s = .08
    def terminate(env):
        ended = torch.zeros(4, dtype=torch.bool, device=env.device)
        ended[1] = env.common_step_counter == 1
        return ended
    cfg.terminations["base_contact"].func = terminate
    cfg.terminations["base_contact"].params = {}
    raw = make_native_env(cfg, device="cuda:0")
    env = TitaFlashSACEnv(raw)
    try:
        velocity = mdp.velocity(raw)
        velocity.time_left.fill_(100.)
        velocity.command[:] = velocity.target.new_tensor((.8, 0., -.6))
        velocity.target[:] = 0.
        raw.episode_length_buf[0] = 3
        old_command = velocity.command.clone()
        before = raw.body_speed()
        orig_compute = raw.reward_manager.compute
        terms = raw.reward_manager.active_terms
        progress_cols = [terms.index(f"progress_{axis}") for axis in ("vx", "vy", "yaw")]
        results = []
        def record(dt):
            reward = orig_compute(dt)
            results.append((raw.body_speed(), raw.reward_manager._step_reward[:, progress_cols].clone()))
            return reward
        action = before.new_full((4, 8), .23)
        with patch.object(raw.reward_manager, "compute", record):
            observation, terminal, _, terminated, timeout, _ = env.step(action)
            post, reward_per_s = results[0]
            expected = progress_rate(before, post, old_command, before.new_tensor(WIDTHS), .02)
            internal = expected * before.new_tensor(WEIGHTS)
            torch.testing.assert_close(reward_per_s * .02, internal * .02)
            assert not torch.equal(old_command[2:], velocity.command[2:])
            assert timeout.tolist() == [True, False, False, False]
            assert terminated.tolist() == [False, True, False, False]
            assert observation.shape == (4, 598)
            torch.testing.assert_close(terminal[:, 284:292], action)
            torch.testing.assert_close(observation[:2, 284:292], torch.zeros_like(action[:2]))
            torch.testing.assert_close(observation[2:], terminal[2:], atol=0, rtol=0)
            before = raw.body_speed()
            old_command = velocity.command.clone()
            env.step(action)
            post, reward_per_s = results[1]
            expected = progress_rate(before, post, old_command, before.new_tensor(WIDTHS), .02)
            torch.testing.assert_close(reward_per_s, expected * before.new_tensor(WEIGHTS))
        d = mdp.data(raw)
        gt = torch.cat((d.root_link_lin_vel_b[:, :2], d.root_link_ang_vel_b[:, 2:3]), -1)
        torch.testing.assert_close(raw.body_speed(), gt, atol=2e-6, rtol=2e-5)
        assert not hasattr(velocity, "heading_integral")
        assert not hasattr(env.history, "anchor_xy")
    finally:
        env.close()


def test_native_python_history():
    cfg = TitaHistoryVelocityProgressEnvCfg(1, play=True)
    cfg.scripted_fraction = 0.
    env = TitaFlashSACEnv(make_native_env(cfg, device="cuda:0"))
    try:
        raw = env.env
        d = mdp.data(raw)
        ids = env.history.joint_ids
        velocity = mdp.velocity(raw)
        pose = raw.command_manager.get_term("base_pose")
        joint_array = lambda x: x[0, ids].cpu().numpy()
        positive, negative = np.float32(env.action_gain_positive), np.float32(env.action_gain_negative)
        contract = dict(schema=SCHEMA, action_gain_positive=positive, action_gain_negative=negative)
        python = HistoryObservation(contract, joint_array(d.default_joint_pos), joint_array(d.default_joint_vel))
        for tick in range(44):
            reset = tick in (0, 25)
            if reset:
                python.reset()
            raw.episode_length_buf.fill_(tick if tick < 25 else tick - 25)
            velocity.command[0] = velocity.command.new_tensor((.8 if tick < 5 else 0., 0., 0.))
            pose.command[0] = pose.command.new_tensor((.016, -.022, .36))
            env.previous.fill_(0. if reset else (tick % 5 - 2) * .03)
            sensed = raw.observation_manager.compute(update_history=False)
            actor = env.history.observe(sensed, env.history.rows, env.previous, reset=reset)["policy"]
            previous = env.previous[0].cpu().numpy()
            applied = previous * np.where(previous >= 0, positive, negative)
            state = ObsState(joint_array(d.joint_pos), joint_array(d.joint_vel),
                             d.root_link_quat_w[0].cpu().numpy(), d.root_link_ang_vel_b[0].cpu().numpy(),
                             velocity.command[0].cpu().numpy(), applied, pose_command=pose.command[0].cpu().numpy())
            np.testing.assert_allclose(actor[0].cpu().numpy(), python.build(state, 0., .335),
                                       atol=1e-5, rtol=1e-6)
    finally:
        env.close()


def test_n_step_boundaries_and_recovery(tmp_path):
    runtime.setup_imports(False)
    from flash_rl.buffers.torch_buffer import TorchUniformBuffer
    def make_buffer():
        return TorchUniformBuffer(
            observation_space=gym.spaces.Box(-10., 10., shape=(3, 598), dtype=np.float32),
            action_space=gym.spaces.Box(-1., 1., shape=(3, 8), dtype=np.float32),
            n_step=3, gamma=.99, max_length=12, min_length=3, sample_batch_size=3, device_type="cpu")
    def transition(tick, reward):
        return dict(observation=torch.full((3, 598), float(tick)),
                    next_observation=torch.full((3, 598), float(tick + 1)),
                    action=torch.zeros((3, 8)), reward=torch.full((3,), reward),
                    truncated=torch.tensor([False, tick == 1, False]),
                    terminated=torch.tensor([tick == 0, False, False]))
    buffer = make_buffer()
    for tick in range(3):
        buffer.add(transition(tick, float(tick + 1)))
    batch = buffer.sample(np.arange(3))
    torch.testing.assert_close(batch["reward"], torch.tensor([1., 1.+.99*2., 1.+.99*2.+.99**2*3.]))
    torch.testing.assert_close(batch["discount"], torch.tensor([.99, .99**2, .99**3]))
    assert batch["terminated"].tolist() == [1., 0., 0.]
    assert batch["truncated"].tolist() == [0., 1., 0.]
    assert batch["next_observation"][:, 0].tolist() == [1., 2., 3.]
    path = str(tmp_path / "replay.pt")
    buffer.save(path)
    restored = make_buffer()
    restored.load(path)
    for tick in range(8, 11):
        restored.add(transition(tick, 0.))
    assert restored.sample(np.arange(3, 6))["observation"][:, 0].tolist() == [8., 8., 8.]
