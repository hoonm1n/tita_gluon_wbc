"""DESKTOP_DRY_RUN / TRAINING_SIM: history deployment and replay contracts."""

from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
import pytest
import torch

from mj_lab.flash_sac import TitaFlashSACEnv, runtime
from mj_lab.robots.tita.roll_pitch_height.history_env import TitaHistoryEnvCfg
from sim2sim_ros2_jazzy.adapter import HistoryObservation, ObsState


@pytest.mark.parametrize("hold", [True, False])
def test_python_cpp_history_parity(tmp_path, hold):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "history"
    subprocess.run(["g++", "-std=c++17", "-O2", "-I",
                    str(root / "sim2real/tita_ws/src/tita_controller/include"),
                    str(root / "test/history_observation_fixture.cpp"), "-o", str(output)], check=True)
    q0 = np.float32([0., .8, -1.5, 0.] * 2)
    gain = np.float32([2.8, 2., 2.8, 6.] * 2)
    builder = HistoryObservation(dict(schema="tita_history_v1" if hold else "tita_history_velocity_progress_v1",
                                     action_gain_positive=gain, action_gain_negative=gain),
                                 q0, np.zeros(8, dtype=np.float32))
    trace, expected = [], []
    rng = np.random.default_rng(42)
    for tick in range(320):
        reset = tick in (0, 178)
        if reset:
            builder.reset()
        q = q0.copy()
        q[[3, 7]] = (np.clip(tick, 15, 55) - 15) * .15 + max(0, tick - 100) * .004
        q[[1, 6]] += .015 * np.sin(tick / 27)
        dq = rng.normal(size=8).astype(np.float32)
        pitch = .085 * np.sin(tick / 41)
        quat = np.float32([np.cos(pitch/2), 0., np.sin(pitch/2), 0.])
        gyro = np.float32([.013, .021, .004 if tick > 57 else .21])
        command = np.float32([.8 if 15 <= tick <= 55 or 179 <= tick <= 235 else 0., 0., 0.])
        previous = np.zeros(8) if reset else rng.uniform(-1., 1., size=8) * gain
        pose = np.float32([0., pitch, .35])
        obs_state = ObsState(q, dq, quat, gyro, command, previous, pose_command=pose)
        expected.append(builder.build(obs_state, 0., .335))
        trace.append(" ".join(map(str, [int(reset), *q, *dq, *quat, *gyro, *command, *previous, *pose])))
    args = [str(output)] if hold else [str(output), "--velocity-progress"]
    result = subprocess.run(args, input="\n".join(trace), text=True, stdout=subprocess.PIPE, check=True)
    actual = np.fromstring(result.stdout, sep=" ").reshape(-1, 299 if hold else 297)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-6)
    if hold:
        assert np.max(np.abs(actual[110:178, 297])) > 1e-3
        assert actual[178, 297] == 0.


def test_native_terminal_and_partial_reset():
    from mjlab.envs import ManagerBasedRlEnv
    cfg = TitaHistoryEnvCfg(4)
    cfg.episode_length_s = .08
    cfg.scripted_fraction = 0.
    env = TitaFlashSACEnv(ManagerBasedRlEnv(cfg, device="cuda:0"))
    try:
        obs = env.reset()
        assert obs.shape == (4, 608)
        sensed = env.env.observation_manager.compute(update_history=False)
        original = env.history.observe(sensed, env.history.rows, env.previous, reset=True)
        with patch.object(env.history, "anchor_error", return_value=(
                torch.ones((4, 2), device=env.device), torch.ones(4, device=env.device))):
            changed = env.history.observe(sensed, env.history.rows, env.previous, reset=True)
        torch.testing.assert_close(original["policy"], changed["policy"], rtol=0, atol=0)
        assert not torch.equal(original["critic"], changed["critic"])
        env.env.episode_length_buf[0] = 3
        action = torch.full((4, 8), .23, device=env.device)
        obs, terminal, _, term, trunc, _ = env.step(action)
        assert trunc.tolist() == [True, False, False, False]
        assert not term.any()
        torch.testing.assert_close(terminal[:, 284:292], action)
        torch.testing.assert_close(obs[0, 284:292], torch.zeros_like(action[0]))
        torch.testing.assert_close(obs[1:], terminal[1:], rtol=0, atol=0)
        torch.testing.assert_close(obs[:, :299], obs[:, 299:598], rtol=0, atol=0)
    finally:
        env.close()


def test_history_actor_encoder_receives_gradient():
    runtime.setup_imports(False)
    from flash_rl.agents.flashSAC.network import make_actor
    actor = make_actor("tita_history_v1", 2, 299, 256, 8)
    samples = torch.randn(16, 299)
    mean, _ = actor.get_mean_and_std(samples, training=False)
    mean.square().mean().backward()
    assert actor.temporal_encoder[0].weight.grad.abs().sum() > 0


def test_history_estimator_gradient_paths():
    runtime.setup_imports(False)
    from flash_rl.agents.flashSAC.network import TITA_ESTIMATOR_ARCH, make_actor

    actor = make_actor(TITA_ESTIMATOR_ARCH, 2, 299, 256, 8)
    samples = torch.randn(16, 299)
    mean, _ = actor.get_mean_and_std(samples, training=False)
    mean.square().mean().backward()
    assert actor.temporal_encoder[0].weight.grad.abs().sum() > 0
    assert actor.estimator[-1].weight.grad is None
    actor.zero_grad(set_to_none=True)
    features, auxiliary = actor.training_inputs(samples, training=True)
    assert features.shape == (16, 167)
    assert auxiliary["state_estimate"].shape == (16, 4)
    torch.testing.assert_close(features[:, -4:], auxiliary["state_estimate"])
    auxiliary["state_estimate"].square().mean().backward()
    assert actor.temporal_encoder[0].weight.grad.abs().sum() > 0
    assert actor.proprioception[0].weight.grad.abs().sum() > 0
    assert actor.estimator[-1].weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in actor.predictor.parameters())


def test_native_and_python_frame_conventions():
    from mjlab.envs import ManagerBasedRlEnv
    from mj_lab.robots.tita.common import mdp
    cfg = TitaHistoryEnvCfg(1, play=True)
    cfg.scripted_fraction = 0.
    env = TitaFlashSACEnv(ManagerBasedRlEnv(cfg, device="cuda:0"))
    try:
        raw = env.env
        d = mdp.data(raw)
        ids = env.history.joint_ids
        vel = raw.command_manager.get_term("base_velocity")
        pose = raw.command_manager.get_term("base_pose")
        q0 = d.default_joint_pos[0, ids].cpu().numpy()
        dq0 = d.default_joint_vel[0, ids].cpu().numpy()
        positive = np.float32(env.action_gain_positive)
        negative = np.float32(env.action_gain_negative)
        python = HistoryObservation(dict(action_gain_positive=positive, action_gain_negative=negative), q0, dq0)
        vel.gyro_bias.zero_()
        vel.radius_scale.fill_(1.)
        for tick in range(42):
            raw.episode_length_buf.fill_(tick)
            vel.command[0] = vel.command.new_tensor((.8 if tick < 5 else 0., 0., 0.))
            pose.command[0] = pose.command.new_tensor((.016, -.022, .36))
            env.previous.fill_((tick % 5 - 2) * .03 if tick else 0.)
            sensed = raw.observation_manager.compute(update_history=False)
            actor = env.history.observe(sensed, env.history.rows, env.previous, reset=tick == 0)["policy"]
            previous = env.previous[0].cpu().numpy()
            applied = previous * np.where(previous >= 0, positive, negative)
            state = ObsState(d.joint_pos[0, ids].cpu().numpy(), d.joint_vel[0, ids].cpu().numpy(),
                             d.root_link_quat_w[0].cpu().numpy(), d.root_link_ang_vel_b[0].cpu().numpy(),
                             vel.command[0].cpu().numpy(), applied, pose_command=pose.command[0].cpu().numpy())
            np.testing.assert_allclose(actor[0].cpu().numpy(), python.build(state, 0., .335),
                                       atol=1e-5, rtol=1e-6)
    finally:
        env.close()


def test_n_step_timeout_uses_terminal_history():
    import gymnasium as gym
    runtime.setup_imports(False)
    from flash_rl.buffers.torch_buffer import TorchUniformBuffer
    buf = TorchUniformBuffer(
        observation_space=gym.spaces.Box(-10., 10., shape=(2, 608), dtype=np.float32),
        action_space=gym.spaces.Box(-1., 1., shape=(2, 8), dtype=np.float32),
        n_step=3, gamma=.99, max_length=6, min_length=2, sample_batch_size=2, device_type="cpu")
    for tick in range(3):
        buf.add(dict(observation=torch.full((2, 608), float(tick)),
                     next_observation=torch.full((2, 608), float(tick + 1)),
                     action=torch.zeros((2, 8)), reward=torch.ones(2),
                     truncated=torch.tensor([tick == 1, False]), terminated=torch.zeros(2, dtype=torch.bool)))
    batch = buf.sample(np.array([0, 1]))
    torch.testing.assert_close(batch["next_observation"][:, 284], torch.tensor([2., 3.]))
    torch.testing.assert_close(batch["discount"], torch.tensor([.99**2, .99**3]))
    assert batch["truncated"].tolist() == [1., 0.]
    assert not batch["terminated"].any()
