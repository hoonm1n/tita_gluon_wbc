"""TRAINING_SIM / DESKTOP_DRY_RUN: independent clocks and learner budget."""

from types import SimpleNamespace

import pytest
import torch

from mj_lab.flash_sac import TitaFlashSACEnv, make_native_env, runtime
from mj_lab.robots.tita.roll_pitch_height.history_pd500_env import (
    DELAY_PD_TICKS,
    HistoryPd500EnvCfg,
    expected_updates,
)


def test_lr_reaches_floor_at_last_optimizer_update():
    runtime.setup_imports(False)
    from flash_rl.agents.flashSAC.agent import _learning_rate_lambda

    updates = expected_updates(200_000, 4096, 100_000, 3, 2)
    assert updates == 399_948
    assert [expected_updates(step, 4096, 100_000, 3, 2) for step in (26, 27, 2500)] == [0, 2, 4948]
    cfg = SimpleNamespace(learning_rate_update_budget=updates, learning_rate_decay_step=400_000,
                          learning_rate_init=3e-4, learning_rate_peak=3e-4, learning_rate_end=1.5e-4,
                          learning_rate_warmup_step=0)
    for period in (1, 2):
        schedule = _learning_rate_lambda(cfg, period)
        assert schedule(0) == 1.
        assert schedule(updates // period // 2) == pytest.approx(.75, abs=1e-5)
        assert schedule(updates // period - 1) == schedule(updates // period + 1) == .5


@pytest.mark.parametrize("hz", [1000, 2000, 4000])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Native mjlab requires a CUDA simulation device")
def test_native_pd_strides_and_partial_reset(hz):
    cfg = HistoryPd500EnvCfg(2, play=True, physics_hz=hz)
    cfg.terminations.pop("base_contact")
    assert all(sensor.history_length == 15 * hz // 1000 for sensor in cfg.scene.sensors)
    raw = make_native_env(cfg, device="cuda:0")
    try:
        env = TitaFlashSACEnv(raw)
        env.reset()
        calls = {"target": [], "pd": [], "physics": [], "reward": []}
        assert raw.max_episode_length == 2000
        for motor in raw.scene["robot"].actuators:
            assert set(motor._delay_buffer.current_lags.tolist()) <= set(DELAY_PD_TICKS)

        apply_targets = raw._apply_targets
        write_pd = raw._write_actuators
        integrate = raw.sim.step
        reward = raw.reward_manager.compute

        def target_tick():
            calls["target"].append(raw._sim_step_counter - 1)
            apply_targets()

        def pd_tick():
            calls["pd"].append(raw._sim_step_counter - 1)
            write_pd()

        def physics_tick():
            calls["physics"].append(raw.sim.data.ctrl.clone())
            integrate()

        def reward_tick(dt):
            calls["reward"].append(dt)
            return reward(dt)

        raw._apply_targets = target_tick
        raw._write_actuators = pd_tick
        raw.sim.step = physics_tick
        raw.reward_manager.compute = reward_tick
        raw.episode_length_buf[0] = 1999
        action = torch.full((2, 8), .2, device=raw.device)
        _observation, terminal, _reward, terminated, truncated, _info = env.step(action)
        assert not terminated.any() and truncated.tolist() == [True, False]
        assert calls["target"] == [0]
        assert calls["pd"] == list(range(0, hz // 50, hz // 500))
        assert len(calls["physics"]) == hz // 50
        assert calls["reward"] == [.02]
        for i, torque in enumerate(calls["physics"]):
            assert torch.equal(torque, calls["physics"][i - i % (hz // 500)])
        assert env.history.ring.last_tick.tolist() == [0, 1]
        assert torch.equal(env.previous[0], torch.zeros_like(action[0]))
        assert torch.equal(env.previous[1], action[1])
        assert torch.equal(terminal[:, 8 * 33 + 20:8 * 33 + 28], action)
    finally:
        raw.close()
