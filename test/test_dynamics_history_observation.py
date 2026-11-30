"""DESKTOP_DRY_RUN: per-tick history and proprioceptive observation invariants."""

import numpy as np
import pytest
import torch

from mj_lab.robots.tita.common.history_observation import (
    ACTOR_DIM, CRITIC_DIM, CURRENT_DIM, FRAME_DIM, HISTORY_LAGS,
    PolicyHistory, current_channels, fuse_wheels, policy_frame, wheel_kinematics,
)
from velocity_prioritized_stop import estimate_velocity


def test_wheel_fk_matches_existing_estimator():
    gen = torch.Generator().manual_seed(42)
    q = torch.tensor([0., .8, -1.5, 0.] * 2) + .2 * torch.randn((32, 8), generator=gen)
    dq = torch.randn((32, 8), generator=gen)
    gyro = .3 * torch.randn((32, 3), generator=gen)
    down = torch.nn.functional.normalize(torch.tensor([0., 0., -1.])
                                         + .2 * torch.randn((32, 3), generator=gen))
    radius = torch.full((32,), .0925)
    actual, _ = wheel_kinematics(q, dq, down, gyro, radius)
    old, _ = estimate_velocity(np, *(value.numpy() for value in (q, dq, down, gyro, radius)))
    np.testing.assert_allclose(actual.mean(-2).numpy(), old, atol=3e-7)
    nominal = torch.tensor([[0., .8, -1.5, 0.] * 2])
    _, height = wheel_kinematics(nominal, torch.zeros_like(nominal), torch.tensor([[0., 0., -1.]]),
                                torch.zeros(1, 3), radius[:1])
    expected = .0925 + .2 * (np.cos(.8) + np.cos(.7))
    torch.testing.assert_close(height, torch.full((1, 2), expected))


def test_stale_wheel_cues_do_not_replace_last_valid_estimate():
    velocity = torch.tensor([[[.5, 0, 0], [.52, 0, 0]], [[.5, 0, 0], [.52, 0, 0]]])
    height = torch.full((2, 2), .335)
    previous = torch.tensor([[.3, .4], [.3, .4]])
    estimate, confidence = fuse_wheels(velocity, height, torch.tensor([[0., 0.], [.06, .06]]), previous)
    torch.testing.assert_close(estimate, torch.tensor([[.51, .335], [.3, .4]]))
    assert torch.all(confidence[0] > .9)
    assert torch.all(confidence[1] == 0)


def test_one_valid_wheel_is_used_when_the_other_drops_out():
    velocity = torch.tensor([[[.4, 0., 0.], [float("nan"), 0., 0.]]])
    height = torch.tensor([[.347, float("nan")]])
    previous = torch.tensor([[.3, .4]])
    estimate, confidence = fuse_wheels(velocity, height, torch.zeros(1, 2), previous)
    torch.testing.assert_close(estimate, torch.tensor([[.4, .347]]))
    torch.testing.assert_close(confidence, torch.tensor([[1., 0.]]))


def test_history_order_and_partial_reset_across_wrap():
    rows = torch.arange(2)
    buffer = PolicyHistory(torch.zeros((2, FRAME_DIM)))
    initial = torch.ones((2, FRAME_DIM))
    buffer.reset(rows, torch.zeros(2, dtype=torch.long), initial)
    current = torch.zeros((2, CURRENT_DIM))
    for tick in range(1, 29):
        buffer.push(rows, torch.full((2,), tick), initial * (tick + 1.))
    obs = buffer.actor(current)
    assert obs.shape == (2, ACTOR_DIM)
    # Avoid the final observation clipping when checking tick identities.
    slots = (buffer.last_tick[0] - torch.tensor(HISTORY_LAGS)) % buffer.frames.shape[1]
    torch.testing.assert_close(buffer.frames[0, slots, 0], 29. - torch.tensor(HISTORY_LAGS))
    terminal = obs.clone()
    buffer.reset(rows[:1], torch.tensor([0]), -initial[:1])
    reset_obs = buffer.actor(current)
    assert torch.all(reset_obs[0, :-CURRENT_DIM] == -1.)
    torch.testing.assert_close(terminal[1], reset_obs[1])
    torch.testing.assert_close(buffer.valid_ticks, torch.tensor([0, 28]))
    buffer.push(rows, torch.tensor([0, 28]), 3. * initial)
    torch.testing.assert_close(reset_obs, buffer.actor(current))
    with pytest.raises(ValueError, match="consecutive"):
        buffer.push(rows, torch.tensor([2, 29]), initial)


def test_observation_shapes_and_nominal_scales():
    gyro = torch.tensor([[4., 0., 0.]])
    frame = policy_frame(gyro, torch.tensor([[0., 0., -1.]]), torch.zeros(1, 6),
                         torch.zeros(1, 8), torch.zeros(1, 8),
                         torch.tensor([[0., 0., 0., 0., .335]]))
    assert frame.shape == (1, FRAME_DIM)
    assert frame[0, 0] == 1
    assert torch.all(frame[:, -5:] == 0)
    current = current_channels(torch.zeros(1, 5), torch.ones(5), torch.tensor([[0., .335]]),
                               torch.ones(1, 2), torch.zeros(1, 2), torch.zeros(1, 3), torch.tensor([20]))
    assert current.shape == (1, CURRENT_DIM)
    assert current[0, -1] == 1
    assert CRITIC_DIM - ACTOR_DIM == 21
