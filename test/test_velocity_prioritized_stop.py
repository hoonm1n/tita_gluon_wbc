"""DESKTOP_DRY_RUN / TRAINING_SIM. Stop state parity and replay edge cases."""
import numpy as np
import torch

from velocity_prioritized_stop import StopState, estimate_velocity


def test_numpy_torch_stop_state_parity():
    states = [StopState(np, np.zeros(2)), StopState(torch, torch.zeros(2, dtype=torch.float64))]
    for tick in range(140):
        request = np.array([[0 if tick >= 5 else .8, 0, 0], [0, 0, .2 if tick >= 90 else 0.]])
        speed = .8 if tick < 10 else .4 if 50 <= tick < 90 else -.4 if 90 <= tick < 130 else .01
        estimated = np.array([[speed, 0, 0], [0., 0, 0]])
        xy = np.array([[tick*.014, 0], [0., tick*.003]])
        gyro, yaw = np.array([0., 0]), np.array([3.14 if tick < 50 else -3.14, 0])
        if tick == 80:
            states[0].reset(None, [1])
            states[1].reset(None, [1])
        dt = np.array([0. if tick == 20 else .02, 0. if tick == 80 else .02])
        values = (request, estimated, gyro, np.ones(2, dtype=bool), dt, xy, yaw)
        states[0].advance(*values)
        states[1].advance(*(torch.from_numpy(v) for v in values))
        for key in ('mode', 'dwell', 'distance', 'heading', 'x', 'y', 'yaw'):
            np.testing.assert_allclose(getattr(states[0], key), getattr(states[1], key).numpy(), atol=1e-12)
        follow = states[0]
        if tick == 20:
            assert follow.mode[0] == 2
            assert follow.x[0] == 19*.014
        if tick == 80:
            assert follow.mode[1] == 0
            assert follow.x[0] == 19*.014
        if tick == 89:
            assert follow.channels()[0][0] == 1.5
            assert follow.channels()[3][0] > 0
        if tick == 129:
            assert follow.channels()[3][0] == 0
            assert follow.distance[0] < .02


def test_kinematics_body_frame_and_wheel_sign():
    q = np.tile([0., .8, -1.5, 0.], (3, 2))
    dq = np.zeros_like(q)
    dq[:, [3, 7]] = np.array([6., -6., 0.])[:, None]
    down = np.tile([0., 0., -1.], (3, 1))
    gyro = np.zeros_like(down)
    radius = np.full(3, .0925)
    x, ok = estimate_velocity(np, q, dq, down, gyro, radius)
    t, good = estimate_velocity(torch, *(torch.from_numpy(v) for v in (q, dq, down, gyro, radius)))
    np.testing.assert_allclose(x, t.numpy(), atol=1e-12)
    np.testing.assert_allclose(x[:, 0], [.555, -.555, 0.])
    np.testing.assert_array_equal(ok, good.numpy())
    assert ok.all()


def test_confidence_loss_and_explicit_departure():
    state = StopState(np, np.zeros(1))
    stationary = np.zeros((1, 3))
    for _ in range(10):
        state.advance(stationary, stationary, np.zeros(1), np.ones(1, bool),
                      .02, np.array([[.2, .1]]), np.zeros(1))
    assert state.mode[0] == 2
    state.advance(stationary, np.array([[.5, 0, 0]]), np.zeros(1), np.zeros(1, bool),
                  .02, np.array([[.7, .1]]), np.zeros(1))
    assert state.mode[0] == 2 and state.x[0] == .2 and state.distance[0] == 0
    state.advance(np.array([[.002, 0, 0]]), stationary, np.zeros(1), np.ones(1, bool),
                  .02, np.array([[.7, .1]]), np.zeros(1))
    assert state.mode[0] == 0 and state.channels()[0][0] == 0
