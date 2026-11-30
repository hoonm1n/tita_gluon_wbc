"""VALIDATION_SIM: numerical checks for the offline feasibility witnesses."""

import numpy as np
import pytest

from dynamics_command_physics import DoubleSupportModel, LEGS, NEUTRAL, command
from dynamics_command_rollout import brake_profile


@pytest.mark.parametrize("speed", [-.8, .1, 1.2])
def test_jerk_limited_brake_profile(speed):
    time, velocity, acceleration = brake_profile(speed)
    assert time[0] == 0.
    assert velocity[0] == speed
    assert velocity[-1] == pytest.approx(0., abs=1e-12)
    assert acceleration[[0, -1]] == pytest.approx([0., 0.], abs=1e-12)
    assert np.max(np.abs(acceleration)) <= 1. + 1e-12
    assert np.max(np.abs(np.diff(acceleration) / np.diff(time))) <= 3. + 1e-10
    assert np.all(np.diff(np.abs(velocity)) <= 1e-12)


def test_trim_requires_physical_friction_and_no_contact_slip():
    nominal = DoubleSupportModel(.8)
    point = command(.8, .8, 10., 5., .37)
    state, metrics, _ = nominal.solve_trim(point, [NEUTRAL[LEGS]])
    assert metrics["admissible"]
    assert metrics["margins"]["friction_N"] > 10.
    np.testing.assert_allclose(state["forces"][:, 2].sum(), nominal.weight, atol=.1)
    assert np.max(np.abs(state["contact_velocity"])) < .005

    low_mu = DoubleSupportModel(.2)
    request = command(1.5, 3.)
    _, margins, _ = low_mu.solve_trim(request, [NEUTRAL[LEGS]])
    assert abs(request[0] * request[1]) > low_mu.mu * 9.81
    assert not margins["admissible"]


def test_straight_acceleration_requires_ground_force_and_wheel_effort():
    plant = DoubleSupportModel(.8)
    cmd = command(-.4, height=.37)
    accelerating, metrics, _ = plant.solve_trim(cmd, [NEUTRAL[LEGS]], 1.)
    assert metrics["admissible"]
    expected_force = plant.model.body_mass.sum() * accelerating["qacc"][0]
    assert accelerating["forces"][:, 0].sum() == pytest.approx(expected_force, abs=.1)
    assert np.all(np.abs(accelerating["torque"][[3, 7]]) > .1)
