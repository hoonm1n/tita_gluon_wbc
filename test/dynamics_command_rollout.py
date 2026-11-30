"""VALIDATION_SIM: independent, model-based feedback witnesses for trim and transition."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_discrete_are
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from dynamics_command_physics import (
    ACTOR_SHA, KD, KP, LEGS, SPEED, TARGET_MAX, TARGET_MIN, TORQUE, WHEEL_JOINTS,
    DoubleSupportModel, digest,
)

POSE_WEIGHTS = np.r_[1800., 400., 1400., np.full(6, 30.)]
VELOCITY_WEIGHTS = np.r_[160., 50., 5., 10., 30., 75., [2., 2., 2., .04] * 2]
INPUT_WEIGHTS = np.array([180., 180., 180., .3] * 2)
TOLERANCE = np.array([.10, .12, np.deg2rad(3), np.deg2rad(3), .020])
EDGES = (
    ("high_reverse_brake", "high_reverse", "high_stop", 1.5),
    ("left_curve_pose", "left_curve", "left_curve_combined", 4.),
    ("low_friction_brake", "low_friction_forward", "low_friction_stop", 2.4),
)


def body_state(plant):
    data = plant.data
    euler = Rotation.from_quat(data.qpos[3:7], scalar_first=True).as_euler("xyz")
    heading = Rotation.from_euler("z", euler[2])
    return np.r_[data.qpos[2], euler[:2], data.qpos[plant.qids[LEGS]],
                 heading.inv().apply(data.qvel[:3]), data.qvel[3:]]


def set_state(plant, state):
    data = plant.data
    mj.mj_resetData(plant.model, data)
    data.qpos[2] = state[0]
    data.qpos[3:7] = Rotation.from_euler("xyz", [*state[1:3], 0.]).as_quat(scalar_first=True)
    data.qpos[plant.qids[LEGS]] = state[3:9]
    data.qvel[:] = state[9:]
    mj.mj_forward(plant.model, data)


def integrate(plant, target, substeps=4, audit=None):
    data, model = plant.data, plant.model
    target = np.clip(target, TARGET_MIN, TARGET_MAX)
    for _ in range(substeps):
        q, dq = data.qpos[plant.qids], data.qvel[plant.vids]
        pd = KP*(target-q) - KD*dq
        pd[WHEEL_JOINTS] = KD[WHEEL_JOINTS]*(target[WHEEL_JOINTS]-dq[WHEEL_JOINTS])
        torque = np.clip(pd, -TORQUE, TORQUE)
        data.qfrc_applied[plant.vids] = torque
        mj.mj_step(model, data)
        if audit is not None:
            audit.tick(plant, torque)
            if audit.failed:
                break


def sample_linearization(plant, center, target):
    def dynamics(state, action):
        set_state(plant, state)
        integrate(plant, action)
        return body_state(plant)

    def finite_difference(steps, fun):
        columns = []
        for i, step in enumerate(steps):
            perturbation = np.zeros(len(steps))
            perturbation[i] = step
            columns.append((fun(perturbation) - fun(-perturbation)) / (2*step))
        return np.column_stack(columns)

    state_step = np.r_[np.full(9, 2e-5), np.full(14, 1e-4)]
    input_step = np.array([1e-4, 1e-4, 1e-4, 2e-3] * 2)
    a = finite_difference(state_step, lambda offset: dynamics(center + offset, target))
    b = finite_difference(input_step, lambda offset: dynamics(center, target + offset))
    q, r = np.diag(np.r_[POSE_WEIGHTS, VELOCITY_WEIGHTS]), np.diag(INPUT_WEIGHTS)
    p = solve_discrete_are(a, b, q, r)
    feedback = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
    return feedback, float(np.max(np.abs(np.linalg.eigvals(a - b @ feedback))))


def reference(plant, trim, contact_offset=.001):
    data = plant.data
    mj.mj_resetData(plant.model, data)
    data.qpos[:] = trim["qpos"]
    data.qvel[:] = trim["qvel"]
    data.qpos[2] -= contact_offset
    center = body_state(plant)
    target = np.asarray(trim["target"])
    gain, radius = sample_linearization(plant, center, target)
    return center, target, gain, radius


class RolloutAudit:
    def __init__(self):
        self.peak_torque = np.zeros(8)
        self.peak_speed = np.zeros(8)
        self.minimum_joint_margin = float("inf")
        self.wheels_lost = 0
        self.longest_loss = 0
        self.minimum_normal_load = float("inf")
        self.peak_contact_slip = 0.
        self.failed = None

    def tick(self, plant, torque):
        model, data = plant.model, plant.data
        load = np.zeros(2)
        force = np.empty(6)
        jac = np.empty((3, model.nv))
        for index, contact in enumerate(data.contact):
            if contact.efc_address < 0:
                continue
            bodies = model.geom_bodyid[contact.geom]
            for i, body in enumerate(plant.wheels):
                if body in bodies:
                    mj.mj_contactForce(model, data, index, force)
                    load[i] += force[0]
                    mj.mj_jac(model, data, jac, None, contact.pos, body)
                    tangent = contact.frame.reshape(3, 3)[1:]
                    self.peak_contact_slip = max(self.peak_contact_slip,
                                                 float(np.linalg.norm(tangent @ jac @ data.qvel)))
            if any(geom in plant.collision_geoms for geom in contact.geom):
                self.failed = "base_or_knee_contact"
        self.minimum_normal_load = min(self.minimum_normal_load, float(load.min()))
        self.wheels_lost = self.wheels_lost + 1 if (load < 1.).any() else 0
        self.longest_loss = max(self.wheels_lost, self.longest_loss)
        self.peak_torque = np.maximum(self.peak_torque, np.abs(torque))
        self.peak_speed = np.maximum(self.peak_speed, np.abs(data.qvel[plant.vids]))
        q = data.qpos[plant.qids[LEGS]]
        self.minimum_joint_margin = min(self.minimum_joint_margin, float(np.min(
            np.minimum(q - plant.limits[:, 0], plant.limits[:, 1] - q))))
        if self.minimum_joint_margin < -1e-4:
            self.failed = "hard_joint_limit"
        if np.any(self.peak_speed > SPEED):
            self.failed = "joint_speed_limit"
        if self.longest_loss * model.opt.timestep > .1:
            self.failed = "bilateral_support_lost"


def measure(plant):
    data = plant.data
    orientation = Rotation.from_quat(data.qpos[3:7], scalar_first=True)
    euler = orientation.as_euler("xyz")
    return np.r_[orientation.inv().apply(data.qvel[:3])[0], data.qvel[5], euler[:2], data.qpos[2]]


def rollout(plant, start, finish, start_cmd, finish_cmd, duration, hold, schedule=None):
    start_state, start_target, start_gain, _ = start
    end_state, end_target, end_gain, _ = finish
    initial = start_state.copy()
    initial[2] += np.deg2rad(.1)
    set_state(plant, initial)
    audit = RolloutAudit()
    samples = []
    for k in range(round((duration + hold) / .02)):
        phase = min(1., k * .02 / duration) if duration else 1.
        progress = phase**3 * (10. - 15.*phase + 6.*phase**2)
        ref = start_state + progress*(end_state-start_state)
        target = start_target + progress*(end_target-start_target)
        gain = start_gain + progress*(end_gain-start_gain)
        applied = start_cmd + progress*(finish_cmd-start_cmd)
        if schedule is not None and k < len(schedule):
            ref, target, applied = schedule[k]
        integrate(plant, target - gain @ (body_state(plant) - ref), audit=audit)
        samples.append(np.r_[plant.data.time, applied, measure(plant), plant.data.qpos[:2],
                             np.linalg.norm(plant.data.qvel[:2])])
        if audit.failed:
            break
    samples = np.asarray(samples)
    time = samples[:, 0]
    error = np.abs(samples[:, 1:6]-samples[:, 6:11])
    final = time >= max(duration + .5, duration + hold - 3.)
    mae = error[final].mean(axis=0).tolist() if final.any() else None
    in_tolerance = bool(mae is not None and np.all(np.asarray(mae) <= TOLERANCE))
    brake = None
    if np.any(start_cmd[:2]) and not np.any(finish_cmd[:2]):
        stopped = (samples[:, 13] < .10) & (np.abs(samples[:, 7]) < .15)
        settled = np.flatnonzero(np.convolve(stopped, np.ones(10), mode="valid") == 10) if len(stopped) >= 10 else []
        if len(settled):
            end = int(settled[0] + 9)
            xy = samples[:, 11:13]
            brake = dict(confirmed_s=float(time[end]), distance_m=float(np.linalg.norm(
                np.diff(np.vstack(([0., 0.], xy[:end+1])), axis=0), axis=1).sum()),
                         subsequent_max_drift_m=float(np.linalg.norm(xy[end:] - xy[end], axis=1).max()))
    return dict(elapsed_s=float(time[-1]), failure=audit.failed, final_mae=mae,
                observed_within_tolerance=bool(audit.failed is None and in_tolerance),
                maximum_tracking_error=error.max(axis=0).tolist(),
                peak_torque_Nm=audit.peak_torque.tolist(),
                peak_joint_speed_rad_s=audit.peak_speed.tolist(),
                minimum_hard_joint_margin_rad=audit.minimum_joint_margin,
                minimum_wheel_normal_load_N=audit.minimum_normal_load,
                maximum_tangent_contact_speed_m_s=audit.peak_contact_slip,
                longest_bilateral_support_loss_s=audit.longest_loss * plant.model.opt.timestep,
                brake=brake), samples


def brake_profile(speed, dt=.02, max_accel=1., jerk=3.):
    ramp = min(max_accel / jerk, np.sqrt(abs(speed) / jerk))
    coast = max(0., abs(speed) / (jerk*ramp) - ramp)
    duration = 2*ramp + coast
    time = np.r_[np.arange(0., duration - 1e-9, dt), duration]
    up = np.clip(time, 0, ramp)
    hold = np.clip(time-ramp, 0, coast)
    down = np.clip(time-ramp-coast, 0, ramp)
    accel = jerk*(up-down)
    delta = .5*jerk*up**2 + jerk*ramp*(hold+down) - .5*jerk*down**2
    return time, np.sign(speed)*(abs(speed) - delta), -np.sign(speed)*accel


def inverse_brake_schedule(plant, time, commands, positions, profile):
    velocities = []
    for time_s, cmd, pos in zip(time, commands, positions):
        vel = np.r_[cmd[0], np.zeros(13)]
        vel[plant.vids[LEGS]] = profile(time_s, 1)
        plant.contact_kinematics(pos)
        for i, dof in enumerate(plant.vids[WHEEL_JOINTS]):
            jac = plant.jac[i, 0]
            vel[dof] = -(jac @ vel) / jac[dof]
        velocities.append(vel)
    acceleration = CubicSpline(time, velocities)(time, 1)
    return [plant.balance(pos, vel, qacc) for pos, vel, qacc in zip(positions, velocities, acceleration)]


def refine_brake(plant, time, commands, positions):
    """Optimize a clamped spline with shared sagittal corrections to both legs."""
    joint_ids = plant.qids[LEGS]
    endpoint_conditions = ((1, np.zeros(6)), (1, np.zeros(6)))
    base_leg = CubicSpline(time, positions[:, joint_ids], bc_type=endpoint_conditions)
    knots = np.linspace(time[0], time[-1], 13)
    sagittal_ids = np.array([1, 2, 4, 5])

    def states(parameters):
        values = np.pad(parameters.reshape(-1, 2), ((1, 1), (0, 0)))
        correction = CubicSpline(knots, values, bc_type=((1, np.zeros(2)), (1, np.zeros(2))))
        legs = base_leg(time)
        legs[:, sagittal_ids] += np.tile(correction(time), (1, 2))
        profile = CubicSpline(time, legs, bc_type=endpoint_conditions)
        adjusted = positions.copy()
        adjusted[:, joint_ids] = legs
        return inverse_brake_schedule(plant, time, commands, adjusted, profile)

    def residual(parameters):
        errors = []
        for state in states(parameters):
            margins = plant.bounds(state)
            scale = (plant.weight, plant.weight, 60., 50., 1., 1., .1)
            limits = [np.minimum(v, 0.) / s for v, s in zip(margins.values(), scale)]
            errors.extend(np.r_[state["points"][:, 2] * 25,
                                state["contact_velocity"].ravel(),
                                state["base_residual"][:3] / plant.weight,
                                state["base_residual"][3:] / (plant.weight * .3),
                                *limits])
        return np.r_[errors, .0001 * parameters]

    initial = np.zeros((len(knots) - 2) * 2)
    solved = least_squares(residual, initial, bounds=(-.15, .15), max_nfev=30,
                           ftol=1e-7, xtol=1e-7, gtol=1e-7)
    return states(solved.x), dict(optimizer_cost=float(solved.cost), optimizer_nfev=solved.nfev)


def feedforward_brake(plant, start, first_cmd, finish_cmd, refine=False):
    """Generate a jerk-limited straight braking pilot using acceleration trims."""
    time, speed, accel = brake_profile(first_cmd[0])
    commands = np.tile(first_cmd, (len(time), 1))
    commands[:, 0] = speed
    positions, solutions = [], []
    legs = start[0][3:9]
    for cmd, acceleration in zip(commands, accel):
        state, metrics, _ = plant.solve_trim(cmd, [legs], acceleration)
        positions.append(state["qpos"])
        solutions.append(metrics)
        legs = state["qpos"][plant.qids[LEGS]]
    positions = np.asarray(positions)
    profile = CubicSpline(time, positions[:, plant.qids[LEGS]],
                          bc_type=((1, np.zeros(6)), (1, np.zeros(6))))
    if refine:
        dynamics, optimizer = refine_brake(plant, time, commands, positions)
    else:
        dynamics, optimizer = inverse_brake_schedule(plant, time, commands, positions, profile), {}
    schedule, residuals = [], []
    for cmd, state in zip(commands, dynamics):
        pos, vel = state["qpos"], state["qvel"]
        residuals.append(plant.metrics(state))
        ref = np.r_[pos[2] - .001, first_cmd[2:4], pos[plant.qids[LEGS]], vel]
        schedule.append((ref, state["target"], cmd))
    assert np.allclose(commands[-1], finish_cmd)
    audit = dict(acceleration_trim_pass=sum(x["admissible"] for x in solutions),
                 full_inverse_dynamics_pass=sum(x["admissible"] for x in residuals),
                 reference_samples=len(time),
                 max_base_moment_residual_Nm=max(x["base_moment_error_Nm"] for x in residuals))
    return time[-1], schedule, audit | optimizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trim", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--refine-brake", action="store_true")
    parser.add_argument("--sim2sim-scene", action="store_true",
                        help="Replay with the existing Sim2Sim scene and its normal configuration loader")
    args = parser.parse_args()
    cases = json.loads(args.trim.read_text())["cases"]
    rows, samples = {}, {}
    for edge, before, after, duration in EDGES:
        first, last = cases[before], cases[after]
        nominal = DoubleSupportModel(first["mu"])
        try:
            start, finish = [reference(nominal, row["state"]) for row in (first, last)]
        except np.linalg.LinAlgError as err:
            rows[edge] = {"result": "unresolved_linearization", "detail": str(err)}
            continue
        first_cmd, last_cmd = np.asarray(first["command"]), np.asarray(last["command"])
        braking = first_cmd[0] != 0. and last_cmd[0] == 0.
        if braking:
            ff_time, ff_schedule, ff_audit = feedforward_brake(nominal, start, first_cmd, last_cmd,
                                                               args.refine_brake)
        for name, ratio, sphere in (("sim1_sphere", 1., True), ("sim100_sphere", 100., True),
                                    ("sim1_cylinder", 1., False)):
            factory = DoubleSupportModel.sim2sim if args.sim2sim_scene else DoubleSupportModel
            plant = factory(first["mu"], ratio, sphere)
            key = edge + "_" + name
            for kind, duration_s, beginning, end, begin_cmd, end_cmd in (
                ("start_trim", 0., start, start, first_cmd, first_cmd),
                ("end_trim", 0., finish, finish, last_cmd, last_cmd),
                ("transition", duration, start, finish, first_cmd, last_cmd),
            ):
                label = key + "_" + kind
                result, data = rollout(plant, beginning, end, begin_cmd, end_cmd, duration_s, 10.)
                rows[label] = result | dict(duration_s=duration_s, mu=first["mu"],
                                            feedback_spectral_radius=[beginning[-1], end[-1]])
                samples[label] = data
                print(f"[VALIDATION_SIM] {label}: {result['failure'] or result['observed_within_tolerance']}",
                      flush=True)
            if braking:
                label = key + "_jerk_limited"
                result, data = rollout(plant, start, finish, first_cmd, last_cmd, ff_time, 10., ff_schedule)
                rows[label] = result | dict(duration_s=ff_time, mu=first["mu"], reference_audit=ff_audit)
                samples[label] = data
                print(f"[VALIDATION_SIM] {label}: {result['failure'] or result['brake']}", flush=True)
    payload = dict(execution_domain="VALIDATION_SIM", evidence_status="SUSPICIOUS",
                   actor_sha256=ACTOR_SHA, trim_sha256=digest(args.trim),
                   method="same nominal sphere/ratio=1 finite-difference LQR for three contact models",
                   refine_brake=args.refine_brake,
                   sim2sim_scene=args.sim2sim_scene,
                   samples_columns=["time_s", "applied[5]", "measured[5]", "world_xy[2]", "planar_speed_m_s"],
                   cases=rows)
    with args.output.open("x") as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), **samples)


if __name__ == "__main__":
    main()
