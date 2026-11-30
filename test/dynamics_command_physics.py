"""VALIDATION_SIM: double-support trim and constraint audit for TITA commands."""

import argparse
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from dynamics_command_baseline import ACTOR_SHA, TRACES, digest, trace_metrics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mj_lab.robots.tita.common.robot_cfg import INITIAL_Q, JOINTS, ROBOT_XML, WHEELS, get_spec

LEGS = np.array([0, 1, 2, 4, 5, 6])
WHEEL_JOINTS = np.array([3, 7])
KP = np.array([60., 60., 92., 0.] * 2)
KD = np.array([1.5, 1.5, 2.3, .5] * 2)
TORQUE = np.array([60., 60., 60., 12.] * 2)
SPEED = np.array([15., 15., 15., 50.] * 2)
NEUTRAL = np.array(INITIAL_Q)
TARGET_RANGE = np.array([.70, .50, .70, 100.] * 2)
TARGET_MIN, TARGET_MAX = NEUTRAL - TARGET_RANGE, NEUTRAL + TARGET_RANGE
RADIUS = .0925
GAP_TOL = 1e-4
SLIP_TOL = .005
BASE_FORCE_TOL_N = .10
BASE_MOMENT_TOL_NM = .05


def command(vx=0., wz=0., roll=0., pitch=0., height=.335):
    return np.array([vx, wz, np.deg2rad(roll), np.deg2rad(pitch), height])


def scenario_commands():
    return {
        "high_reverse": (command(-.8, height=.37), .8),
        "high_stop": (command(height=.37), .8),
        "left_curve": (command(.8, .8), .8),
        "left_curve_combined": (command(.8, .8, 10., 5., .37), .8),
        "low_friction_forward": (command(1.2), .2),
        "low_friction_stop": (command(), .2),
        "low_friction_corner": (command(1.5, 3.), .2),
        "high_friction_corner": (command(1.5, 3.), .8),
    }


class DoubleSupportModel:
    def __init__(self, mu, impratio=1., sphere=True, dt=.005):
        spec = get_spec()
        spec.option.timestep = dt
        spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = impratio
        spec.option.iterations = 20
        spec.option.ls_iterations = 10
        for geom in spec.geoms:
            if geom.conaffinity == 0:
                continue
            geom.friction = [mu, .005, .0001]
            if not sphere and geom.parent.name in WHEELS:
                geom.type = mj.mjtGeom.mjGEOM_CYLINDER
                geom.size = [RADIUS, .017, 0.]
        spec.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE,
                                size=[0., 0., .05], contype=1, conaffinity=0,
                                condim=3, friction=[mu, .005, .0001])
        model = spec.compile()
        self._set_model(model, mj.MjData(model), mu, sphere)

    @classmethod
    def sim2sim(cls, mu, impratio, sphere=True):
        sys.path.insert(0, str(ROOT / "sim2sim/sim2sim_ros2_jazzy"))
        from sim2sim_ros2_jazzy.mujoco_env import TitaMujocoEnv

        config = json.loads((TRACES["combined"] / "config.json").read_text())
        config["model"]["ground_friction"] = mu
        config["model"]["wheel_collision"] = "sphere" if sphere else "cylinder"
        environment = TitaMujocoEnv(config)
        environment.model.opt.impratio = impratio
        instance = cls.__new__(cls)
        instance._set_model(environment.model, environment.data, mu, sphere)
        return instance

    def _set_model(self, model, data, mu, sphere):
        self.model, self.data = model, data
        self.mu = mu
        self.sphere = sphere
        joints = [self.model.joint(name).id for name in JOINTS]
        self.qids = self.model.jnt_qposadr[joints]
        self.vids = self.model.jnt_dofadr[joints]
        self.limits = self.model.jnt_range[joints][LEGS]
        self.base = self.model.body("base_link").id
        self.wheels = [self.model.body(name).id for name in WHEELS]
        monitored = [self.model.body(name).id for name in ("base_link", "left_leg_3", "right_leg_3")]
        contact_enabled = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        self.collision_geoms = np.flatnonzero(np.isin(model.geom_bodyid, monitored) & contact_enabled).tolist()
        self.weight = float(self.model.body_mass.sum() * -self.model.opt.gravity[2])
        self.jac = np.empty((2, 3, self.model.nv))
        self.mass_matrix = np.empty((self.model.nv, self.model.nv))

    def contact_kinematics(self, qpos):
        model, data = self.model, self.data
        data.qpos[:] = qpos
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        points = data.xpos[self.wheels].copy()
        for wheel, body, jac in zip(points, self.wheels, self.jac):
            offset = np.array([0., 0., -RADIUS])
            if not self.sphere:
                axis = data.xmat[body, [2, 5, 8]]
                down = np.array([0., 0., -1.])
                radial = down - (down @ axis) * axis
                offset = RADIUS * radial / np.linalg.norm(radial) + .017 * np.sign(down @ axis) * axis
            wheel += offset
            mj.mj_jac(model, data, jac, None, wheel, body)
        return points

    def balance(self, qpos, qvel, qacc):
        """Return ideal contact forces and PD targets required by the prescribed motion."""
        model, data = self.model, self.data
        points = self.contact_kinematics(qpos)
        data.qvel[:] = qvel
        mj.mj_fwdPosition(model, data)
        mj.mj_fwdVelocity(model, data)
        mj.mj_fullM(model, data, self.mass_matrix)
        required = self.mass_matrix @ qacc + data.qfrc_bias - data.qfrc_passive
        jac = self.jac.reshape(6, model.nv)
        force = np.linalg.lstsq(jac[:, :6].T, required[:6], rcond=1e-10)[0]
        residual = required - jac.T @ force
        torque = residual[self.vids]
        dq = qvel[self.vids]
        target = np.empty(8)
        target[LEGS] = qpos[self.qids[LEGS]] + (torque[LEGS] + KD[LEGS] * dq[LEGS]) / KP[LEGS]
        target[WHEEL_JOINTS] = dq[WHEEL_JOINTS] + torque[WHEEL_JOINTS] / KD[WHEEL_JOINTS]
        gap = []
        for geom in self.collision_geoms:
            extent = np.abs(data.geom_xmat[geom].reshape(3, 3)[2]) @ model.geom_size[geom]
            gap.append(data.geom_xpos[geom, 2] - extent)
        return dict(qpos=qpos, qvel=qvel, qacc=qacc, points=points, contact_velocity=self.jac @ qvel,
                    forces=force.reshape(2, 3), base_residual=residual[:6],
                    torque=torque, target=target, clearance=np.array(gap))

    def trim(self, requested, legs, lateral_speed=0., longitudinal_acceleration=0.):
        vx, wz, roll, pitch, height = requested
        rotation = Rotation.from_euler("xyz", [roll, pitch, 0.])
        body_to_world = rotation.as_matrix()
        world_yaw_rate = wz / body_to_world[2, 2]
        world_speed = body_to_world @ np.array([vx, lateral_speed, 0.])
        # Keep world height fixed while prescribing body-axis vx and vy.
        world_speed -= body_to_world[:, 2] * (world_speed[2] / body_to_world[2, 2])
        qpos = self.model.qpos0.copy()
        qpos[2] = height
        qpos[3:7] = rotation.as_quat(scalar_first=True)
        qpos[self.qids[LEGS]] = legs
        self.contact_kinematics(qpos)
        qvel = np.r_[world_speed, body_to_world[2] * world_yaw_rate, np.zeros(8)]
        for i, dof in enumerate(self.vids[WHEEL_JOINTS]):
            coeffs = self.jac[i, :2, dof]
            qvel[dof] = -coeffs @ (self.jac[i, :2] @ qvel) / (coeffs @ coeffs)
        qacc = np.r_[np.cross([0., 0., world_yaw_rate], world_speed), np.zeros(11)]
        if longitudinal_acceleration:
            forward = body_to_world[:, 0] - body_to_world[:, 2] * (
                body_to_world[2, 0] / body_to_world[2, 2])
            qacc[:3] += forward * longitudinal_acceleration
            for i, dof in enumerate(self.vids[WHEEL_JOINTS]):
                coeffs = self.jac[i, :2, dof]
                qacc[dof] = -coeffs @ (self.jac[i, :2, :3] @ forward) * longitudinal_acceleration / (coeffs @ coeffs)
        return self.balance(qpos, qvel, qacc)

    def bounds(self, state):
        normal = state["forces"][:, 2]
        friction = np.linalg.norm(state["forces"][:, :2], axis=1)
        dq = state["qvel"][self.vids]
        q = state["qpos"][self.qids[LEGS]]
        return dict(
            friction_N=self.mu * normal - friction,
            normal_load_N=normal,
            torque_Nm=TORQUE - np.abs(state["torque"]),
            speed_rad_s=SPEED - np.abs(dq),
            target=np.minimum(state["target"] - TARGET_MIN, TARGET_MAX - state["target"]),
            joint_rad=np.minimum(q - self.limits[:, 0], self.limits[:, 1] - q),
            base_knee_clearance_m=state["clearance"] - .01,
        )

    def metrics(self, state):
        force = np.abs(state["base_residual"][:3]).max()
        moment = np.abs(state["base_residual"][3:]).max()
        wheel_gap = np.abs(state["points"][:, 2]).max()
        velocity = np.abs(state["contact_velocity"]).max()
        margins = self.bounds(state)
        valid = (force <= BASE_FORCE_TOL_N and moment <= BASE_MOMENT_TOL_NM
                 and wheel_gap <= GAP_TOL and velocity <= SLIP_TOL
                 and all(np.min(value) >= -1e-6 for value in margins.values()))
        return dict(admissible=bool(valid), base_force_error_N=float(force),
                    base_moment_error_Nm=float(moment), wheel_gap_m=float(wheel_gap),
                    contact_velocity_error_m_s=float(velocity),
                    margins={name: float(np.min(value)) for name, value in margins.items()})

    def solve_trim(self, requested, seeds, longitudinal_acceleration=0.):
        lower, upper = self.limits.T
        bounds = (np.r_[lower, -.04], np.r_[upper, .04])

        def residual(x):
            state = self.trim(requested, x[:6], x[6], longitudinal_acceleration)
            margins = self.bounds(state)
            scales = (self.weight, self.weight, 60., 50., 1., 1., .1)
            violated = [np.minimum(0., v) / scale for v, scale in zip(margins.values(), scales)]
            return np.r_[state["points"][:, 2] * 5, state["contact_velocity"].ravel(),
                         state["base_residual"][:3] / self.weight,
                         state["base_residual"][3:] / (self.weight * .3),
                         *violated, .002 * (x[:6] - NEUTRAL[LEGS]), .005*x[6]]

        best = None
        for seed in seeds:
            initial = np.clip(np.r_[seed, 0.], bounds[0]+1e-6, bounds[1]-1e-6)
            solved = least_squares(residual, initial, bounds=bounds, max_nfev=250,
                                   diff_step=1e-5, ftol=1e-9, xtol=1e-9, gtol=1e-9)
            state = self.trim(requested, solved.x[:6], solved.x[6], longitudinal_acceleration)
            metrics = self.metrics(state)
            candidate = (not metrics["admissible"], float(solved.cost), state, metrics, solved.x[6])
            if best is None or candidate[:2] < best[:2]:
                best = candidate
            if metrics["admissible"]:
                break
        return best[2:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("static", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--boundary-samples", type=int, default=0, metavar="LOG2",
                        help="Add 2**LOG2 common 5D probes at each tested friction")
    args = parser.parse_args()
    static = json.loads(args.static.read_text())
    assert static["robot_xml_sha256"] == digest(ROBOT_XML)
    solved_static = [row for row in static["results"] if row["feasible"]]
    output = {}
    for name, (requested, mu) in scenario_commands().items():
        model = DoubleSupportModel(mu)
        nearby = sorted(solved_static, key=lambda row: np.linalg.norm(
            (np.array([row["roll_rad"], row["pitch_rad"], row["height_m"]]) - requested[2:])
            / [.524, .262, .085]))[:4]
        seeds = [row["joint_positions_rad"] for row in nearby] + [NEUTRAL[LEGS]]
        state, metrics, vy = model.solve_trim(requested, seeds)
        # For constant body vx/vy and fixed tilt/height, translational centripetal
        # demand has a lower bound. World speed is at least |body vx|.
        min_lateral_accel = abs(requested[0] * requested[1])
        excluded = min_lateral_accel > mu * -model.model.opt.gravity[2]
        classification = ("admissible_trim" if metrics["admissible"] else
                          "excluded_constant_relative_equilibrium" if excluded else "unresolved")
        output[name] = dict(command=requested.tolist(), mu=mu, vy_body_m_s=float(vy),
                            classification=classification, minimum_planar_accel_m_s2=min_lateral_accel,
                            **metrics, state={k: v.tolist() for k, v in state.items()},
                            b0_trace=trace_metrics(TRACES[name.replace("high_reverse", "reverse_high")
                                .replace("left_curve_combined", "combined")])
                                if name in ("high_reverse", "left_curve_combined", "low_friction_forward") else None)
        print(f"[VALIDATION_SIM] {name}: {classification}", flush=True)
    boundary = []
    if args.boundary_samples:
        unit = qmc.Sobol(d=5, scramble=True, seed=42).random_base2(args.boundary_samples)
        lower = [-1.5, -3., np.deg2rad(-30.), np.deg2rad(-15.), .27]
        upper = [1.5, 3., np.deg2rad(30.), np.deg2rad(15.), .42]
        points = qmc.scale(unit, lower, upper)
        for mu in (.2, .4, .8, 1.6):
            model = DoubleSupportModel(mu)
            count = len(boundary)
            for index, requested in enumerate(points):
                if abs(requested[0]*requested[1]) > mu * -model.model.opt.gravity[2]:
                    boundary.append(dict(index=index, mu=mu, command=requested.tolist(),
                                         classification="excluded_constant_relative_equilibrium"))
                    continue
                nearby = min(solved_static, key=lambda row: np.linalg.norm(
                    (np.array([row["roll_rad"], row["pitch_rad"], row["height_m"]]) - requested[2:])
                    / [.524, .262, .085]))
                state, metrics, vy = model.solve_trim(
                    requested, [nearby["joint_positions_rad"], NEUTRAL[LEGS]])
                boundary.append(dict(index=index, mu=mu, command=requested.tolist(),
                                     classification="admissible_trim" if metrics["admissible"] else "unresolved",
                                     vy_body_m_s=float(vy), legs_rad=state["qpos"][model.qids[LEGS]].tolist(),
                                     **metrics))
            print(f"[VALIDATION_SIM] mu={mu:g}: {len(boundary)-count} coupled command probes", flush=True)
    payload = dict(execution_domain="VALIDATION_SIM", evidence_status="SUSPICIOUS",
                   actor_sha256=ACTOR_SHA, static_sha256=digest(args.static), robot_sha256=digest(ROBOT_XML),
                   solver=mj.__version__, contact="ideal spherical point, flat ground",
                   analysis="relative equilibrium only, no rollouts or transient certification",
                   cases=output, boundary=boundary)
    with args.output.open("x") as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
