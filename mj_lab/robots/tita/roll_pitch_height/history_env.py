"""TRAINING_SIM: simulation state used by the history policy."""

import math

import torch
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.utils.lab_api.math import euler_xyz_from_quat, wrap_to_pi

from ..common import mdp
from ..common.history_observation import FRAME_DIM, HISTORY_LAGS, PolicyHistory
from ..common.robot_cfg import JOINTS
from .flat_env_roll_pitch_height_cfg import TitaFlatRollPitchHeightEnvCfg


SCHEMA = "tita_history_v1"
ACTOR_DIM = FRAME_DIM * len(HISTORY_LAGS) + 2
CRITIC_DIM = ACTOR_DIM + 10
LEG_ORDER = (0, 2, 4, 1, 3, 5)
JOINT_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)


def tracking(env, axis, width):
    d = mdp.data(env)
    velocity = env.command_manager.get_command("base_velocity")
    pose = env.command_manager.get_command("base_pose")
    if axis < 2:
        error = d.root_link_lin_vel_b[:, axis] - velocity[:, axis]
    elif axis == 2:
        error = d.root_link_ang_vel_b[:, 2] - velocity[:, 2]
    elif axis == 3:
        error = d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2] - pose[:, 2]
    else:
        angle = euler_xyz_from_quat(d.root_link_quat_w)[axis - 4]
        error = wrap_to_pi(angle - pose[:, axis - 4])
    return mdp.upright(env) / (1 + (error / width).square())


def hold_reward(env, axis):
    state = env.history_policy_state
    xy, heading = state.anchor_error()
    error = xy.norm(dim=-1) / .05 if axis == 0 else heading / math.radians(3)
    return (state.mode == 2) * mdp.upright(env) / (1 + error.square())


class TitaHistoryEnvCfg(TitaFlatRollPitchHeightEnvCfg):
    history_schema = SCHEMA
    scripted_fraction = .30

    def __init__(self, num_envs=4096, play=False):
        super().__init__(num_envs, play)
        self.episode_length_s = 40.
        velocity = self.commands["base_velocity"]
        velocity.wheel_error_velocity_thresholds = None
        velocity.wheel_error_moving_anchor = False
        for name in ("track_lin_vel_xy_exp", "track_lin_vel_xy_exp_2", "track_lin_vel_xy_exp_3",
                     "track_ang_vel_z_exp", "flat_orientation_l2", "base_height_l2",
                     "zero_command_position_drift", "zero_command_wheel_action", "zero_command_heading_drift"):
            del self.rewards[name]
        for axis, (name, weight, width) in enumerate(zip(
                ("vx", "vy", "yaw", "height", "roll", "pitch"),
                (2., .5, 1., 1., .5, .5), (.10, .08, .12, .020, math.pi/60, math.pi/60))):
            self.rewards[f"history_{name}"] = RewardTermCfg(func=tracking, weight=weight,
                                                           params={"axis": axis, "width": width})
        for axis, name in enumerate(("position", "heading")):
            self.rewards[f"history_hold_{name}"] = RewardTermCfg(func=hold_reward, weight=1.,
                                                                 params={"axis": axis})


class TitaHistoryEstimatorEnvCfg(TitaHistoryEnvCfg):
    history_actor_arch = "tita_history_estimator_v1"
    state_estimation_weight = .10

    def __init__(self, num_envs=4096, play=False):
        super().__init__(num_envs, play)
        if not play:
            for name, joints in (("wheel_armature", ".*_leg_4"), ("leg_armature", ".*_leg_[123]")):
                self.events[name] = EventTermCfg(
                    func=dr.joint_armature, mode="startup", params={
                        "ranges": (0., .01), "shared_random": True,
                        "asset_cfg": SceneEntityCfg("robot", joint_names=joints),
                    })


class HistoryPolicyState:
    def __init__(self, env):
        self.env = env
        frame = torch.zeros((env.num_envs, FRAME_DIM), device=env.device)
        self.ring = PolicyHistory(frame)
        self.rows = self.ring.rows
        self.joint_ids = [env.scene["robot"].joint_names.index(name) for name in JOINTS]
        self.mode = self.rows.new_zeros(env.num_envs)
        self.neutral_ticks = torch.zeros_like(self.mode)
        self.dwell = torch.zeros_like(self.mode)
        self.script = torch.zeros_like(self.mode)
        self.sign = frame.new_ones(env.num_envs)
        self.angles = frame.new_zeros((env.num_envs, 6, 2))
        self.previous_angle = frame.new_zeros((env.num_envs, 2))
        self.unwrapped = torch.zeros_like(self.previous_angle)
        self.stop_error = torch.zeros_like(self.previous_angle)
        self.anchor_xy = torch.zeros_like(self.previous_angle)
        self.anchor_yaw = frame.new_zeros(env.num_envs)
        self.script_pose = frame.new_zeros((env.num_envs, 3))
        self.pose_rate = frame.new_tensor((.15, .15, .02)) * env.step_dt

    def anchor_error(self):
        d = mdp.data(self.env)
        delta = d.root_link_pos_w[:, :2] - self.anchor_xy
        cx, sx = self.anchor_yaw.cos(), self.anchor_yaw.sin()
        xy = torch.stack((cx * delta[:, 0] + sx * delta[:, 1],
                          -sx * delta[:, 0] + cx * delta[:, 1]), -1)
        return (torch.where((self.mode == 2)[:, None], xy, 0.),
                torch.where(self.mode == 2, wrap_to_pi(d.heading_w - self.anchor_yaw), 0.))

    def commands(self, rows, reset):
        env = self.env
        velocity = env.command_manager.get_command("base_velocity")
        pose = env.command_manager.get_command("base_pose")
        if reset:
            draw = torch.rand(len(rows), device=env.device)
            self.script[rows] = torch.where(draw < env.cfg.scripted_fraction,
                                            torch.randint(1, 7, draw.shape, device=env.device), 0)
            self.sign[rows] = torch.where(torch.rand_like(draw) < .5, -1., 1.)
            self.script_pose[rows] = pose.new_tensor((0., 0., .335))
        scripted = rows[self.script[rows] != 0]
        case = self.script[scripted]
        t = env.episode_length_buf[scripted]
        sign = self.sign[scripted]
        moving = (t >= 100) & (t < 1000)
        vx = .8 * sign * moving * ((case == 2) | (case >= 4))
        vx = torch.where((case == 5) & (t >= 350) & (t < 600), -vx, vx)
        vx = torch.where((case == 5) & (t >= 600) & (t < 750), 0., vx)
        wz = .8 * sign * moving * ((case == 3) | (case == 4) | (case == 6))
        velocity[scripted] = torch.stack((vx, torch.zeros_like(vx), wz), -1)
        posture = (t >= 200) & (t < 700) & ((case == 1) | (case == 4))
        goal = torch.stack((sign * posture * math.radians(10), sign * posture * math.radians(5),
                            .335 + sign * posture * .035), -1)
        applied = self.script_pose[scripted]
        applied = applied + (goal - applied).clamp(-self.pose_rate, self.pose_rate)
        self.script_pose[scripted] = pose[scripted] = applied
        return torch.cat((velocity[rows][:, (0, 2)], pose[rows]), -1)

    def observe(self, raw, rows, previous, reset=False):
        env = self.env
        d = mdp.data(env)
        # These fields are the existing noisy policy observations, sampled once.
        sampled = raw["policy"][rows]
        command = self.commands(rows, reset)
        center = sampled.new_tensor((0., 0., 0., 0., .335))
        scale = sampled.new_tensor((1.5, 3., .524, .262, .085))
        frame = torch.cat((sampled[:, :6], sampled[:, 9:17][:, LEG_ORDER],
                           sampled[:, 17:25][:, JOINT_ORDER], previous[rows],
                           (command - center) / scale), -1).clamp(-10., 10.)
        tick = env.episode_length_buf[rows]
        if reset:
            self.ring.reset(rows, tick, frame)
        else:
            # The wrapper updates exactly once per step. Avoid per-step GPU sync.
            self.ring.frames[rows, tick % self.ring.frames.shape[1]] = frame
            self.ring.last_tick[rows] = tick

        self.update_stop(rows, tick, sampled, command, reset)
        actor = self.ring.actor(torch.asinh(self.stop_error / .05))
        xy, yaw = self.anchor_error()
        height = d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        privileged = torch.cat((d.root_link_lin_vel_b / 1.5, ((height - .335) / .085)[:, None],
                               torch.asinh(xy / .05), torch.asinh(yaw[:, None] / .05),
                               self.mode[:, None] / 2, self.dwell[:, None] / 10,
                               self.neutral_ticks[:, None] / 75), -1).clamp(-10., 10.)
        return {"policy": actor, "critic": torch.cat((actor, privileged), -1)}

    def update_stop(self, rows, tick, sampled, command, reset):
        d = mdp.data(self.env)
        gravity, gyro = sampled[:, 3:6], sampled[:, :3] * 4
        pitch = gravity[:, 0].clamp(-1, 1).asin()
        q = d.joint_pos[rows][:, self.joint_ids]
        relative = sampled[:, 9:17][:, LEG_ORDER] + d.default_joint_pos[rows][:, self.joint_ids][:, (0, 1, 2, 4, 5, 6)]
        # Use the sensor-equivalent wheel encoder position and noisy leg angles.
        wheel = q[:, (3, 7)] + relative[:, (1, 4)] + relative[:, (2, 5)] + pitch[:, None]
        neutral = (command[:, :2] == 0.).all(-1)
        yaw_rate = ((-gravity[:, 1] * gyro[:, 1] - gravity[:, 2] * gyro[:, 2])
                    / (1 - gravity[:, 0].square()).clamp_min(.01))
        yaw_rate += mdp.velocity(self.env).gyro_bias[rows]
        if reset:
            self.previous_angle[rows] = wheel
            self.unwrapped[rows] = 0.
            self.angles[rows] = 0.
            self.mode[rows] = 0
            self.neutral_ticks[rows] = 0
            self.dwell[rows] = 0
            self.stop_error[rows] = 0.
            settled = neutral
            delta = torch.zeros_like(wheel)
        else:
            delta = wrap_to_pi(wheel - self.previous_angle[rows])
            self.unwrapped[rows] += delta
            radius = .0925 * mdp.velocity(self.env).radius_scale[rows, None]
            travel = (self.unwrapped[rows] - self.angles[rows, (tick - 5) % 6]) * radius
            slow = (tick >= 5) & (travel.abs() < .01).all(-1) & (gyro[:, 2].abs() < .15)
            self.dwell[rows] = torch.where(neutral & slow, (self.dwell[rows] + 1).clamp(max=10), 0)
            self.neutral_ticks[rows] = torch.where(neutral, (self.neutral_ticks[rows] + 1).clamp(max=75), 0)
            settled = (self.dwell[rows] >= 10) | (self.neutral_ticks[rows] >= 75)
            self.angles[rows, tick % 6] = self.unwrapped[rows]
            self.previous_angle[rows] = wheel
        holding = neutral & (self.mode[rows] == 2)
        acquire = neutral & ~holding & settled
        displacement = delta.mean(-1) * .0925 * mdp.velocity(self.env).radius_scale[rows]
        increment = torch.stack((displacement, yaw_rate * self.env.step_dt), -1)
        self.stop_error[rows] = torch.where(holding[:, None], self.stop_error[rows] + increment, 0.)
        self.anchor_xy[rows] = torch.where(acquire[:, None], d.root_link_pos_w[rows, :2], self.anchor_xy[rows])
        self.anchor_yaw[rows] = torch.where(acquire, d.heading_w[rows], self.anchor_yaw[rows])
        self.mode[rows] = torch.where(neutral, torch.where(holding | acquire, 2, 1), 0)
