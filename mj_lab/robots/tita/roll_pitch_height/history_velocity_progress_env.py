"""TRAINING_SIM: history policy with one velocity objective at every command."""

from dataclasses import dataclass, replace

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import RewardTermCfg
from mjlab.managers.command_manager import CommandTerm
from mjlab.utils.lab_api.math import quat_apply_inverse

from ..common import mdp
from ..common.history_observation import FRAME_DIM, HISTORY_LAGS, PolicyHistory, scales
from ..common.robot_cfg import JOINTS
from .history_env import JOINT_ORDER, LEG_ORDER, HistoryPolicyState, TitaHistoryEnvCfg


TASK = "flat_history_velocity_progress"
SCHEMA = "tita_history_velocity_progress_v1"
ACTOR_DIM = FRAME_DIM * len(HISTORY_LAGS)
CRITIC_DIM = ACTOR_DIM + 4
WIDTHS = (.10, .08, .12)
WEIGHTS = (.020, .005, .010)


@dataclass(kw_only=True)
class TrackingVelocityCommandCfg(mdp.VelocityCommandCfg):
    def build(self, env):
        return TrackingVelocityCommand(self, env)


class TrackingVelocityCommand(mdp.VelocityCommand):
    """Reuse Phase 1 command sampling and timing, with only sensor bias state."""

    def __init__(self, cfg, env):
        CommandTerm.__init__(self, cfg, env)
        self.target = torch.zeros(self.num_envs, 3, device=self.device)
        self._command = torch.zeros_like(self.target)
        self.gravity_bias = torch.zeros_like(self.target)
        self.angular_bias = torch.zeros_like(self.target)
        self.joint_bias = torch.zeros(self.num_envs, 8, device=self.device)
        self._dt = 0.
        self.metrics["error_vel_xy"] = self.target.new_zeros(self.num_envs)
        self.metrics["error_vel_yaw"] = self.target.new_zeros(self.num_envs)

    def reset(self, env_ids):
        result = CommandTerm.reset(self, env_ids)
        self._command[env_ids] = 0.
        for buffer, width in ((self.gravity_bias, .05), (self.angular_bias, .05),
                              (self.joint_bias, .02)):
            buffer[env_ids] = torch.empty_like(buffer[env_ids]).uniform_(-width, width) if self.cfg.sensor_bias else 0.
        return result

    def update_stop_state(self, env_ids=None):
        pass


def progress_rate(before, after, command, widths, dt):
    def score(state):
        return (1. + ((state - command) / widths).square()).reciprocal()
    return (score(after) - score(before)) / dt


def tracking_progress(env, axis):
    return env.velocity_progress_rate[:, axis]


class TitaHistoryVelocityProgressEnvCfg(TitaHistoryEnvCfg):
    history_schema = SCHEMA

    def __init__(self, num_envs=4096, play=False):
        super().__init__(num_envs, play)
        old_velocity = self.commands["base_velocity"]
        self.commands["base_velocity"] = TrackingVelocityCommandCfg(**vars(replace(
            old_velocity, stop_state_after_pose=False
        )))
        for group in self.observations.values():
            for name in ("wheel_position_error", "heading_error", "heading_drift_error"):
                group.terms.pop(name, None)
        del self.rewards["history_hold_position"]
        del self.rewards["history_hold_heading"]
        for axis, (name, weight) in enumerate(zip(("vx", "vy", "yaw"), WEIGHTS)):
            self.rewards[f"progress_{name}"] = RewardTermCfg(
                func=tracking_progress, weight=weight, params={"axis": axis}
            )


class VelocityProgressHistory:
    commands = HistoryPolicyState.commands

    def __init__(self, env):
        self.env = env
        frame = torch.zeros((env.num_envs, FRAME_DIM), device=env.device)
        self.ring = PolicyHistory(frame)
        self.rows = self.ring.rows
        self.joint_ids = [env.scene["robot"].joint_names.index(name) for name in JOINTS]
        self.script = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.sign = frame.new_ones(env.num_envs)
        self.script_pose = frame.new_zeros((env.num_envs, 3))
        self.pose_rate = frame.new_tensor((.15, .15, .02)) * env.step_dt

    def observe(self, raw, rows, previous, reset=False):
        env = self.env
        d = mdp.data(env)
        sampled = raw["policy"][rows]
        command = self.commands(rows, reset)
        center, scale = scales(command)
        frame = torch.cat((sampled[:, :6], sampled[:, 9:17][:, LEG_ORDER],
                           sampled[:, 17:25][:, JOINT_ORDER], previous[rows],
                           (command - center) / scale), -1).clamp(-10., 10.)
        tick = env.episode_length_buf[rows]
        if reset:
            self.ring.reset(rows, tick, frame)
        else:
            self.ring.frames[rows, tick % self.ring.frames.shape[1]] = frame
            self.ring.last_tick[rows] = tick

        actor = self.ring.actor(frame.new_empty((env.num_envs, 0)))
        height = d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        privileged = torch.cat((d.root_link_lin_vel_b / 1.5, ((height - .335) / .085)[:, None]), -1)
        return {"policy": actor, "critic": torch.cat((actor, privileged.clamp(-10., 10.)), -1)}


class VelocityProgressEnv(ManagerBasedRlEnv):
    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        d = mdp.data(self)
        self._free_q = d.indexing.free_joint_q_adr[3:7]
        self._free_v = d.indexing.free_joint_v_adr
        self._progress_widths = d.data.qvel.new_tensor(WIDTHS)
        self.velocity_progress_rate = torch.zeros((self.num_envs, 3), device=self.device)
        compute_reward = self.reward_manager.compute

        def compute(dt):
            # Runs after decimation, before events, command resampling or reset.
            self.velocity_progress_rate = progress_rate(
                self._speed_before, self.body_speed(), self._command_before, self._progress_widths, dt
            )
            return compute_reward(dt)

        self.reward_manager.compute = compute

    def body_speed(self):
        data = mdp.data(self).data
        q = data.qpos[:, self._free_q]
        v = data.qvel[:, self._free_v]
        linear = quat_apply_inverse(q, v[:, :3])
        return torch.cat((linear[:, :2], v[:, 5:6]), -1)

    def progress_metrics(self, normalizer):
        terms = self.reward_manager.active_terms
        suffixes = ("vx", "vy", "yaw")
        progress = [terms.index(f"progress_{axis}") for axis in suffixes]
        speed = [terms.index(f"history_{axis}") for axis in suffixes]
        term_values = self.reward_manager._step_reward * self.step_dt
        axes = term_values[:, progress]
        absolute = axes.sum(dim=-1).abs()
        old = term_values[:, speed].sum(dim=-1)
        statistics = {
            "progress_abs_p95": torch.quantile(absolute, .95),
            "progress_abs_max": absolute.max(),
            "progress_axis_abs_sum_mean": axes.abs().sum(dim=-1).mean(),
            "progress_normalized_abs_p95": torch.quantile(normalizer.normalize_rewards(absolute), .95),
            "absolute_speed_reward_mean": old.mean(),
            "action_rate_rms": ((self.action_manager.action - self.action_manager.prev_action).square().mean()).sqrt(),
        }
        statistics.update({f"progress_{axis}_mean": mean for axis, mean in zip(suffixes, axes.mean(dim=0))})
        return {name: float(value) for name, value in statistics.items()}

    def step(self, action):
        self._speed_before = self.body_speed()
        self._command_before = mdp.velocity(self).command.clone()
        return super().step(action)
