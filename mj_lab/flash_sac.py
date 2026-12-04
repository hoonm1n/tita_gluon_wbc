"""TRAINING_SIM: mjlab adapter using the existing, unmodified FlashSAC learner."""

from pathlib import Path
import sys

import torch

SHARED = Path(__file__).resolve().parents[1] / "isaac_lab/ddt_lab/scripts/flash_sac"
sys.path.insert(0, str(SHARED))
import runtime  # noqa: E402

def make_native_env(cfg, **kwargs):
    from mjlab.envs import ManagerBasedRlEnv

    if getattr(cfg, "history_schema", None) is not None:
        from .robots.tita.roll_pitch_height.history_velocity_progress_env import SCHEMA, VelocityProgressEnv
        if cfg.history_schema == SCHEMA:
            if hasattr(cfg, "pd_period_s"):
                from .robots.tita.roll_pitch_height.history_pd500_env import HistoryPd500Env
                return HistoryPd500Env(cfg, **kwargs)
            return VelocityProgressEnv(cfg, **kwargs)
    return ManagerBasedRlEnv(cfg, **kwargs)


class TitaFlashSACEnv:
    def __init__(self, env, action_gain_negative=None, action_gain_positive=None):
        if env.cfg.auto_reset:
            raise ValueError("mjlab FlashSAC requires auto_reset=False for terminal observations")
        self.env, self.num_envs = env, env.num_envs
        self.device = torch.device(env.device)
        self.action_dim = env.action_manager.total_action_dim
        self.history = None
        if getattr(env.cfg, "history_schema", None):
            from .robots.tita.roll_pitch_height.history_env import HistoryPolicyState
            from .robots.tita.roll_pitch_height.history_velocity_progress_env import VelocityProgressEnv, VelocityProgressHistory
            if isinstance(env, VelocityProgressEnv):
                self.history = VelocityProgressHistory(env)
            else:
                self.history = env.history_policy_state = HistoryPolicyState(env)
            self.previous = torch.zeros((self.num_envs, self.action_dim), device=self.device)
        obs, _ = self._reset_observations()
        self.actor_obs_dim, self.critic_obs_dim = obs["policy"].shape[1], obs["critic"].shape[1]
        defaults = runtime.load_default_runner_cfg()
        for name, value in (("action_gain_negative", action_gain_negative), ("action_gain_positive", action_gain_positive)):
            values = tuple(getattr(defaults, name) if value is None else value)
            gains = torch.tensor(values, device=self.device)
            if gains.shape != (self.action_dim,) or not torch.isfinite(gains).all() or not (gains > 0).all():
                raise ValueError(f"Invalid {name}")
            setattr(self, name, values)
            setattr(self, "_" + name, gains)

    @staticmethod
    def _pack(obs):
        packed = torch.cat((obs["policy"], obs["critic"]), dim=1).detach().clone()
        if not torch.isfinite(packed).all():
            raise ValueError("Non-finite observations")
        return packed

    def _reset_observations(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if self.history is not None:
            rows = kwargs.get("env_ids")
            rows = self.history.rows if rows is None else rows
            self.previous[rows] = 0.
            obs = self.history.observe(obs, rows, self.previous, reset=True)
        return obs, info

    def reset(self, **kwargs):
        return self._pack(self._reset_observations(**kwargs)[0])

    def step(self, actions):
        if actions.shape != (self.num_envs, self.action_dim) or not torch.isfinite(actions).all():
            raise ValueError("Invalid normalized actions")
        normalized = actions.detach().to(self.device).clamp(-1., 1.)
        applied = normalized * torch.where(normalized >= 0, self._action_gain_positive, self._action_gain_negative)
        obs, reward, terminated, truncated, info = self.env.step(applied)
        if self.history is not None:
            self.previous.copy_(normalized)
            obs = self.history.observe(obs, self.history.rows, self.previous)
        reward, terminated, truncated = reward.clone(), terminated.clone(), truncated.clone()
        if not torch.isfinite(reward).all():
            raise ValueError("Non-finite rewards")
        replay_next = self._pack(obs)
        ids = (terminated | truncated).nonzero(as_tuple=False).flatten()
        # Snapshot all returned data before managers overwrite their reset buffers.
        info = {**info, "log": dict(info.get("log", {}))}
        if len(ids):
            obs, reset_info = self._reset_observations(env_ids=ids)
            info["log"].update(reset_info.get("log", {}))
            # A native observation recomputation can draw fresh noise for all
            # rows. Preserve the original transition's non-reset observations.
            next_obs = replay_next.clone()
            next_obs[ids] = self._pack(obs)[ids]
        else:
            next_obs = replay_next.clone()
        return next_obs, replay_next, reward, terminated, truncated, info

    def close(self):
        self.env.close()
