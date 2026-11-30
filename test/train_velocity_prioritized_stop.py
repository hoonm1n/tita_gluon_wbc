"""TRAINING_SIM. Isolated two-factor stop experiments using the saved 85k config."""

import argparse
from contextlib import ExitStack
from copy import copy
from dataclasses import dataclass
from pathlib import Path
import sys
from unittest.mock import patch

import train_posture_phase1 as phase1
from velocity_prioritized_stop import StopState, estimate_velocity

import torch
from mj_lab import checkpoint
from mj_lab.robots.tita.common import mdp
from mjlab.utils.lab_api.math import euler_xyz_from_quat


class StopVelocity(mdp.VelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.stop = StopState(torch, self.wheel_error)
        names = env.scene['robot'].joint_names
        self.kinematic_order = [names.index(name) for name in mdp.JOINTS]

    def reset(self, env_ids):
        result = super().reset(env_ids)
        self.stop.reset(self.wheel_error, env_ids)
        return result

    def update_stop_state(self, env_ids=None):
        super().update_stop_state(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        d = mdp.data(self._env)
        dt = self._dt if not torch.is_tensor(self._dt) else self._dt[ids]
        down = d.projected_gravity_b[ids]+self.gravity_bias[ids]
        down = down/down.norm(dim=1, keepdim=True).clamp_min(1e-6)
        gyro = d.root_link_ang_vel_b[ids]+self.angular_bias[ids]
        estimated, confidence = estimate_velocity(torch,
            (d.joint_pos[ids]+self.joint_bias[ids])[:, self.kinematic_order],
            d.joint_vel[ids][:, self.kinematic_order], down, gyro, .0925*self.radius_scale[ids])
        yaw = euler_xyz_from_quat(d.root_link_quat_w[ids])[2]
        self.stop.advance(self.target[ids], estimated, gyro[:, 2], confidence, dt,
                          d.root_link_pos_w[ids, :2], yaw, ids)


@dataclass(kw_only=True)
class StopVelocityCfg(mdp.VelocityCommandCfg):
    fixed_reward: bool = False
    fixed_observation: bool = False

    def build(self, env):
        return StopVelocity(self, env)


def stop_observation(env, kind, critic=False):
    if critic:
        raise ValueError("Fixed stop observations are actor-only")
    v = mdp.velocity(env)
    if kind == 'extension' and not v.cfg.fixed_observation:
        return v.wheel_error[:, None].expand(-1, 2)*0
    near, yaw, mode, overflow = v.stop.channels()
    if kind == 'extension':
        return torch.stack((mode, overflow), dim=1)
    if kind == 'wheel_position_error':
        return near[:, None]/5
    if kind == 'heading_error':
        return yaw[:, None]/2
    raise ValueError(kind)


def stop_reward(env, kind):
    v, d = mdp.velocity(env), mdp.data(env)
    stop = v.stop
    if kind == 'position':
        dx = d.root_link_pos_w[:, 0]-stop.x
        dy = d.root_link_pos_w[:, 1]-stop.y
        value = torch.exp(-8*torch.sqrt(dx.square()+dy.square()))
    else:
        yaw = euler_xyz_from_quat(d.root_link_quat_w)[2]
        error = torch.atan2((yaw-stop.yaw).sin(), (yaw-stop.yaw).cos())
        value = torch.exp(-5*error.abs())
    return value * (stop.mode == 2)


def install(cfg, reward, observation):
    from train_velocity_prioritized_stop import StopVelocityCfg, stop_observation, stop_reward

    cfg.commands['base_velocity'] = StopVelocityCfg(**vars(cfg.commands['base_velocity']),
                                                     fixed_reward=reward, fixed_observation=observation)
    terms = cfg.observations['policy'].terms
    near = next(t for t in terms.values() if t.params.get('kind') == 'wheel_position_error')
    heading = next(t for t in terms.values() if t.params.get('kind') == 'heading_error')
    extra = copy(near)
    extra.func, extra.params = stop_observation, {'kind': 'extension'}
    extra.scale = extra.clip = extra.noise = None
    terms['fixed_stop_extra'] = extra
    if observation:
        near.func = heading.func = stop_observation
    if reward:
        for label in ('position', 'heading'):
            term = cfg.rewards[f'zero_command_{label}_drift']
            term.func, term.params = stop_reward, {'kind': label}


def preserve_legacy_reward_state(env):
    # The legacy privileged yaw channel still uses the legacy reward anchor.
    # Update it at the same point in the transition, outside the new reward functions.
    compute = env.reward_manager.compute

    def with_legacy_state(dt):
        mdp.update_hold(env)
        return compute(dt)

    env.reward_manager.compute = with_legacy_state


def expand(state):
    state['embedder.w.w.weight'] = torch.nn.functional.pad(state['embedder.w.w.weight'], (0, 2))
    for term, value in (('weight', 1), ('bias', 0), ('running_mean', 0), ('running_var', 1)):
        key = 'embedder.norm.'+term
        state[key] = torch.nn.functional.pad(state[key], (0, 2), value=value)
    return state


def main():
    argp = argparse.ArgumentParser(description=__doc__)
    argp.add_argument('output', type=Path)
    argp.add_argument('arm', choices=('legacy', 'reward', 'observation', 'both'))
    argp.add_argument('--steps', type=int, default=10000)
    argp.add_argument('--seed', type=int, default=42)
    argp.add_argument('--initialization', choices=('warm', 'scratch'), default='warm')
    args = argp.parse_args()
    args.output = args.output.resolve()
    train = phase1.train
    import mjlab.envs

    original_train = train.main
    original_playback = checkpoint.playback_contract
    dimensions = train.runtime.check_dimensions
    original_env = mjlab.envs.ManagerBasedRlEnv
    change_reward = args.arm in ('both', 'reward')
    change_obs = args.arm in ('both', 'observation')

    def playback(cfg):
        base = copy(cfg)
        base.observations = dict(cfg.observations)
        policy = copy(base.observations['policy'])
        base.observations['policy'] = policy
        policy.terms = {k: v for k, v in policy.terms.items() if k != 'fixed_stop_extra'}
        value = original_playback(base)
        value['stop_contract'] = dict(version=1, fixed_reward=change_reward, fixed_observation=change_obs,
                                      extension_dim=2)
        return value

    def run():
        config = train.TitaFlatRollPitchHeightEnvCfg
        make_agent = train.runtime.make_agent

        def cfg_factory(num_envs):
            cfg = config(num_envs)
            install(cfg, change_reward, change_obs)
            return cfg

        def raw_env(cfg, **kwargs):
            env = original_env(cfg, **kwargs)
            if change_reward:
                preserve_legacy_reward_state(env)
            return env

        def check_dimensions(env, meta):
            dimensions(env, {**meta, 'actor_obs_dim': 40})

        def agent_factory(env, cfg):
            learner = make_agent(env, cfg)
            assert learner.cfg.learning_rate_decay_step == 200000
            load = learner.load
            actor = learner._actor

            def expanded_load(path, *, load_optimizer):
                assert not load_optimizer
                state = torch.load(path, map_location=env.device, weights_only=True)['network_state_dict']
                while all(k.startswith('_orig_mod.') for k in state):
                    torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state, '_orig_mod.')
                actor._checkpoint_network().load_state_dict(expand(state))

            def load_parent(path):
                with patch.object(actor, 'load', expanded_load):
                    load(path)

            learner.load = load_parent
            return learner

        sys.argv[sys.argv.index('--steps')+1] = str(args.steps)
        if args.initialization == 'scratch':
            start = sys.argv.index('--warm_start')
            del sys.argv[start:start+2]
        interval = 5000 if args.initialization == 'scratch' else 2500
        sys.argv[sys.argv.index('--save_every')+1] = str(min(interval, args.steps))
        sys.argv[sys.argv.index('--run_name')+1] = f'stop_{args.initialization}_{args.arm}_s{args.seed}'
        phase1.write(args.output/'stop_protocol.json', dict(domain='TRAINING_SIM', argv=sys.argv[1:],
                     initialization=args.initialization, fixed_reward=change_reward, fixed_observation=change_obs,
                     source=str(phase1.SOURCE), state_source_sha256=phase1.digest(
                         Path(__file__).with_name('velocity_prioritized_stop.py')),
                     trainer_sha256=phase1.digest(Path(__file__))))
        with ExitStack() as hooks:
            for obj, name, replacement in (
                (train, 'TitaFlatRollPitchHeightEnvCfg', cfg_factory),
                (train.runtime, 'check_dimensions', check_dimensions),
                (train.runtime, 'make_agent', agent_factory),
                (mjlab.envs, 'ManagerBasedRlEnv', raw_env),
                (checkpoint, 'playback_contract', playback),
                (train, 'REPO_ROOT', args.output),
            ):
                hooks.enter_context(patch.object(obj, name, replacement))
            original_train()

    with patch.object(train, 'main', run), patch.object(phase1, 'ARMS', {'stop': (-10, -5)}), patch.object(
            sys, 'argv', [sys.argv[0], str(args.output), 'stop', str(args.seed)]):
        phase1.main()


if __name__ == '__main__':
    main()
