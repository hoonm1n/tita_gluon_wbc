"""TRAINING_SIM. Paired posture-command exposure with the original stop contract."""
import argparse
from contextlib import ExitStack
from copy import copy
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from unittest.mock import patch

import train_posture_phase1 as phase1
import torch
from mj_lab.robots.tita.roll_pitch_height.flat_env_roll_pitch_height_cfg import (
    RollPitchHeightCommand, RollPitchHeightCommandCfg,
)

mdp = phase1.mdp

# Each env has its own counter so resets in other worlds do not move its stream.
def indexed_uniform(ids, counter, seed, stream, field):
    x = ((ids.long()+1)*73856093 + (counter+1)*19349663
         + seed*83492791 + stream*68209213 + field*192178043) & 0xffffffff
    x = ((x ^ (x >> 16))*0x45d9f3b) & 0xffffffff
    x = ((x ^ (x >> 16))*0x45d9f3b) & 0xffffffff
    x = x ^ (x >> 16)
    return (x >> 8).float() / 16777216.


class IndexedCommands:
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.draw_counter = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)

    def uniform(self, ids, field, bounds=(0., 1.)):
        u = indexed_uniform(ids, self.draw_counter[ids], self.cfg.command_seed, self.stream, field)
        return bounds[0]+(bounds[1]-bounds[0])*u

    def _resample(self, ids):
        if not len(ids):
            return
        self.time_left[ids] = self.uniform(ids, 0, self.cfg.resampling_time_range)
        self._resample_command(ids)
        self.command_counter[ids] += 1
        self.draw_counter[ids] += 1


class PairedVelocity(IndexedCommands, mdp.VelocityCommand):
    stream = 1

    def _resample_command(self, ids):
        if self.cfg.stratified:
            controlled = ids >= self.num_envs//2
        else:
            controlled = torch.zeros_like(ids, dtype=torch.bool)
        mode = (ids - self.num_envs//2) % 9
        forward = (mode == 0) | (mode == 4) | (mode == 5)
        reverse = (mode == 1) | (mode == 6) | (mode == 7)
        left = (mode == 2) | (mode == 4) | (mode == 6)
        right = (mode == 3) | (mode == 5) | (mode == 7)
        x = self.uniform(ids, 5, (.4, 1.2))
        w = self.uniform(ids, 6, (.4, 1.2))
        for i, bounds in enumerate((self.cfg.lin_vel_x, self.cfg.lin_vel_y, self.cfg.ang_vel_z)):
            self.target[ids, i] = self.uniform(ids, i+1, bounds)
        standing = self.uniform(ids, 4) < self.cfg.rel_standing_envs
        straight = ids < round(self.num_envs*self.cfg.rel_straight_envs)
        self.target[ids[straight], 1:] = 0.
        self.target[ids[standing & ~straight]] = 0.
        self.target[ids[controlled], 0] = (x*(forward.int()-reverse.int()))[controlled]
        self.target[ids[controlled], 2] = (w*(left.int()-right.int()))[controlled]


class PairedPose(IndexedCommands, RollPitchHeightCommand):
    stream = 2

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.accepted = torch.zeros_like(self.draw_counter)
        self.skipped = torch.zeros_like(self.draw_counter)
        self.hold_age = torch.zeros_like(self.target[:, 0])
        if cfg.joint_bonus:
            self.request_age = torch.zeros_like(self.hold_age)
            self.request_ramp = torch.zeros_like(self.hold_age)

    def reset(self, env_ids):
        self.hold_age[env_ids] = 0.
        if self.cfg.joint_bonus:
            self.request_age[env_ids] = 0.
        return super().reset(env_ids)

    def _resample_command(self, ids):
        bounds = (self.cfg.roll_range, self.cfg.pitch_range, self.cfg.height_range)
        draw = torch.stack([self.uniform(ids, axis+1, value) for axis,value in enumerate(bounds)], 1)
        nominal = self.uniform(ids, 4) < self.cfg.rel_nominal_envs
        draw[nominal] = self._nominal
        admit = torch.ones_like(nominal)
        if self.cfg.plateau:
            dt = self._env.step_dt
            ramp = ((draw-self._command[ids]).abs()/self._rates).amax(1)
            required = (torch.ceil(ramp / dt)+2)*dt + 3.
            remaining = (self._env.max_episode_length-self._env.episode_length_buf[ids])*dt
            # During reset the original pose target is redrawn from nominal.
            admit = (remaining >= required) | (self.command_counter[ids] == 0)
            self.time_left[ids] = torch.where(admit, torch.maximum(self.time_left[ids], required),
                                               remaining + 2*dt)
        if self.cfg.joint_bonus:
            self.request_age[ids] = torch.where(admit, 0., self.request_age[ids])
            self.request_ramp[ids] = torch.where(admit, ramp, self.request_ramp[ids])
        self.target[ids] = torch.where(admit[:, None], draw, self.target[ids])
        self.hold_age[ids] = torch.where(admit, 0., self.hold_age[ids])
        self.accepted[ids] += admit.long()
        self.skipped[ids] += (~admit).long()

    def _update_command(self, env_ids=None):
        super()._update_command(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        dt = self._dt[ids] if torch.is_tensor(self._dt) else self._dt
        reached = ((self.target[ids]-self.command[ids]).abs() <= 1e-6).all(1)
        self.hold_age[ids] = torch.where(reached, self.hold_age[ids]+dt, 0.)
        if self.cfg.joint_bonus:
            self.request_age[ids] += dt


@dataclass(kw_only=True)
class VelocityCfg(mdp.VelocityCommandCfg):
    command_seed: int = 42
    stratified: bool = False

    def build(self, env):
        return PairedVelocity(self, env)


@dataclass(kw_only=True)
class PoseCfg(RollPitchHeightCommandCfg):
    command_seed: int = 42
    plateau: bool = False
    joint_bonus: bool = False

    def build(self, env):
        return PairedPose(self, env)


def joint_success(velocity_error, height_error, request_age, ramp_time):
    scales = velocity_error.new_tensor([.10,.08,.10])
    squared = (velocity_error/scales).square().sum(1)+(height_error/.02).square()
    return (-squared).exp()*(request_age-ramp_time).clamp(0.,1.)


def height_velocity_bonus(env):
    pose = env.command_manager.get_term('base_pose')
    velocity = mdp.velocity(env)
    data = mdp.data(env)
    speed = torch.cat((data.root_link_lin_vel_b[:, :2],data.root_link_ang_vel_b[:,2:3]),1)
    height = data.root_link_pos_w[:,2]-env.scene.env_origins[:,2]
    return joint_success(speed-velocity.command,height-pose.target[:,2],pose.request_age,
                         pose.request_ramp)*mdp.upright(env)


def install(cfg, arm, seed, bonus_weight):
    # Import stable names for env.pkl portability.
    from train_progressive_posture import PoseCfg, VelocityCfg, height_velocity_bonus

    velocity = cfg.commands['base_velocity']
    pose = cfg.commands['base_pose']
    stratified = arm in ('height_small','height_full')
    cfg.commands['base_velocity'] = VelocityCfg(**vars(velocity), command_seed=seed, stratified=stratified)
    cfg.commands['base_pose'] = pose = PoseCfg(**vars(pose), command_seed=seed, plateau=arm != 'original',
                                              joint_bonus=bonus_weight > 0.)
    if bonus_weight:
        term = copy(cfg.rewards['base_height_l2'])
        term.func, term.params, term.weight = height_velocity_bonus, {}, bonus_weight
        cfg.rewards['height_velocity_joint_success'] = term
    if stratified:
        pose.roll_range = pose.pitch_range = (0., 0.)
        pose.height_range = (.32,.35) if arm == 'height_small' else (.27,.42)


def command_snapshot(env):
    pose = env.command_manager.get_term('base_pose')
    vel = env.command_manager.get_term('base_velocity')
    x, _, w = vel.command.T
    close_v, close_w = x.abs() <= .02, w.abs() <= .03
    height = (pose.target[:,2]-.335).abs() >= .005
    at = ((pose.target-pose.command).abs() <= 1e-6).all(1)
    held = pose.hold_age >= 3.-1e-5
    groups = {
        'stop': close_v & close_w, 'forward': (x>.02)&close_w, 'reverse': (x<-.02)&close_w,
        'left': close_v & (w>.03), 'right': close_v & (w<-.03),
        'curve_fl': (x>.02)&(w>.03), 'curve_fr': (x>.02)&(w<-.03),
        'curve_rl': (x<-.02)&(w>.03), 'curve_rr': (x<-.02)&(w<-.03),
    }
    return {name: torch.stack((m.sum(), (m&height).sum(),
                               (m&height&at).sum(), (m&height&held).sum()))
            for name,m in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('arm', choices=('original','plateau','height_small','height_full'))
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--steps',type=int,default=10000)
    parser.add_argument('--joint-bonus-weight',type=float,default=0.)
    args = parser.parse_args()
    if args.joint_bonus_weight < 0 or (args.joint_bonus_weight and args.arm == 'original'):
        parser.error('Use a nonnegative joint bonus with a plateau generator')
    out = args.output.resolve()
    train = phase1.train
    original = train.main

    def launch():
        config = train.TitaFlatRollPitchHeightEnvCfg
        wrapped_env = train.TitaFlashSACEnv
        save_checkpoint = train.save_checkpoint

        def factory(num_envs):
            cfg = config(num_envs)
            install(cfg,args.arm,args.seed,args.joint_bonus_weight)
            return cfg

        def save_for_promotion(env, agent, cfg, output, task, step):
            directory, meta = save_checkpoint(env, agent, cfg, output, task, step)
            if args.arm == 'height_small':
                agent.save_replay_buffer(str(directory))
                meta['replay_saved'] = True
                train.runtime.write_json(directory/'ddt.json', meta)
            return directory, meta

        class ExposureEnv(wrapped_env):
            def step(self, action):
                tick = self.tick+1
                if tick == 1 or tick % 100 == 0:
                    pose = self.env.command_manager.get_term('base_pose')
                    groups = command_snapshot(self.env)
                    totals = torch.stack((pose.accepted.sum(), pose.skipped.sum())).tolist()
                    row = dict(step=tick, columns=['ticks','height_requested','height_at_reference','height_held_3s'],
                               groups={k:v.tolist() for k,v in groups.items()}, accepted=totals[0], skipped=totals[1])
                    exposure.write(json.dumps(row)+'\n')
                    exposure.flush()
                return super().step(action)

        sys.argv[sys.argv.index('--steps')+1] = str(args.steps)
        sys.argv[sys.argv.index('--save_every')+1] = str(min(2500,args.steps))
        sys.argv[sys.argv.index('--run_name')+1] = f'posture_{args.arm}_s{args.seed}'
        phase1.write(out/'curriculum_protocol.json', dict(arm=args.arm, seed=args.seed, steps=args.steps,
                     parent_sha256=phase1.digest(phase1.PARENT/'actor.pt'), original_stop_contract=True,
                     weight=(-10,-5), rate=(.15,.15,.02), joint_bonus_weight=args.joint_bonus_weight, argv=sys.argv[1:],
                     launcher_sha256=phase1.digest(Path(__file__))))
        with ExitStack() as stack:
            exposure = stack.enter_context((out/'exposure.jsonl').open('x'))
            stack.enter_context(patch.object(train,'REPO_ROOT',out))
            stack.enter_context(patch.object(train,'TitaFlatRollPitchHeightEnvCfg',factory))
            stack.enter_context(patch.object(train,'TitaFlashSACEnv',ExposureEnv))
            stack.enter_context(patch.object(train,'save_checkpoint',save_for_promotion))
            original()

    with patch.object(train,'main',launch), patch.object(phase1,'ARMS',{'posture':(-10,-5)}), \
         patch.object(sys,'argv',[sys.argv[0],str(out),'posture',str(args.seed)]):
        phase1.main()


if __name__ == '__main__':
    main()
