"""VALIDATION_SIM / TRAINING_SIM. CP0 fixed checkpoint and rate-only scenarios."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

import evaluate_velocity_prioritized_stop as stop
from report_posture_phase1 import csv_save

RATES = (.15, .15, .02)
POSE = (0., 0., .335)
HIGH = (0., 0., .370)
COMBINED = (np.deg2rad(10), np.deg2rad(5), .370)
STOP = (0., 0.)
CURVE = (.8, .8)
CURVE_RIGHT = (.8, -.8)
VARIANTS = ('legacy', 'slow', 'pause')


def case_defs():
    segment = stop.ctrl.segment
    return {
        'posture_only': [segment(10, CURVE), segment(50, CURVE, HIGH)],
        'speed_only': [segment(10, STOP, HIGH), segment(50, CURVE, HIGH)],
        'combined_step': [segment(10), segment(50, CURVE, COMBINED)],
        'reverse_step': [segment(10, (.8, 0)), segment(50, (-.8, 0), HIGH)],
        'curve_mirror': [segment(10, CURVE), segment(50, CURVE_RIGHT, COMBINED)],
        'speed_then_pose': [segment(10), segment(2, CURVE), segment(48, CURVE, COMBINED)],
        'pose_then_speed': [segment(10), segment(2, STOP, COMBINED), segment(48, CURVE, COMBINED)],
    }


def sim_job(job):
    folder, checkpoint, case, solver, fixed, schedule = job
    original_drive = stop.ctrl.drive
    previous = None
    remaining = 0

    def drive(node, t, segments, variant, last, phase):
        nonlocal previous, remaining
        original_drive(node, t, segments, variant, last, phase)
        current = node.requested_command.copy()
        if previous is not None and not np.array_equal(current, previous):
            remaining = 25
        rate = 0.5 if schedule == 'slow' else 0 if schedule == 'pause' and remaining else 1.
        node.pose_rates = np.asarray(RATES, dtype=np.float32)*rate
        remaining = max(0, remaining-1)
        previous = current

    stop.run_sim(folder, checkpoint, case, solver, fixed, case_defs(), drive)


def native_job(out, checkpoint, initial, schedule):
    import native_posture_phase1 as old
    import evaluate_native_posture_followup as follow
    from mj_lab.robots.tita.roll_pitch_height.flat_env_roll_pitch_height_cfg import RollPitchHeightCommand

    update = RollPitchHeightCommand._update_command

    def adapted(self, env_ids=None):
        import torch

        v = self._env.command_manager.get_term('base_velocity')
        ids = slice(None) if env_ids is None else env_ids
        real_tick = self._dt
        dt = real_tick[ids] if torch.is_tensor(real_tick) else real_tick
        if not hasattr(self, 'cp_previous'):
            self.cp_previous = v.target.clone()
            self.cp_pause = torch.zeros_like(v.target[:, 0])
        previous = self.cp_previous[ids]
        pause = self.cp_pause[ids]
        command = v.target[ids]
        changed = (command != previous).any(1)
        pause = torch.where(changed & (dt > 0), .5, pause)
        scale = 0.5 if schedule == 'slow' else (pause <= 1e-7)[:, None] if schedule == 'pause' else 1.
        with patch.object(self, '_rates', self._rates * scale):
            update(self, env_ids)
        self.cp_pause[ids] = torch.where(dt + torch.zeros_like(pause) > 0,
                                          (pause-dt).clamp_min(0), 0.)
        self.cp_previous[ids] = command

    definitions = case_defs()
    with patch.object(old, 'case_sets', return_value=(definitions, {'screen': list(definitions)})),             patch.object(RollPitchHeightCommand, '_update_command', adapted):
        follow.evaluate(out, checkpoint, initial)


def score_pose(request, applied, actual, dt=.02):
    changes = np.flatnonzero(np.r_[True, (np.abs(np.diff(request[:, 3:], axis=0)) > 1e-6).any(1)])
    for start, end in zip(changes, np.r_[changes[1:], len(request)]):
        step = np.abs(request[start, 3:]-(applied[start-1, 3:] if start else POSE))
        requested = step > 1e-6
        if not requested.any():
            continue
        t0 = float(np.max(step/np.asarray(RATES)))
        band = np.maximum(np.array([np.deg2rad(.5), np.deg2rad(.5), .005]), .05*step)
        err = actual[start:end, 3:]-request[start:end, 3:]
        err[:, :2] = np.arctan2(np.sin(err[:, :2]), np.cos(err[:, :2]))
        applies = np.flatnonzero(np.all(np.abs(applied[start:end, 3:]-request[start:end, 3:]) <= 1e-6, axis=1))
        inside = (np.abs(err[:, requested]) <= band[requested]).all(1)
        previous_speed = np.vstack((np.zeros((1, 3)), request[:-1, :3]))
        speed_changes = (np.abs(request[:, :3]-previous_speed) > 1e-6).any(1)
        speed_steps = np.where(speed_changes[:, None], np.abs(request[:, :3]-previous_speed), 0.)
        previous_event = np.maximum.accumulate(np.where(speed_changes, np.arange(len(request)), 0))
        speed_band = np.maximum(.02, .05*speed_steps[previous_event[start:end]])
        speed_error = np.abs(actual[start:end, :3]-request[start:end, :3])
        speed = (speed_error <= speed_band).all(1)
        hold = round(1/dt)

        def confirmation(mask):
            if len(mask) < hold:
                return None
            segments = np.flatnonzero(np.convolve(mask, np.ones(hold), 'valid') == hold)
            return None if not len(segments) else (int(segments[0])+hold)*dt

        pose_time = confirmation(inside)
        joint_time = confirmation(inside & speed)
        reach = (int(applies[0])+1)*dt if len(applies) else None
        horizon = (end-start)*dt
        extra = {}
        for index, key in enumerate(('vx', 'vy', 'wz')):
            extra[f'{key}_first2_mae'] = speed_error[:round(2/dt), index].mean()
            extra[f'{key}_last10_mae'] = speed_error[-round(10/dt):, index].mean()
        yield dict(start_s=start*dt, horizon_s=horizon, T0=t0, reference_s=reach,
                   reference_deadline=2*t0+.5,
                   reference_on_time=reach is not None and reach<=2*t0+.5+1e-8,
                   pose_settle_s=pose_time, pose_deadline=3*t0+1.5,
                   pose_on_time=pose_time is not None and pose_time<=3*t0+1.5+1e-8,
                   joint_settle_s=joint_time, last_10_height_mae_m=np.abs(err[-round(10/dt):, 2]).mean(),
                   simultaneous_dwell=(inside & speed).mean(), **extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('sim', 'native', 'score'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--checkpoint', type=Path, default=stop.B0)
    parser.add_argument('--initial', type=Path)
    parser.add_argument('--fixed-observation', action='store_true')
    args = parser.parse_args()
    root = args.output
    if args.task == 'sim':
        jobs = [(root/rate/domain/case, args.checkpoint.resolve(), case, variant, args.fixed_observation, rate)
                for rate in VARIANTS
                for domain, variant in (('sim100', 'baseline'), ('sim1', 'impratio=1'))
                for case in case_defs() if not (root/rate/domain/case/'manifest.json').exists()]
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(sim_job, jobs))
    elif args.task == 'native':
        for schedule in VARIANTS:
            native_job(root/schedule/'native', args.checkpoint, args.initial, schedule)
    else:
        poses = []
        for schedule in VARIANTS:
            for domain in ('sim100', 'sim1'):
                for case in case_defs():
                    with np.load(root/schedule/domain/case/'policy.npz') as data:
                        for row in score_pose(data['requested'], data['command_applied'],
                                              data['body_gt'][:, [0,1,5,6,7,9]]):
                            poses.append(dict(schedule=schedule, domain=domain, case=case, **row))
            path = root/schedule/'native/rollout.npz'
            if path.exists():
                with np.load(path) as data:
                    for i, case in enumerate(data['names']):
                        failure = data['first_failure'][i]
                        end = None if failure<0 else int(failure)
                        frames = data['frames'][:end, i]
                        for row in score_pose(data['requested'][:end,i], frames[:,:6], frames[:,6:12]):
                            poses.append(dict(schedule=schedule, domain='native', case=case, **row))
        csv_save(root/'posture_deadlines.csv', poses)


if __name__ == '__main__':
    main()
