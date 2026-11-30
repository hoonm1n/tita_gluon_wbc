"""DESKTOP_DRY_RUN. Rescore stop episodes without using the policy latch."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_posture_root_cause import (
    PHASE1, PHASE2, PHASE3, arrays, csv_save, ctrl, identifier, trace_path,
)

STOP = ("stop", "sequence", "sequence_mirror", "forward_stop", "reverse_stop",
        "left_curve_stop", "right_curve_stop")
ARMS = ("B0", "B1", "W1", "H3", "Z25", "V25")


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def score(request, applied, xy, yaw, speed, dt, first_xy, first_yaw, status, latch=None, obs=None):
    zero = (np.abs(request[:, :3]) <= 1e-6).all(axis=1)
    edges = np.diff(np.r_[False, zero, False].astype(int))
    rows = []
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        position = first_xy if start == 0 else xy[start - 1]
        heading = first_yaw if start == 0 else yaw[start - 1]
        region = slice(start, end)
        measured = speed[region]
        settled = (np.linalg.norm(measured[:, :2], axis=1) < .10) & (np.abs(measured[:, 2]) < .15)
        hold = round(.20 / dt)
        confirmations = np.flatnonzero(np.convolve(settled.astype(int), np.ones(hold, int), 'valid') == hold) if len(settled) >= hold else []
        before = xy[region] - position
        path = np.linalg.norm(np.diff(np.vstack((position, xy[region])), axis=0), axis=1)
        stop_applied = np.flatnonzero((np.abs(applied[region, :3]) <= 1e-6).all(axis=1))
        row = dict(start_s=start * dt, duration_s=(end-start)*dt, status=status,
                   from_standstill=start == 0,
                   applied_zero_s=None if not len(stop_applied) else stop_applied[0]*dt,
                   old_anchor_max_m=np.linalg.norm(before, axis=1).max(),
                   old_anchor_final_m=np.linalg.norm(before[-1]), old_path_m=path.sum(),
                   tail_vx_mae_m_s=np.abs(measured[-round(2/dt):, 0]).mean(),
                   tail_wz_mae_rad_s=np.abs(measured[-round(2/dt):, 2]).mean(),
                   policy_latch_fraction=None if latch is None else latch[region].mean(),
                   policy_wheel_max_m=None if obs is None else np.abs(obs[region, 33]).max()/5,
                   settled=bool(len(confirmations)))
        if len(confirmations):
            hit = int(confirmations[0]) + hold - 1
            later = slice(start + hit, end)
            drift = np.linalg.norm(xy[later]-xy[start + hit], axis=1)
            lost = np.flatnonzero(~settled[hit:])
            row.update(braking_s=(hit+1)*dt, braking_distance_m=np.linalg.norm(before[hit]),
                       braking_path_m=path[:hit+1].sum(),
                       braking_longitudinal_m=before[hit] @ np.array([np.cos(heading), np.sin(heading)]),
                       braking_yaw_deg=np.rad2deg(wrap(yaw[start + hit]-heading)),
                       reexit_s=None if not len(lost) else lost[0]*dt,
                       post_window_s=(len(drift)-1)*dt, post_max_m=drift.max(), post_final_m=drift[-1],
                       post_path_m=path[hit+1:].sum())
            for seconds in (2, 10, 20):
                last = round(seconds/dt)
                row[f'drift_{seconds}s_max_m'] = drift[:last+1].max() if last < len(drift) else None
                row[f'drift_{seconds}s_final_m'] = drift[last] if last < len(drift) else None
        rows.append(row)
    return rows


def sim_rows(path):
    trace = arrays(path / 'policy.npz')
    initial = arrays(path / 'initial.npz')['qpos']
    meta = json.loads((path/'manifest.json').read_text())
    w, x, y, z = initial[3:7]
    return score(trace['requested'], trace['command_applied'], trace['qpos'][:, :2],
                 trace['body_gt'][:, 8], trace['body_gt'][:, [0, 1, 5]], meta['dt_policy'],
                 initial[:2], np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)),
                 meta['evidence_status'], trace['position_latched'], trace['obs'])


def native_rows(path):
    data = arrays(path / 'rollout.npz')
    draws = arrays(path / 'draws.npz')
    for i, name in enumerate(data['names']):
        if name not in STOP:
            continue
        failure = data['first_failure'][i]
        end = None if failure < 0 else int(failure)
        frames = data['frames'][:end, i]
        if not len(frames):
            continue
        w, x, y, z = draws['initial_quat'][i]
        status = 'complete' if failure < 0 else str(data['reason'][i])
        for result in score(data['requested'][:end, i], frames[:, :6], frames[:, 13:15],
                            frames[:, 12], frames[:, 6:9], .02, draws['initial_root'][i,:2],
                            np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)), status):
            yield dict(case=str(name), **result)


def main(out):
    rows, hashes = [], {}
    for arm in ARMS:
        policy = identifier(arm)
        for domain in ('sim100', 'sim1'):
            for case in STOP:
                path = out/'eval/B0'/domain/case if arm == 'B0' else None
                if path is None or not (path/'manifest.json').is_file():
                    path = trace_path(policy, domain, case)
                if path:
                    path = Path(path)
                    for name in ('manifest.json', 'policy.npz', 'initial.npz'):
                        hashes[str(path/name)] = ctrl.sha256(path/name)
                    rows.extend(dict(policy=arm, domain=domain, case=case, source=str(path), **row)
                                for row in sim_rows(path))
        for phase in ((out, PHASE3, PHASE2, PHASE1) if arm == 'B0' else (PHASE3, PHASE2, PHASE1)):
            path = phase / 'eval' / policy / 'native'
            if (path/'rollout.npz').exists():
                for name in ('manifest.json', 'rollout.npz', 'draws.npz'):
                    hashes[str(path/name)] = ctrl.sha256(path/name)
                rows.extend(dict(policy=arm, domain='native', source=str(path), **row)
                            for row in native_rows(path))
                break
    csv_save(out/'st0_stop_windows.csv', rows)
    coverage = {'present_cases': sorted(set(row['case'] for row in rows)),
                'requested': STOP, 'stop_windows': len(rows), 'sha256': hashes}
    (out/'st0_manifest.json').write_text(json.dumps(coverage, indent=2)+'\n')
    for policy in ARMS:
        subset = [r for r in rows if r['policy'] == policy and r['domain'] == 'sim100']
        for r in subset:
            print(policy, r['case'], r['start_s'], r['settled'], r.get('braking_s'),
                  r.get('post_max_m'), r['tail_vx_mae_m_s'], r['policy_latch_fraction'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    main(parser.parse_args().output)
