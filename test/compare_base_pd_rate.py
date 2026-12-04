"""VALIDATION_SIM: compare the same 200K Base under 200 and 500 Hz PD."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_base_pd_rate import ACTOR_HASH, REFERENCE, SEED
from evaluate_history_policy import cases


DEFINITIONS, SUITES = cases()
AXES = ('vx', 'vy', 'yaw', 'roll', 'pitch', 'height')
UNITS = np.array([1, 1, 1, 180 / np.pi, 180 / np.pi, 1000])
MAE_TOLERANCE = dict(zip(AXES, (.005, .005, .005, .2, .3, 2.), strict=True))
BASELINE_SETTINGS = ('seed', 'mujoco', 'checkpoint_sha256', 'onnx_sha256', 'xml_sha256',
                     'dt_policy', 'gain_kp', 'gain_kd', 'torque_limit', 'solver', 'impratio',
                     'integrator', 'iterations', 'ls_iterations', 'mass', 'inertia', 'com',
                     'armature', 'geom_friction', 'geom_dim', 'geom_solref', 'geom_solimp',
                     'segments', 'saved_config_sha256')


def read(path):
    return json.loads(path.read_text())


def sim_pair(reference, candidate, rate, physics_rate=None):
    physics_rate = physics_rate or rate
    old, new = (read(path / 'manifest.json') for path in (reference, candidate))
    assert all(old[key] == new[key] for key in BASELINE_SETTINGS), candidate
    assert new['checkpoint_sha256'] == ACTOR_HASH and new['residual'] is None
    assert old['dt_pd'] == old['dt_physics'] == .005 and new['dt_policy'] == .02
    assert new['dt_pd'] == 1 / rate and new['dt_physics'] == 1 / physics_rate
    assert new['physics_ticks'] == new['ticks'] * (physics_rate // 50), candidate
    with np.load(reference / 'initial.npz') as a, np.load(candidate / 'initial.npz') as b:
        for key in ('qpos', 'qvel', 'last_action'):
            np.testing.assert_array_equal(a[key], b[key], err_msg=str(candidate))
    with np.load(reference / 'policy.npz') as a, np.load(candidate / 'policy.npz') as b:
        for key in ('requested', 'command_applied'):
            length = min(len(a[key]), len(b[key]))
            np.testing.assert_allclose(a[key][:length], b[key][:length], rtol=0, atol=1e-6, err_msg=str(candidate))
        for key in ('obs', 'normalized_action'):
            np.testing.assert_allclose(a[key][0], b[key][0], rtol=0, atol=1e-6, err_msg=str(candidate))
        action = b['action']
        delta = None
        if rate == physics_rate == 200:
            delta = float(np.max(np.abs(a['body_gt'] - b['body_gt'])))
    with np.load(candidate / 'physics.npz') as b:
        steps_per_pd = physics_rate // rate
        pd_times = np.repeat(b['t_pre'][::steps_per_pd], steps_per_pd)
        np.testing.assert_allclose(b['t_pd_sim'], pd_times, rtol=0, atol=1e-9)
        np.testing.assert_allclose(b['t_post'] - b['t_pre'], 1 / physics_rate, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(b['action_pd'], action[b['policy_tick']])
        assert not b['residual_active'].any() and not b['residual_requested'].any()
        assert np.all(np.abs(b['ctrl']) <= np.array(new['torque_limit']) + 1e-5)
    return delta


def native_pair(reference, candidate):
    old, new = (read(path / 'manifest.json') for path in (reference, candidate))
    for key in ('checkpoint_sha256', 'dt', 'seed', 'cases', 'dr_group', 'repeats'):
        assert old[key] == new[key], (candidate, key)
    assert new['checkpoint_sha256'] == ACTOR_HASH and new['seed'] == SEED
    assert new['dt_pd'] == new['dt_physics'] == .002 and new['dt'] == .02
    with np.load(reference / 'rollout.npz') as a, np.load(candidate / 'rollout.npz') as b:
        np.testing.assert_array_equal(a['names'], b['names'])
        np.testing.assert_array_equal(a['requested'], b['requested'])
        if new['dr_group'] is None:
            for j, name in enumerate(b['names']):
                ticks = round(sum(s[0] for s in DEFINITIONS[name]) / .02)
                length = min(ticks, *(i + 1 if i >= 0 else ticks for i in (a['first_failure'][j], b['first_failure'][j])))
                np.testing.assert_allclose(a['applied'][:length, j], b['applied'][:length, j], rtol=0, atol=1e-6)
    return (read(path / 'absolute_scores.json') for path in (reference, candidate))


def native_development_reproduction(root):
    reference = REFERENCE / 'native'
    candidate = root / 'native_dev_200'
    manifest = read(candidate / 'manifest.json')
    assert manifest['dt_pd'] == manifest['dt_physics'] == .005 and manifest['dt'] == .02
    assert manifest['checkpoint_sha256'] == ACTOR_HASH and manifest['seed'] == SEED
    with np.load(reference / 'rollout.npz') as a, np.load(candidate / 'rollout.npz') as b:
        old_names = list(a['names'])
        old_applied, new_applied = a['applied'], b['applied']
        for j, name in enumerate(b['names']):
            length = round(sum(s[0] for s in DEFINITIONS[name]) / .02)
            np.testing.assert_array_equal(old_applied[:length, old_names.index(name)], new_applied[:length, j])
    old_scores = {r['case']: r for r in read(reference / 'absolute_scores.json')}
    new_scores = read(candidate / 'absolute_scores.json')
    return tracking([old_scores[r['case']] for r in new_scores], new_scores)


def scores_by_case(folder, names):
    return [dict(case=name, **read(folder / name / 'absolute_scores.json')) for name in names]


def passage(row, criterion):
    moving = [i for i, (_, motion, _, _) in enumerate(DEFINITIONS[row['case']]) if any(motion)]
    return bool(moving and row['safety'] and all(i < len(row['segments']) and row['segments'][i][criterion]
                                               for i in moving))


def tally(rows):
    return dict(total=len(rows), safe=sum(r['safety'] for r in rows),
                failed=[r['case'] for r in rows if not r['safety']],
                moving_minimum=sum(passage(row, 'pass_minimum') for row in rows),
                moving_target=sum(passage(row, 'pass_target') for row in rows))


def tracking(old, new):
    center = [0, 0, 0, 0, 0, .335]
    paired = [[] for _ in AXES]
    for a, b in zip(old, new, strict=True):
        assert a['case'] == b['case']
        for definition, x, y in zip(DEFINITIONS[a['case']], a['segments'], b['segments']):
            seconds, motion, pose, _ = definition
            if not (seconds >= 30 and any(motion) and x['complete'] and y['complete']):
                continue
            active = np.abs(np.array([motion[0], 0, motion[1], *pose]) - center) > 1e-5
            active[1] = True
            for i in np.flatnonzero(active):
                paired[i].append([[v[key][i] * UNITS[i] for key in ('steady_mae', 'steady_rmse', 'bias')]
                                  for v in (x, y)])
    return {axis: dict(segments=len(values), mean_mae_rmse_bias=np.mean(values, axis=0).tolist())
            for axis, values in zip(AXES, paired, strict=True)}


def wheel_stats(folder, names):
    limits = 12.
    torques, commands, phase_stats = [], [], {}
    for name in names:
        with np.load(folder / name / 'physics.npz') as data:
            pd = data['pd'][:, [3, 7]]
            final = data['ctrl'][:, [3, 7]]
        torques.append(pd)
        commands.append(final)
        phase_stats[name] = (np.abs(pd) >= limits - 1e-6).mean(axis=0).tolist()
    pd, final = np.concatenate(torques), np.concatenate(commands)
    margin = np.maximum(0., limits - np.abs(pd).max(axis=1))
    return dict(samples=len(pd), abs_pd_p50_p95_p99=np.quantile(np.abs(pd), [.5, .95, .99], axis=0).tolist(),
                saturation_fraction=(np.abs(pd) >= limits - 1e-6).mean(axis=0).tolist(),
                torque_rms_nm=np.sqrt(np.mean(final**2, axis=0)).tolist(),
                common_margin_p10_p25_p50=np.quantile(margin, [.1, .25, .5]).tolist(),
                zero_common_margin_fraction=float((margin == 0.).mean()),
                saturation_fraction_by_case=phase_stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    root = args.results
    result = dict(execution_domain='VALIDATION_SIM', checkpoint_sha256=ACTOR_HASH, seed=SEED,
                  domains={}, development_reproduction={'native': native_development_reproduction(root)},
                  fixed_physics_diagnostic={}, baseline_prepare_diagnostic={})
    for domain in ('native', 'sim1', 'sim100'):
        suites = {}
        for suite, sim_path, native_path in (('representative', 'sim2sim', 'native'),
                                             ('edge', 'sim2sim_edge', 'native_edge')):
            names = SUITES[suite]
            if domain == 'native':
                old, new = native_pair(REFERENCE / native_path, root / native_path)
            else:
                ref, candidate = (path / sim_path / domain for path in (REFERENCE, root))
                for case in names:
                    sim_pair(ref / case, candidate / case, 500)
                old, new = (scores_by_case(path, names) for path in (ref, candidate))
            summary = dict(tally_200=tally(old), tally_500=tally(new), paired_scores=list(zip(old, new, strict=True)))
            if suite == 'representative':
                summary['tracking'] = tracking(old, new)
                if domain != 'native':
                    summary['wheel_200'], summary['wheel_500'] = (wheel_stats(path, names) for path in (ref, candidate))
            suites[suite] = summary
        result['domains'][domain] = suites
        if domain != 'native':
            result['development_reproduction'][domain] = {
                name: sim_pair(REFERENCE / 'sim2sim' / domain / name, root / 'sim2sim_dev_200' / domain / name, 200)
                for name in SUITES['development']}
            fixed = {}
            for case in ('forward_nominal', 'combined', 'turn_left'):
                reference = REFERENCE / 'sim2sim' / domain / case
                rows = []
                for rate in (200, 500):
                    candidate = root / f'pd{rate}_physics1000' / domain / case
                    sim_pair(reference, candidate, rate, 1000)
                    rows.append(read(candidate / 'absolute_scores.json'))
                fixed[case] = rows
            result['fixed_physics_diagnostic'][domain] = fixed
            result['baseline_prepare_diagnostic'][domain] = {}
            for case in fixed:
                reference = REFERENCE / 'sim2sim' / domain / case
                candidate = root / 'baseline_prepare_500' / domain / case
                sim_pair(reference, candidate, 500)
                result['baseline_prepare_diagnostic'][domain][case] = read(candidate / 'absolute_scores.json')
    old_dr, new_dr = native_pair(REFERENCE / 'combined_dr', root / 'combined_dr')
    result['combined_dr'] = {case: [tally([r for r in rows if r['case'] == case]) for rows in (old_dr, new_dr)]
                             for case in dict.fromkeys(row['case'] for row in new_dr)}
    checks = {}
    for domain, suites in result['domains'].items():
        representative = suites['representative']
        checks[domain] = {
            f'{axis}_mae_delta': {
                'value': values['mean_mae_rmse_bias'][1][0] - values['mean_mae_rmse_bias'][0][0],
                'maximum': MAE_TOLERANCE[axis],
            } for axis, values in representative['tracking'].items()
        }
        for name, summary in suites.items():
            old, new = summary['tally_200'], summary['tally_500']
            checks[domain][f'{name}_no_new_safety_failure'] = all(
                not before['safety'] or after['safety'] for before, after in summary['paired_scores'])
            checks[domain][f'{name}_no_loss_of_moving_passes'] = new['moving_minimum'] >= old['moving_minimum']
    checks['combined_dr_no_loss_of_moving_passes'] = tally(new_dr)['moving_minimum'] >= tally(old_dr)['moving_minimum']
    result['preservation_checks'] = checks
    (root / 'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
