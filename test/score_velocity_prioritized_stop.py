"""DESKTOP_DRY_RUN. ST2 decision from existing regression gates and paired stop windows."""
import argparse
from pathlib import Path

import numpy as np

import analyze_posture_followup as follow
from analyze_velocity_prioritized_stop import STOP, native_rows, sim_rows
from evaluate_velocity_prioritized_stop import BRAKE, cases
from report_posture_phase1 import analyze, csv_save, gates

DOMAINS = ('sim100', 'sim1', 'native')
ARMS = ('legacy', 'reward', 'observation', 'both')


def collect(policy_dir):
    stats, trans, motors, stop, failures = [], [], [], [], []
    for domain in DOMAINS[:-1]:
        for case in sorted((policy_dir/domain).iterdir()):
            if not (case/'manifest.json').exists():
                continue
            a, b, c = analyze(case)
            stats.extend(a)
            trans.extend(b)
            motors.extend(c)
            if case.name in STOP:
                stop.extend(dict(policy=policy_dir.name, domain=domain, case=case.name, **r)
                            for r in sim_rows(case))
    if (policy_dir/'native/manifest.json').is_file():
        def names():
            return cases()[0]

        from unittest.mock import patch
        with patch.object(follow, 'CASES', names()):
            a, b, c, failures = follow.native_rows(policy_dir/'native', policy_dir.name)
        stats.extend(a)
        trans.extend(b)
        motors.extend(c)
        stop.extend(dict(policy=policy_dir.name, domain='native', **r)
                    for r in native_rows(policy_dir/'native'))
    return stats, trans, motors, stop, failures


def stop_gates(stop, pol, domain):
    lookup = {(r['policy'], r['case'], r['start_s']):r for r in stop if r['domain'] == domain}
    checks, larger, rows = [], [], []
    for (policy, case, start), old in lookup.items():
        if policy != 'B0':
            continue
        current = lookup.get((pol, case, start))
        if current is None or (old['settled'] and not current['settled']):
            checks.append(dict(policy=pol, domain=domain, case=case, gate='no_stop', axis=start))
            continue
        if not old['settled']:
            continue
        for field, margin in (('braking_s', .2), ('braking_distance_m', .02),
                              ('old_anchor_max_m', .02), ('old_anchor_final_m', .02)):
            if current[field] > old[field]+margin+1e-8:
                checks.append(dict(policy=pol, domain=domain, case=case, phase_start=start,
                                   gate='stop_protect', axis=field, candidate=current[field],
                                   baseline=old[field], allowed_increase=margin))
        if old['post_max_m'] > .02:
            larger.append((old['post_max_m'], current['post_max_m']))
        elif current['post_max_m'] > old['post_max_m']+.02000001:
            checks.append(dict(policy=pol, domain=domain, case=case, phase_start=start,
                               gate='stop_protect', axis='post_max_m', candidate=current['post_max_m'],
                               baseline=old['post_max_m'], allowed_increase=.02))
        rows.append(dict(**current, b0_braking_s=old['braking_s'], b0_braking_distance_m=old['braking_distance_m'],
                         b0_post_max_m=old['post_max_m']))
    before, after = np.asarray(larger).mean(axis=0) if larger else (np.nan, np.nan)
    improvement = 1-after/before if larger else np.nan
    return checks, rows, improvement, len(larger)


def extra_regression(stats, motors, pol, domain):
    checks = []
    keys = ('policy', 'case', 'phase', 'window', 'ref')
    ref = {tuple(row[k] for k in keys): row for row in stats if row['domain'] == domain}
    for case in BRAKE:
        for phase in (0,1):
            key = (case,phase,'tail2','applied')
            if ('B0',*key) not in ref:
                continue
            if (pol,*key) not in ref:
                checks.append(dict(policy=pol, domain=domain, case=case, gate='incomplete', axis=phase))
                continue
            before, after = ref['B0',*key], ref[pol,*key]
            for axis, margin, cut in (('vx',.01,.1), ('vy',.01,.08), ('wz',.02,.1)):
                old, new = before[axis+'_mae'], after[axis+'_mae']
                if new > old+margin+1e-8 or (old < cut <= new):
                    checks.append(dict(policy=pol, domain=domain, case=case, phase=phase,
                                       gate='new_case_speed', axis=axis, baseline=old, candidate=new))
    by_joint = {(r['policy'],r['case'],r['joint']):r for r in motors if r['domain'] == domain}
    for (policy, case, joint), row in by_joint.items():
        if policy != pol or case not in BRAKE:
            continue
        old = by_joint['B0', case, joint]
        for field, margin in (('hard_q',0.), ('base_ticks',0.), ('knee_ticks',0.),
                              ('saturation',.005), ('rms',.10*old['rms'])):
            if (field.endswith('_ticks') or field == 'hard_q') and old[field]:
                continue
            if row[field] > old[field]+margin+1e-8:
                checks.append(dict(policy=pol, domain=domain, case=case, gate='new_case_actuation',
                                   axis=joint+'/'+field, baseline=old[field], candidate=row[field]))
    return checks


def main(root):
    output = root/'analysis'
    output.mkdir(exist_ok=True)
    bundles = [collect(path) for path in sorted((root/'eval').iterdir())]
    stats, trans, motors, stop, failures = (sum(group, []) for group in zip(*bundles))
    csv_save(output/'st2_tracking.csv', stats)
    csv_save(output/'st2_transitions.csv', trans)
    csv_save(output/'st2_actuation.csv', motors)
    selected = [c for c in cases()[1]['screen'] if c not in BRAKE]
    summary, paired = [], []
    for arm in sorted(path.name for path in (root/'eval').iterdir() if path.name != 'B0'):
        for domain in DOMAINS:
            old, row = gates(stats, trans, motors, selected, domain, arm)
            # ST2 is the stop phase. The driving height improvement gate belongs to later promotion.
            old = [r for r in old if r['gate'] != 'height_goal' or r['case'] == 'height_up']
            new, evidence, reduction, n = stop_gates(stop, arm, domain)
            paired.extend(evidence)
            prior = [r for r in failures if r['policy'] == arm and r['domain'] == domain]
            extra = extra_regression(stats, motors, arm, domain)
            summary.append(dict(row, failures=len(old)+len(new)+len(prior)+len(extra),
                                large_stop_cases=n, post_stop_improvement=reduction,
                                promotable=bool(n and reduction>=.20 and not (old or new or prior or extra))))
            failures.extend(old+new+extra)
    csv_save(output/'st2_stop_pairs.csv', paired)
    csv_save(output/'st2_gates.csv', failures)
    csv_save(output/'st2_summary.csv', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
