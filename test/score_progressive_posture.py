"""DESKTOP_DRY_RUN. Old B0 protection gates for posture-only training."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_velocity_prioritized_stop import cases, BRAKE
from report_posture_phase1 import csv_save, gates
from score_velocity_prioritized_stop import collect, extra_regression, stop_gates, DOMAINS


def exposure(root):
    rows = []
    for path in sorted((root/'train').glob('*/exposure.jsonl')):
        samples = []
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row['step'] >= 100:
                samples.append(row)
        if not samples:
            continue
        for name in samples[0]['groups']:
            total, requested, arrived, held = np.array([s['groups'][name] for s in samples]).sum(0)
            rows.append(dict(policy=path.parent.name, mode=name, sample_steps=len(samples),
                motion_samples=total, height_requested=requested, height_arrived=arrived,
                height_held_3s=held, held_given_requested=float(held/requested) if requested else None,
                rejected= samples[-1]['skipped'], accepted=samples[-1]['accepted']))
    csv_save(root/'analysis/exposure.csv', rows)


def main(root):
    out = root/'analysis'
    out.mkdir(exist_ok=True)
    entries = sorted(p for p in (root/'eval').iterdir() if (p/'native/manifest.json').is_file()
                     and all(len(list((p/domain).glob('*/manifest.json'))) == 27 for domain in DOMAINS[:2]))
    bundles = [collect(p) for p in entries]
    stats, trans, motors, stop, failures = (sum(group, []) for group in zip(*bundles))
    registered = [name for name in cases()[1]['screen'] if name not in BRAKE]
    summaries, stop_pairs = [], []
    baseline = root/'eval/B0/native'
    for entry in entries:
        arm = entry.name
        if arm == 'B0':
            continue
        with np.load(baseline/'draws.npz') as ref, np.load(entry/'native/draws.npz') as actual:
            assert set(ref.files)==set(actual.files)
            for field in ref.files:
                np.testing.assert_array_equal(actual[field], ref[field], err_msg=field)
        with np.load(baseline/'rollout.npz') as ref, np.load(entry/'native/rollout.npz') as actual:
            np.testing.assert_array_equal(actual['names'],ref['names'])
            np.testing.assert_array_equal(actual['requested'],ref['requested'])
        for domain in DOMAINS:
            previous, row = gates(stats,trans,motors,registered,domain,arm)
            brakes, pairs, _, _ = stop_gates(stop,arm,domain)
            stop_pairs.extend(pairs)
            extra = extra_regression(stats,motors,arm,domain)
            own = [f for f in failures if f['policy']==arm and f['domain']==domain]
            protective = len([r for r in previous if r['gate']!='height_goal' or r['case']=='height_up'])
            protective += len(brakes)+len(extra)+len(own)
            indexed = {(r['policy'],r['case']): r for r in stats if r['domain']==domain
                       and r['phase']==0 and r['window']=='late' and r['ref']=='applied'}
            fraction = {}
            for axis in ('roll','pitch'):
                names = ('combined','pose_joint','stop_'+axis)
                if all((arm,c) in indexed for c in names):
                    before=np.mean([indexed['B0',c][axis+'_mae'] for c in names])
                    after=np.mean([indexed[arm,c][axis+'_mae'] for c in names])
                    fraction[axis+'_reduction_pct'] = 100*(1-after/before)
            height_ok = row['passes_height25'] and all(
                row[field] is not None and row[field] <= bound for field,bound in (
                ('height_up_mm',10),('curve_height_mm',50),('combined_mm',50)))
            summaries.append(dict(row, protection_failures=protective,
                                  passes_height_development=bool(height_ok and not protective),
                                  **fraction))
            failures.extend(previous+brakes+extra)
    for name, rows in (('tracking',stats),('transitions',trans),('actuation',motors),
                       ('protection_failures',failures),('screen',summaries),('stop_pairs',stop_pairs)):
        csv_save(out/(name+'.csv'),rows)
    exposure(root)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    main(parser.parse_args().root)
