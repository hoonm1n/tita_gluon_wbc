"""VALIDATION_SIM / TRAINING_SIM. Original 38-channel posture Actor evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from functools import partial
from unittest.mock import patch

import evaluate_posture_phase1 as phase1
import evaluate_velocity_prioritized_stop as stop

ctrl = phase1.ctrl


def run_sim(job, definitions=None):
    out, checkpoint, name, solver = job
    import os
    import onnxruntime as ort

    os.environ['ROS_DOMAIN_ID'] = str(10+os.getpid()%80)
    original = ctrl.prepare_node
    baseline, _ = ctrl.verify_bundle(phase1.B0)

    def prepare(node):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        with patch.object(node, 'policy', ort.InferenceSession(str(baseline.parent/'policy.onnx'),
                    sess_options=options, providers=['CPUExecutionProvider'])):
            original(node)

    with (
        patch.object(ctrl, 'CKPT', checkpoint),
        patch.object(ctrl, 'scenarios', return_value=definitions or stop.cases()[0]),
        patch.object(ctrl, 'prepare_node', prepare),
    ):
        ctrl.sim_run(out, name, solver, None, 42, False)


def rung_cases():
    definitions = {}
    for name, motion in phase1.MOTION.items():
        for suffix, height in (('down', .320), ('up', .350)):
            definitions[f'{name}_{suffix}'] = [ctrl.segment(10, motion),
                                                ctrl.segment(50, motion, (0.,0.,height))]
    return definitions


def qualification(root, checkpoint, initial, kind, native):
    import evaluate_velocity_prioritized_pose_rate as cp0

    definitions = rung_cases() if kind=='rung' else cp0.case_defs()
    if native:
        import native_posture_phase1 as old
        import evaluate_native_posture_followup as follow
        with patch.object(old,'case_sets',return_value=(definitions,{'screen':list(definitions)})):
            follow.evaluate(root,checkpoint,initial)
        return
    jobs = [(root/domain/name,checkpoint,name,solver)
            for domain, solver in (('sim100','baseline'),('sim1','impratio=1'))
            for name in definitions if not (root/domain/name/'manifest.json').exists()]
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(partial(run_sim, definitions=definitions), jobs))


def score_qualification(root):
    import numpy as np
    from evaluate_velocity_prioritized_pose_rate import score_pose
    from report_posture_phase1 import csv_save

    result = []
    for domain in ('sim100','sim1'):
        for path in sorted((root/domain).glob('*/policy.npz')):
            with np.load(path) as data:
                traces = score_pose(data['requested'], data['command_applied'],
                                    data['body_gt'][:,[0,1,5,6,7,9]])
                for row in traces:
                    result.append(dict(case=path.parent.name,domain=domain,**row))
    with np.load(root/'native/rollout.npz') as data:
        for i, case in enumerate(data['names']):
            failure = data['first_failure'][i]
            end = None if failure<0 else int(failure)
            frame = data['frames'][:end,i]
            if not len(frame):
                continue
            for row in score_pose(data['requested'][:end,i],frame[:,:6],frame[:,6:12]):
                result.append(dict(case=str(case),domain='native',**row))
    csv_save(root/'posture_deadlines.csv',result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('sim','cp0_sim','cp0_native','rung_sim','rung_native','qualify_score'))
    parser.add_argument('output', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--initial', type=Path)
    parser.add_argument('--subset', choices=('screen','diagnostic'), default='screen')
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    if args.task == 'sim':
        names = stop.cases()[1]['screen'] if args.subset == 'screen' else stop.CHECKS
        jobs = [(args.output/domain/name, checkpoint, name, solver)
                for domain, solver in (('sim100','baseline'),('sim1','impratio=1'))
                for name in names if not (args.output/domain/name/'manifest.json').exists()]
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(run_sim, jobs))
        return
    if args.task == 'qualify_score':
        score_qualification(args.output)
    else:
        kind, backend = args.task.split('_',1)
        qualification(args.output, checkpoint, args.initial, kind, backend=='native')


if __name__ == '__main__':
    main()
