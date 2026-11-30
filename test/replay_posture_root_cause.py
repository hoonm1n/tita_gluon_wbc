"""VALIDATION_SIM. Replay identical Sim2Sim histories and change one policy output."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from analyze_posture_root_cause import CASES, LEGS, WHEELS, RESULT, arrays, checkpoint_paths, ctrl
from analyze_posture_root_cause import identifier, load, trace_path
from evaluate_posture_phase1 import B0
from report_posture_phase1 import csv_save

SCENARIOS = (
    ("H3","forward_12"), ("H1","reverse_nominal"), ("W1","reverse_high"),
    ("H1","left_high"), ("H2","curve"), ("H2","curve_right_nominal"),
    ("H3","combined"), ("V25","sequence_mirror"),
)
MODES = ("none","self","common","differential","legs","all")
TIMES = {"early": .08, "late": 55.0}


def branch_time(case, period):
    if case != "sequence_mirror":
        return TIMES[period]
    return sum(seg[0] for seg in CASES[case][:-1]) + (.08 if period == "early" else 5.)


def shorten(segments, end):
    result = []
    for duration, *rest in segments:
        result.append([min(end, duration), *rest])
        end -= duration
        if end < .01:
            break
    return result


def execute(job):
    import onnxruntime as ort

    root, ckpt, base_id, case, period, domain, initial_roll, mode = job
    name = f"{base_id}/{domain}/{case}/{period}/roll{initial_roll:+.1f}"
    out = root / name / mode
    if (out/"intervention.json").exists():
        return
    if out.exists():
        raise RuntimeError(f"Incomplete prior run at {out}; retain it separately before retrying")
    os.environ["ROS_DOMAIN_ID"] = str(10+os.getpid()%80)
    start = branch_time(case, period)
    held = mode in ("held_common", "small_common_step", "solver_switch")
    pulse_end = round(start/.02) + (50 if held else 1)
    reference_common = None
    if mode in ("held_common", "small_common_step"):
        reference = trace_path("B0",domain,case)
        with np.load(reference/"policy.npz") as log:
            end = round(start/.02)
            reference_common = float(log["action"][end-10:end+1, WHEELS].mean())
        if mode == "small_common_step":
            source = trace_path(base_id,domain,case)
            with np.load(source/"policy.npz") as log:
                source_common = float(log["action"][end-10:end+1, WHEELS].mean())
            reference_common = .1 * (reference_common-source_common)
    target_tick = round(start/.02)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    providers = ["CPUExecutionProvider"]

    def session(path):
        return ort.InferenceSession(str(path/"sim2sim/actor/policy.onnx"), sess_options=options, providers=providers)

    donor = session(B0)
    candidate = session(ckpt)
    base_prepare = ctrl.prepare_node
    applied = []

    def prepare(node):
        from sim2sim_ros2_jazzy.adapter import quat_wxyz_to_rotmat

        node.policy = donor
        base_prepare(node)
        if candidate.get_inputs()[0].shape[-1] == 39:
            builder = node.obs_builder.build
            data = node.env.data
            def extended(state):
                vx = (quat_wxyz_to_rotmat(data.qpos[3:7]).T @ data.qvel[:3])[0]
                return np.append(builder(state), np.float32(vx)).astype(np.float32)
            node.obs_builder.build = extended

        class IntervenedPolicy:
            tick = 0

            def run(self, outputs, inputs):
                value = candidate.run(outputs, inputs)[0]
                tick = self.tick
                self.tick += 1
                if not target_tick <= tick < pulse_end:
                    return [value]
                a = value[0]
                x = inputs["nn_input0"][:, :38].copy()
                b = donor.run(outputs, {"nn_input0": x})[0][0]
                if mode == "common":
                    a[WHEELS] += (b[WHEELS]-a[WHEELS]).mean()
                elif mode == "differential":
                    delta = b[WHEELS]-a[WHEELS]
                    a[WHEELS] += (delta-delta[::-1])*.5
                elif mode == "held_common":
                    a[WHEELS] += reference_common-a[WHEELS].mean()
                elif mode == "small_common_step":
                    a[WHEELS] += reference_common
                elif mode == "solver_switch":
                    node.env.model.opt.impratio = 1.
                elif mode == "legs":
                    a[LEGS] = b[LEGS]
                elif mode == "all":
                    a[:] = b
                elif mode == "self":
                    a[:] = a.copy()
                applied.append(tick)
                return [value]

        node.policy = IntervenedPolicy()

    segments = {case: shorten(CASES[case], start+1.)}
    variant = "baseline" if domain == "sim100" else "impratio=1"
    with patch.object(ctrl,"CKPT",ckpt), patch.object(ctrl,"prepare_node",prepare), \
            patch.object(ctrl,"scenarios",return_value=segments):
        ctrl.sim_run(out,case,variant,None,42,False,initial_roll=initial_roll)
    run = load(out/"manifest.json")
    assert applied and applied == list(range(target_tick,min(pulse_end,run["ticks"]))), (name,mode,applied)
    ctrl.output_json(out/"intervention.json",dict(execution_domain="VALIDATION_SIM",evidence_status="PASS",
        source_sha256=ctrl.sha256(ckpt/"actor.pt"), donor_sha256=ctrl.sha256(B0/"actor.pt"), mode=mode,
        branch_s=start, input_tick=target_tick, duration_policy_ticks=len(applied), requested_policy_ticks=pulse_end-target_tick, reference_common=reference_common, prefix="deterministic replay from reset"))


def score(root):
    rows=[]
    for base in sorted(root.glob("*/*/*/*/roll*/none")):
        upstream=base.parent
        ident, domain, case, period, roll = upstream.relative_to(root).parts
        p0=arrays(base/"policy.npz")
        f0=arrays(base/"physics.npz")
        meta=load(base/"intervention.json")
        tick=meta["input_tick"]
        prefix=f0["policy_tick"]<tick
        first=int(np.flatnonzero(~prefix)[0])
        if roll=="roll+0.0":
            saved=trace_path(ident,domain,case)
            old=arrays(saved/"policy.npz")
            for key in ("obs","action","body_gt","command_applied","qpos","qvel"):
                np.testing.assert_array_equal(p0[key],old[key][:len(p0[key])],err_msg=f"{base.name}/{case}/{key}")
        for path in sorted(upstream.iterdir()):
            if not (path/"intervention.json").exists():
                continue
            p=arrays(path/"policy.npz")
            f=arrays(path/"physics.npz")
            assert len(p["obs"])>tick and len(f["t_pre"])>first
            np.testing.assert_array_equal(p["obs"][:tick+1],p0["obs"][:tick+1])
            np.testing.assert_array_equal(p["action"][:tick],p0["action"][:tick])
            np.testing.assert_array_equal(f["qpos_pre"][:first+1],f0["qpos_pre"][:first+1])
            np.testing.assert_array_equal(f["qvel_pre"][:first+1],f0["qvel_pre"][:first+1])
            np.testing.assert_array_equal(f["postclip"][:first],f0["postclip"][:first])
            if path.name=="self":
                np.testing.assert_array_equal(p["body_gt"],p0["body_gt"])
            row=dict(policy=ident,domain=domain,case=case,period=period,roll=roll,mode=path.name,tick=tick,
                sha256=meta["source_sha256"], prefix_exact=True,
                duration_policy_ticks=load(path/"intervention.json")["duration_policy_ticks"],
                usable_post_branch_ticks=min(len(p["body_gt"]),len(p0["body_gt"]))-tick,
                early_termination=load(path/"manifest.json")["evidence_status"]=="SUSPICIOUS",
                action_common_delta=float((p["action"][tick,WHEELS]-p0["action"][tick,WHEELS]).mean()),
                action_differential_delta=float(np.diff(p["action"][tick,WHEELS]-p0["action"][tick,WHEELS])[0]/2),
                first_effort_delta=float(np.max(np.abs(f["qfrc_actuator"][first]-f0["qfrc_actuator"][first]))),
                first_load_delta=float(np.max(np.abs(f["contacts"][first,:,1]-f0["contacts"][first,:,1]))))
            for hz in (1,10,50):
                end=min(tick+hz,len(p["body_gt"]),len(p0["body_gt"]))
                sl=slice(tick,end)
                a=p["body_gt"][sl][:,[0,1,5,9]]
                b=p0["body_gt"][sl][:,[0,1,5,9]]
                goal=p0["command_applied"][sl][:,[0,1,2,5]]
                for j, axis in enumerate(("vx","vy","wz","height")):
                    row[f"{axis}_state_delta_{hz}"]=float((a[:,j]-b[:,j]).mean())
                    row[f"{axis}_mae_delta_{hz}"]=float((np.abs(a[:,j]-goal[:,j])-np.abs(b[:,j]-goal[:,j])).mean())
            rows.append(row)
    csv_save(RESULT/"interventions.csv",rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("base","solver","repeat","held","small","score"))
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    root=RESULT/"sim_branches"
    if args.stage=="score":
        score(root)
        return
    subset=SCENARIOS
    domain="sim1" if args.stage=="solver" else "sim100"
    rolls=(0.,)
    casesets = None
    if args.stage=="solver":
        subset=tuple(SCENARIOS[i] for i in (2,3,4,7))
    elif args.stage=="repeat":
        subset=tuple(SCENARIOS[i] for i in (2,3,5,7))
        rolls=(-.5,.5)
    elif args.stage=="held":
        casesets=[(a,c,"late",mode) for a,c in (*SCENARIOS,("V25","stop"))
                  for mode in (("none","held_common") if c=="stop" else ("held_common",))]
        casesets += [(a,c,period,"solver_switch") for a,c in (SCENARIOS[3],SCENARIOS[4])
                     for period in ("early","late")]
    elif args.stage=="small":
        casesets=[(a,c,"late","small_common_step") for a,c in (*SCENARIOS,("V25","stop"))]
    ckpts=checkpoint_paths()
    jobs=[(root,ckpts[identifier(arm)],identifier(arm),case,period,domain,roll,mode)
          for arm,case in subset for period in ("early","late") for roll in rolls for mode in MODES]
    if casesets is not None:
        jobs=[(root,ckpts[identifier(arm)],identifier(arm),case,period,domain,0.,mode)
              for arm,case,period,mode in casesets]
    print(f"[VALIDATION_SIM] {args.stage} {len(jobs)} short branches",flush=True)
    sys.path.insert(0,str(ctrl.PACKAGE))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(execute,jobs))


if __name__=="__main__":
    main()
