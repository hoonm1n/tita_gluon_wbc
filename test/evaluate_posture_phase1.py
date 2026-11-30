"""VALIDATION_SIM. Paired Phase 1 rollouts using the production adapter and 85k preparation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import evaluate_control_characteristics as ctrl

B0 = ctrl.CKPT
PARENT_SCENARIOS = ctrl.scenarios
MOTION = {"stop":(0,0), "forward":(.8,0), "reverse":(-.8,0), "left":(0,1), "right":(0,-1),
          "curve":(.8,.8), "curve_right":(.8,-.8), "back_curve":(-.8,.8),"back_curve_right":(-.8,-.8)}
CORE = ("forward_high","reverse_high","left_high","right_high","curve_height","combined")
MID = ("forward_12","turn_left","height_up","curve_height","combined")
DR = ("stop","height_up","forward_high","reverse_high","left_high","right_high","combined","curve_right_combo")

def pose(r,p,h):
    return (float(np.deg2rad(r)),float(np.deg2rad(p)),h)

def case_sets():
    old = PARENT_SCENARIOS()
    cases = {name:old[name] for name in ("stop","combined","height_up","curve_height","pose_joint",
                                          "sequence","sequence_mirror","forward_12","turn_left","curve")}
    for name,cmd in MOTION.items():
        for label,rph in {"nominal":(0,0,.335),"high":(0,0,.37),"low":(0,0,.30),
                "roll":(10,0,.335),"roll_neg":(-10,0,.335),"pitch":(0,5,.335),
                "pitch_neg":(0,-5,.335),"combo":(10,5,.37),"mirror":(-10,-5,.30)}.items():
            if (name,label) in {("stop","nominal"),("stop","high"),("stop","combo"),("curve","high"),
                               ("curve","combo"),("curve","nominal"),("left","nominal")}:
                continue
            cases[name+"_"+label] = [ctrl.segment(60,cmd,pose(*rph))]
    cases["forward_14"] = [ctrl.segment(60,(1.4,0))]
    screen = ["stop","stop_roll","stop_pitch","stop_low","height_up","pose_joint",
            "forward_nominal","reverse_nominal","turn_left","right_nominal","curve","curve_right_nominal",
            *CORE,"curve_right_high","forward_12","forward_14","sequence","sequence_mirror"]
    full = list(cases)
    for r,p,h in itertools.product((-30,0,30),(-15,0,15),(.27,.335,.345,.42)):
        cases[f"static_{r}_{p}_{h}"] = [ctrl.segment(60,pose=pose(r,p,h))]
    for i,(x,y) in enumerate(itertools.product((-1.5,1.5),(-3,3))):
        for j,(r,p) in enumerate(itertools.product((-30,30),(-15,15))):
            h=(.27,.42)[(i+j)%2]
            cases[f"edge_{i}_{j}"] = [ctrl.segment(60,(x,y),pose(r,p,h))]
    for name,cmd in {"fwd_lim":(1.5,0),"rev_lim":(-1.5,0),"left_lim":(0,3),"right_lim":(0,-3)}.items():
        cases[name] = [ctrl.segment(60,cmd)]
    return cases,dict(mid=MID,screen=screen,full=full,edge=list(cases.keys()-set(full)),dr=DR)

def simulate(job):
    folder, ckpt, name, variant = job
    cfgs,_ = case_sets()
    expected = ctrl.sha256(ckpt / "actor.pt")
    if (folder/"manifest.json").exists():
        record=json.loads((folder/"manifest.json").read_text())
        assert record["checkpoint_sha256"]==expected and record["case"]==name and record["variant"]==variant
        return
    os.environ["ROS_DOMAIN_ID"] = str(10+os.getpid()%80)
    base_prepare = ctrl.prepare_node
    def prepare(node):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        with patch.object(node,"policy",ort.InferenceSession(str(B0/"sim2sim/actor/policy.onnx"),
                sess_options=options,providers=["CPUExecutionProvider"])):
            base_prepare(node)
    with patch.object(ctrl,"CKPT",ckpt),patch.object(ctrl,"scenarios",return_value=cfgs),patch.object(ctrl,"prepare_node",prepare):
        ctrl.sim_run(folder,name,variant,None,42,False)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("suite",choices=("mid","screen","full","edge","export"))
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    ckpt=args.checkpoint.resolve()
    if args.suite=="export":
        sys.path.insert(0,str(ctrl.PACKAGE))
        from sim2sim_ros2_jazzy.checkpoint import prepare_checkpoint,prepared_config
        if not prepared_config(ckpt):
            prepare_checkpoint(ckpt,Path.home()/"venvs/tita_wbc_jazzy/bin/python")
        ctrl.verify_bundle(ckpt)
        return
    cases,sets=case_sets()
    root=args.folder.resolve()
    root.mkdir(parents=True,exist_ok=True)
    names=sorted(sets[args.suite])
    ctrl.output_json(root/(args.suite+"_cases.json"),{n:cases[n] for n in names})
    jobs=[(root/domain/n,ckpt,n,v) for domain,v in (("sim100","baseline"),("sim1","impratio=1")) for n in names]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(simulate,jobs))

if __name__=="__main__":
    main()
