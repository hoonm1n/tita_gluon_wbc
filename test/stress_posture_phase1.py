"""VALIDATION_SIM. Replay native physical draws and isolate command-rate/PD/push effects."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import os

import numpy as np
import evaluate_control_characteristics as ctrl
from evaluate_posture_phase1 import B0, DR, case_sets

def run(job):
    import onnxruntime as ort
    folder,ckpt,name,mode,draws,row=job
    if (folder/"manifest.json").exists():
        return
    os.environ["ROS_DOMAIN_ID"]=str(10+os.getpid()%80)
    all_cases=case_sets()[0]
    base_prepare=ctrl.prepare_node
    def prepare(node):
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=1
        with patch.object(node,"policy",ort.InferenceSession(str(B0/"sim2sim/actor/policy.onnx"),
                sess_options=opt,providers=["CPUExecutionProvider"])):
            base_prepare(node)
        if mode in ("rate05","hw500_rate05"):
            node.pose_rates[2]=.05
        if mode!="draw": return
        env=node.env
        m,d,mj=env.model,env.data,env.mujoco
        from sim2sim_ros2_jazzy.adapter import NATIVE_JOINTS
        with np.load(draws) as z:
            for i,body in enumerate(z["bodies"]):
                if not body.startswith("robot/"): continue
                idx=m.body(body.removeprefix("robot/")).id
                for f in ("body_mass","body_ipos","body_inertia"):
                    getattr(m,f)[idx]=z[f][row,i]
            for i,geom in enumerate(z["geoms"]):
                if geom=="terrain":
                    m.geom_friction[m.geom("floor").id]=z["geom_friction"][row,i]
                elif geom.startswith("robot/"):
                    body=geom.removeprefix("robot/").removesuffix("_collision")
                    mask=(m.geom_bodyid==m.body(body).id)&((m.geom_contype!=0)|(m.geom_conaffinity!=0))
                    assert mask.sum()==1
                    m.geom_friction[mask]=z["geom_friction"][row,i]
            for group in range(3):
                for i,joint in enumerate(z[f"motor{group}_names"]):
                    j=NATIVE_JOINTS.index(joint)
                    node.action_adapter.kp[j]=z[f"motor{group}_kp"][row,i]
                    node.action_adapter.kd[j]=z[f"motor{group}_kd"][row,i]
        state=d.qpos.copy(),d.qvel.copy(),d.ctrl.copy(),d.time
        mj.mj_setConst(m,d)
        d.qpos[:],d.qvel[:],d.ctrl[:],d.time=state
        d.qacc_warmstart[:]=0
        mj.mj_forward(m,d)
    variant={"mu02":"mu=0.2","push":"push=10"}.get(mode,"baseline")
    clocks={"phys1000":(50,200,1000),"pd500":(50,500,1000),"hw500":(50,500,500),
            "hw500_rate05":(50,500,500)}.get(mode)
    with patch.object(ctrl,"CKPT",ckpt),patch.object(ctrl,"prepare_node",prepare),patch.object(ctrl,"scenarios",return_value=all_cases):
        ctrl.sim_run(folder,name,variant,None,42,False,clocks=clocks)
    ctrl.output_json(folder/"stress.json",dict(mode=mode,native_row=row if mode=="draw" else None,
        mapped=["body_mass","body_ipos","body_inertia","collision_friction","joint_kp","joint_kd"] if mode=="draw" else [],
        draw_sha256=ctrl.sha256(draws) if mode=="draw" else None))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("draws",type=Path)
    a=p.parse_args()
    jobs=[(a.out/name/f"draw_{i}",a.checkpoint,name,"draw",a.draws,32*j+i) for j,name in enumerate(DR) for i in range(8)]
    jobs += [(a.out/name/mode,a.checkpoint,name,mode,a.draws,None) for name in ("stop","height_up","curve_height","combined")
             for mode in ("push","rate05","phys1000","pd500","hw500","hw500_rate05")]
    jobs.append((a.out/"forward_12"/"mu02",a.checkpoint,"forward_12","mu02",a.draws,None))
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(run,jobs))
