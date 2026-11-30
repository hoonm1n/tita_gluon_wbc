"""DESKTOP_DRY_RUN. Rebuild rolling constraints and find the first paired divergence."""
import numpy as np
import mujoco
from analyze_posture_root_cause import RESULT, PRIMARY, DOMAINS, ctrl, arrays, trace_path, identifier, load, windows
from report_posture_phase1 import csv_save


def rolling(path, signal):
    model=mujoco.MjModel.from_xml_path(str(ctrl.REPO/load(path/"config.json")["model"]["scene_xml"]))
    data=mujoco.MjData(model)
    bodies=[model.body(side+"_leg_4").id for side in ("left","right")]
    jac=np.empty((3,model.nv))
    rotation=np.empty(9)
    indices=np.flatnonzero((signal["contacts"][:,:,0]>0).all(axis=1))[::20]
    result={}
    for tick in indices:
        pos,vel=signal["qpos_pre"][tick],signal["qvel_pre"][tick]
        data.qpos[:],data.qvel[:]=pos,vel
        mujoco.mj_kinematics(model,data)
        mujoco.mj_comPos(model,data)
        mujoco.mju_quat2Mat(rotation,pos[3:7])
        r=rotation.reshape(3,3)
        measured=np.r_[r.T@vel[:3],vel[5]][[0,1,3]]
        # Unknowns are body vx, vy and body yaw rate. Preserve measured
        # vertical translation and measured roll/pitch rates.
        basis=np.zeros((model.nv,3))
        basis[:3,:2]=r[:,:2]
        basis[5,2]=1.
        other=vel-basis@measured
        fixed_legs=other.copy()
        fixed_legs[[6,7,8,10,11,12]]=0
        design,full,reduced,slip=[],[],[],[]
        for i,body in enumerate(bodies):
            contact=signal["contacts"][tick,i]
            normal=contact[8:11]
            tangent=r[:,0]-normal*(normal@r[:,0])
            tangent/=np.linalg.norm(tangent)
            lateral=np.cross(normal if normal[2]>0 else -normal,tangent)
            mujoco.mj_jac(model,data,jac,None,contact[5:8],body)
            constraint=np.stack((tangent,lateral))@jac
            design.extend(constraint@basis)
            full.extend(-constraint@other)
            reduced.extend(-constraint@fixed_legs)
            slip.extend(constraint@vel-contact[2:4])
        design=np.asarray(design)
        if np.linalg.cond(design)>100 or np.linalg.matrix_rank(design)<3:
            continue
        estimate=np.linalg.lstsq(design,full,rcond=None)[0]
        removed=np.linalg.lstsq(design,reduced,rcond=None)[0]
        result[tick]=np.r_[estimate-measured,removed-measured,np.abs(slip).max(), np.linalg.cond(design)]
    return result


def onset(p0,f0,p1,f1):
    """Compare closed loops with the stored tolerance of the paired reset replay."""
    n=min(len(p0["obs"]),len(p1["obs"]))
    m=min(len(f0["qpos_pre"]),len(f1["qpos_pre"]))
    specs=[
        ("requested",p0["requested"],p1["requested"],p1["t_infer_sim"],n,1e-7),
        ("applied",p0["command_applied"],p1["command_applied"],p1["t_infer_sim"],n,1e-7),
        ("obs_shared",p0["obs"][:,:38],p1["obs"][:,:38],p1["t_infer_sim"],n,2e-5),
        ("action",p0["action"],p1["action"],p1["t_infer_sim"],n,2e-5),
        ("target",f0["target"],f1["target"],f1["t_pre"],m,1e-5),
        ("effort",f0["qfrc_actuator"],f1["qfrc_actuator"],f1["t_pre"],m,5e-5),
        ("normal_load",f0["contacts"][:,:,1],f1["contacts"][:,:,1],f1["t_pre"],m,1e-3),
        ("body_vx_wz",p0["body_gt"][:,[0,5]],p1["body_gt"][:,[0,5]],p1["t_post"],n,1e-5),
    ]
    out={}
    for key,a,b,t,count,floor in specs:
        hit=np.flatnonzero(np.any(np.abs(a[:count]-b[:count])>floor,axis=1))
        out[key+"_first_s"]=float(t[hit[0]]) if len(hit) else None
    return out


def main():
    rows, order = [], []
    for arm,cases in PRIMARY.items():
        ident=identifier(arm)
        for domain in DOMAINS:
            for case in cases:
                trial=trace_path(ident,domain,case)
                base=trace_path("B0",domain,case)
                if not trial or not base:
                    continue
                p,f=arrays(trial/"policy.npz"),arrays(trial/"physics.npz")
                b,g=arrays(base/"policy.npz"),arrays(base/"physics.npz")
                order.append(dict(policy=ident,domain=domain,case=case,
                    **onset(b,g,p,f)))
                for label,path,x,y in ((ident,trial,p,f),("B0",base,b,g)):
                    reconstructed=rolling(path,y)
                    ticks=np.asarray(list(reconstructed),dtype=int)
                    if not len(ticks):
                        continue
                    values=np.asarray(list(reconstructed.values()))
                    n=len(x["obs"])
                    idx=np.minimum(y["policy_tick"][ticks].astype(int),n-1)
                    for phase,window,mask in windows(x):
                        keep=mask[idx]
                        if not keep.any():
                            continue
                        fields=np.sqrt((values[keep,:6]**2).mean(0))
                        rows.append(dict(policy=label,domain=domain,case=case,phase=phase,window=window,
                            samples=int(keep.sum()),vx_rmse=fields[0],vy_rmse=fields[1],wz_rmse=fields[2],
                            vx_no_leg_rmse=fields[3],vy_no_leg_rmse=fields[4],wz_no_leg_rmse=fields[5],
                            slip_recompute_error_max=values[keep,6].max(),condition_max=values[keep,7].max()))
    csv_save(RESULT/"kinematics.csv",rows)
    csv_save(RESULT/"onset.csv",order)


if __name__=="__main__":
    print("[DESKTOP_DRY_RUN] Rebuild wheel contact Jacobians from saved pre-step states",flush=True)
    main()
