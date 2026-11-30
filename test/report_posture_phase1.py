"""DESKTOP_DRY_RUN. Applied/requested physical tracking, paired gates, and training provenance."""
import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from evaluate_posture_phase1 import B0, CORE, case_sets
from analyze_control_characteristics import infer_initial, longest_episode, GT, CHANNELS

ROOT=Path(__file__).resolve().parents[1]
LIMITS=[ET.parse(ROOT/"sim2sim/robot/tita/urdf/tita.urdf").find(f".//joint[@name='joint_{side}_leg_{i}']/limit")
        for side in ("left","right") for i in range(1,5)]
SPEED_LIMIT=np.array([float(e.attrib["velocity"]) for e in LIMITS])
# Use the XML actually loaded into the simulator for hard position bounds.
ROBOT=ET.parse(ROOT/"sim2sim/robot/tita/mujoco_corrected/robot.xml")
Q_RANGE=np.array([np.fromstring(ROBOT.find(f".//joint[@name='joint_{side}_leg_{i}']").attrib["range"],sep=" ")
        for side in ("left","right") for i in range(1,5)])
def csv_save(path,rows):
    if not rows: return
    with path.open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
def read(path):
    with path.open() as f: return list(csv.DictReader(f))
def wrap(err):
    return (err+np.pi)%(2*np.pi)-np.pi
def tracking(y,goal):
    err=y-goal
    err[:,3:5]=wrap(err[:,3:5])
    return {axis+"_"+label:float(v[i]) for label,v in (
            ("mae",np.abs(err).mean(0)),("rmse",np.sqrt((err**2).mean(0))),
            ("bias",err.mean(0)),("max",np.abs(err).max(0))) for i,axis in enumerate(CHANNELS)}
def response(t,y,prior,goal,band):
    delta=goal-prior
    inside=np.abs(y-goal)<=max(band,.05*abs(delta))
    edges=np.diff(np.r_[False,inside,False].astype(int))
    starts=np.flatnonzero(edges==1)
    ends=np.flatnonzero(edges==-1)
    ok=starts[(ends-starts)>=50]
    fields={"settled":bool(len(ok)),"settle_s":t[ok[0]] if len(ok) else None,
            "reexit":bool((~inside[ok[0]:]).any()) if len(ok) else None}
    if abs(delta)<=band: return fields
    frac=(y-prior)/delta
    a,b=np.flatnonzero(frac>=.1),np.flatnonzero(frac>=.9)
    fields.update(rise_s=t[b[0]]-t[a[0]] if len(b) and len(a) else None,
                  overshoot_pct=100*max(0.,frac.max()-1))
    return fields

def analyze(folder):
    meta=json.loads((folder/"manifest.json").read_text())
    base=dict(policy=folder.parents[1].name,domain=folder.parent.name,case=folder.name,
              sha256=meta["checkpoint_sha256"])
    with np.load(folder/"policy.npz") as z:
        y=z["body_gt"][:,GT]; applied=z["command_applied"]; requested=z["requested"]
        phase=z["phase"];t=(np.rint(z["phase_time"]/.02).astype(int)+1)/50; xy=z["qpos"][:,:2]; yaw=z["body_gt"][:,8]
        obs=z["obs"]; assert np.allclose(obs[:,35:38],applied[:,3:],atol=1e-6)
    init=np.load(folder/"initial.npz")
    first=infer_initial(init["qpos"],init["qvel"])
    stats=[]; trans=[]; motor=[]
    for ph in np.unique(phase):
        mask=phase==ph
        idx=np.flatnonzero(mask)[0]
        dur=meta["segments"][ph][0]
        cmd=applied[mask]; request=requested[mask]; tt=t[mask]; actual=y[mask]
        stable=np.flatnonzero(np.all(np.isclose(cmd,request,atol=5e-7,rtol=0.),axis=1))
        reached=float(tt[stable[0]]) if len(stable) else None
        common=dict(**base,phase=int(ph),reached_s=reached,elapsed_s=tt[-1],
                    completed=bool(tt[-1]>=dur-1e-7))
        for win,select in (("all",tt>=.5),("late",tt>50.),("tail2",tt>dur-2.),
                           ("ramp",tt<(reached if reached else np.inf)),
                           ("post_ramp2",(tt>=(reached or np.inf))&(tt<(reached or np.inf)+2))):
            if not select.any(): continue
            for ref,goal in (("applied",cmd),("requested",request)):
                stats.append(dict(**common,window=win,ref=ref,n=int(select.sum()),**tracking(actual[select],goal[select])))
        origin=init["qpos"][:2] if idx==0 else xy[idx-1]
        yaw0=np.arctan2(2*(init["qpos"][3]*init["qpos"][6]+init["qpos"][4]*init["qpos"][5]),
                        1-2*(init["qpos"][5]**2+init["qpos"][6]**2)) if idx==0 else yaw[idx-1]
        path=xy[mask]-origin
        heading=np.unwrap(np.r_[yaw0,yaw[mask]])[1:]-yaw0
        delta=np.linalg.norm(path,axis=1)
        for i,axis in enumerate(CHANNELS):
            prior=y[idx-1,i] if idx else first[i]
            band=(.02,.02,.02,np.deg2rad(.5),np.deg2rad(.5),.005)[i]
            trans.append(dict(**common,axis=axis,**response(tt,actual[:,i],prior,request[-1,i],band),
                        displacement_m=delta[-1],max_displacement_m=delta.max(),
                        cross_track_max_m=np.abs(path@[-np.sin(yaw0),np.cos(yaw0)]).max(),
                        heading_max_deg=np.rad2deg(np.abs(heading).max()),heading_rate_deg_s=np.rad2deg(heading[-1])/tt[-1]))
    with np.load(folder/"physics.npz") as z:
        tau=z["postclip"]; raw=z["preclip"]; q=z["qpos_post"][:,7:]; dq=z["qvel_post"][:,6:]
        loads=z["nonwheel_load"]; contacts=z["contacts"]; dt=meta["dt_physics"]
        for i,joint in enumerate(meta["joints"]):
            clipped=np.abs(raw[:,i])>meta["torque_limit"][i]+1e-7
            motor.append(dict(**base,joint=joint,rms=np.sqrt(np.mean(tau[:,i]**2)),
                peak=np.abs(tau[:,i]).max(),rate_peak=np.abs(np.diff(tau[:,i])).max()/dt if len(tau)>1 else 0,
                saturation=clipped.mean(),longest_clip_s=longest_episode(clipped,dt),
                hard_q=int(((q[:,i]<Q_RANGE[i,0])|(q[:,i]>Q_RANGE[i,1])).sum()),
                speed_above_urdf=int((np.abs(dq[:,i])>SPEED_LIMIT[i]).sum()),
                max_abs_dq=np.abs(dq[:,i]).max(),base_ticks=int((loads[:,0]>1).sum()),knee_ticks=int((loads[:,1]>1).sum()),
                slip_rms=np.sqrt(np.mean(contacts[:,:,2:4]**2)),both_contact_rate=(contacts[:,:,0]>0).all(1).mean(),
                complete=meta["evidence_status"]=="PASS"))
    return stats,trans,motor

def gates(stats,trans,motor,screen,domain,pol):
    idx={(r["policy"],r["case"],r["window"]):r for r in stats if r["ref"]=="applied" and int(r["phase"])==0 and r["domain"]==domain}
    failures=[]
    def check(name,case,axis,new,old,margin):
        if new>old+margin+1e-8:
            failures.append(dict(policy=pol,domain=domain,gate=name,case=case,axis=axis,
                                 candidate=new,baseline=old,allowed_increase=margin))
    def value(policy,case,window,key):
        return float(idx[policy,case,window][key])
    core_complete=True
    for case in screen:
        if case.startswith("sequence"): continue
        for w in ("all","late"):
            if (pol,case,w) not in idx:
                failures.append(dict(policy=pol,domain=domain,gate="missing_window",case=case,axis=w))
                core_complete &= case not in CORE
                continue
            for axis,margin in (("vx",.01),("vy",.01),("wz",.02),("roll",np.deg2rad(1)),("pitch",np.deg2rad(1))):
                new=value(pol,case,w,axis+"_mae"); old=value("B0",case,w,axis+"_mae")
                check(w+"_regression",case,axis,new,old,margin)
                if axis in ("vx","vy","wz"):
                    cut=.08 if axis=="vy" else .1
                    if old<cut and new>=cut:
                        check(w+"_existing_screen",case,axis,new,0,cut-1e-7)
            if case in (*CORE,"curve_right_high"):
                check(w+"_height_regression",case,"height",value(pol,case,w,"height_mae"),
                      value("B0",case,w,"height_mae"),.005)
    for case,cut in (("height_up",.01),("curve_height",.05),("combined",.05)):
        if (pol,case,"late") in idx and (domain=="sim100" or case=="height_up"):
            check("height_goal",case,"height",value(pol,case,"late","height_mae"),0,cut)
    tr={(r["policy"],r["case"],int(r["phase"]),r["axis"]):r for r in trans if r["domain"]==domain}
    for (p,c,ph,a),r in tr.items():
        if p!=pol or c not in screen: continue
        b=tr["B0",c,ph,a]
        if a=="vx" and (c=="stop" or (c.startswith("sequence") and ph in (0,5))):
            for key in ("displacement_m","max_displacement_m"):
                check("stop",c+f"/{ph}",key,float(r[key]),float(b[key]),.02)
        if c.startswith("sequence") and ph>0 and a in ("vx","wz"):
            if b["settle_s"] not in (None,""):
                check("transition",c+f"/{ph}",a,float(r["settle_s"]) if r["settle_s"] not in (None,"") else float(r["elapsed_s"])+1,
                      float(b["settle_s"]),.2)
        if a=="vx" and c in ("forward_nominal","reverse_nominal","forward_12","forward_14","forward_high","reverse_high"):
            for key,floor in (("heading_max_deg",1),("cross_track_max_m",.05)):
                old=float(b[key]); check("path",c,key,float(r[key]),old,max(.05*old,floor))
    joints={(r["policy"],r["case"],r["joint"]):r for r in motor if r["domain"]==domain}
    for (p,c,j),r in joints.items():
        if p!=pol or c not in screen: continue
        b=joints["B0",c,j]
        for key,f in (("rms",.1),("saturation",.005)):
            old=float(b[key]); check("motor",c,j+"/"+key,float(r[key]),old,f*old if key=="rms" else f)
        for key in ("hard_q","speed_above_urdf","knee_ticks","base_ticks"):
            if float(b[key])==0: check("new_limit_contact",c,j+"/"+key,float(r[key]),0,0)
        if str(r["complete"])!="True" and str(b["complete"])=="True":
            check("early_termination",c,j,1,0,0)
    core=np.mean([value(pol,c,"late","height_mae") for c in CORE]) if core_complete else np.nan
    base_core=np.mean([value("B0",c,"late","height_mae") for c in CORE])
    return failures,dict(policy=pol,domain=domain,core_height_mm=core*1000,baseline_core_mm=base_core*1000,
        height_reduction_pct=100*(1-core/base_core),passes_height25=core<=.75*base_core,
        failures=len(failures),**{c+"_mm":value(pol,c,"late","height_mae")*1000 if (pol,c,"late") in idx else None
                       for c in ("height_up","curve_height","combined")})
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--include-extended-baseline",action="store_true")
    parser.add_argument("--analysis-dir",type=Path)
    args=parser.parse_args()
    result=args.analysis_dir or args.root/"analysis"
    result.mkdir(parents=True,exist_ok=True)
    _,suites=case_sets()
    s=[];t=[];j=[]
    for folder in sorted((args.root/"eval").glob("*")):
        if not folder.is_dir(): continue
        for domain in ("sim100","sim1"):
            block=[[],[],[]]
            for path in sorted((folder/domain).glob("*/manifest.json")):
                if folder.name=="B0" and path.parent.name not in suites["screen"] and not args.include_extended_baseline:
                    continue
                cache=path.parent/"physical_metrics.json"
                if args.analysis_dir:
                    rows=analyze(path.parent)
                elif not cache.exists() or cache.stat().st_mtime < Path(__file__).stat().st_mtime:
                    rows=analyze(path.parent)
                    cache.write_text(json.dumps(rows,allow_nan=False,default=lambda v:v.item())+"\n")
                else: rows=json.loads(cache.read_text())
                for a,b in zip(block,rows): a.extend(b)
            for a,b in zip((s,t,j),block): a.extend(b)
    for key,rows in (("tracking",s),("transitions",t),("actuation",j)):
        csv_save(result/(key+".csv"),rows)
    failures=[];summary=[]
    for pol in sorted({row["policy"] for row in s}):
        for domain in ("sim100","sim1"):
            names={r["case"] for r in j if r["policy"]==pol and r["domain"]==domain}
            if not set(suites["screen"])<=names: continue
            f,r=gates(s,t,j,suites["screen"],domain,pol)
            failures.extend(f);summary.append(r)
    csv_save(result/"screen.csv",summary)
    csv_save(result/"gate_failures.csv",failures)
    print(json.dumps(summary,indent=2,default=lambda v:v.item()))
if __name__=="__main__":
    main()
