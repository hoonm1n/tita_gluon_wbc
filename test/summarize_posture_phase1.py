"""DESKTOP_DRY_RUN. Audit saved Phase 1 runs and make physical performance summaries."""
import argparse
import json
import os
from pathlib import Path
from collections import Counter

import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from report_posture_phase1 import csv_save,read,tracking
from evaluate_posture_phase1 import B0,CORE,case_sets,ctrl

def rows(path):
    return [json.loads(l) for l in path.read_text().splitlines()]
def idxstats(items):
    return {(r["policy"],r["domain"],r["case"]):r for r in items
        if r["phase"]=="0" and r["ref"]=="applied" and r["window"]=="late"}
def diff(a,b,prefix=""):
    if isinstance(a,dict) and isinstance(b,dict):
        return {k:v for name in sorted(set(a)|set(b)) for k,v in diff(a.get(name),b.get(name),prefix+"/"+name).items()}
    return {} if a==b else {prefix:[a,b]}
def link(src,dst):
    if not dst.exists():
        dst.symlink_to(os.path.relpath(src,dst.parent),target_is_directory=src.is_dir())

def evaluation_audit(root, analysis):
    baseline = root/"eval/B0"
    _, baseline_bundle = ctrl.verify_bundle(B0)
    s0 = json.loads((root/"S0/reproduction.json").read_text())
    for record in s0:
        case = record["case"]
        saved = root.parent/"control_characteristics"/case
        recreated = root/"S0"/case
        for file, fields in (("policy", ("obs", "action", "body_gt", "command_applied")),
                             ("physics", ("preclip", "postclip", "contacts"))):
            with np.load(saved/(file+".npz")) as old, np.load(recreated/(file+".npz")) as new:
                for key in fields:
                    np.testing.assert_array_equal(old[key], new[key], err_msg=f"{case}/{file}/{key}")

    def assert_arrays_match(first, second, fields):
        with np.load(first) as a, np.load(second) as b:
            for key in fields:
                np.testing.assert_array_equal(a[key], b[key], err_msg=f"{second}/{key}")

    _, suites = case_sets()
    simulation = {}
    export_parity = {"B0": baseline_bundle["parity"]}
    for policy_dir in sorted((root/"eval").iterdir()):
        if not policy_dir.is_dir() or policy_dir == baseline:
            continue
        result = json.loads((policy_dir/"complete.json").read_text())
        _, bundle = ctrl.verify_bundle(Path(result["checkpoint"]))
        assert result["actor"] == bundle["checkpoint_sha256"]
        export_parity[policy_dir.name] = bundle["parity"]
        suite = "screen" if result["step"] == 10000 else "mid"
        simulation[policy_dir.name] = {}
        for domain in ("sim100", "sim1"):
            folder = policy_dir/domain
            cases = sorted(folder.glob("*/manifest.json"))
            assert {p.parent.name for p in cases} == set(suites[suite])
            for path in cases:
                trial = path.parent
                base = baseline/domain/trial.name
                a = json.loads((base/"manifest.json").read_text())
                b = json.loads(path.read_text())
                assert b["checkpoint_sha256"] == result["actor"]
                assert b["onnx_sha256"] == bundle["onnx_sha256"]
                assert b["saved_config_sha256"] == bundle["config_sha256"]
                assert ctrl.sha256(trial/"config.json") == b["effective_config_sha256"]
                for key in ("checkpoint_sha256", "onnx_sha256", "saved_config_sha256",
                            "effective_config_sha256", "wall_seconds", "started_monotonic_ns"):
                    a.pop(key)
                    b.pop(key)
                assert a == b, (path, diff(a, b))
                configs = [json.loads((p/"config.json").read_text()) for p in (base, trial)]
                for config in configs:
                    config["policy"].pop("path")
                    for key in ("checkpoint", "checkpoint_sha256", "onnx_sha256", "sources"):
                        config["policy_interface"].pop(key)
                assert configs[0] == configs[1], path
                assert_arrays_match(base/"initial.npz", trial/"initial.npz", ("qpos","qvel","last_action","ctrl"))
                assert_arrays_match(base/"policy.npz", trial/"policy.npz",
                                    ("tick", "phase", "requested", "command_limited", "command_applied"))
            simulation[policy_dir.name][domain] = len(cases)

    native = {}
    paired_native = baseline/"native_screen"
    with np.load(paired_native/"draws.npz") as z:
        fields = z.files
    for path in sorted((root/"eval").glob("*_10000/native_screen/manifest.json")):
        trial = path.parent
        data = json.loads(path.read_text())
        result = json.loads((trial.parent/"complete.json").read_text())
        assert data["checkpoint_sha256"] == result["actor"]
        assert_arrays_match(paired_native/"draws.npz", trial/"draws.npz", fields)
        assert_arrays_match(paired_native/"rollout.npz", trial/"rollout.npz", ("names", "requested"))
        native[trial.parent.name] = data["worlds"]
    assert len(native) == 4 and len(simulation) == 8
    assert all(r["samples"] >= 256 and r["max_abs_error"] < 1e-5 for r in export_parity.values())
    ctrl.output_json(analysis/"evaluation_audit.json",
        dict(s0_identical=len(s0), paired_simulation=simulation, paired_native=native, export_parity=export_parity))

def train_audit(root, analysis):
    records=[]
    sha=ctrl.sha256
    for run in sorted((root/"train").glob("*/protocol.json")):
        folder=run.parent
        cfg=json.loads(run.read_text())
        for path,expected in cfg["checkpoint_files"].items():
            assert sha(Path(path))==expected, path
        for path,expected in cfg["training_sources"].items():
            assert sha(Path(cfg["source"])/path)==expected, path
        assert sha(Path(__file__).with_name("train_posture_phase1.py"))==cfg["wrapper_sha256"]
        label=folder.name
        job=root/"eval"/(label+"_10000")/"complete.json"
        if not job.exists(): continue
        checkpoint=Path(json.loads(job.read_text())["checkpoint"])
        stem=checkpoint.parent.name
        provenance={}
        for tag in ("args.json","metrics.jsonl","result.json","summary.md"):
            src=root.parent/(stem+"_"+tag)
            link(src,folder/tag)
        result=json.loads((folder/"result.json").read_text())
        assert result["evidence_status"]=="PASS" and result["updates"]==19948
        assert Path(result["checkpoint"])==checkpoint
        for step in (5000,10000):
            cp=checkpoint.parent/f"model_{step}"
            link(cp,folder/f"model_{step}")
            provenance[str(step)]={p.name:sha(p) for p in cp.iterdir() if p.is_file()}
            parent_env=yaml.safe_load((B0/"mjlab_env.yaml").read_text())
            saved_env=yaml.safe_load((cp/"mjlab_env.yaml").read_text())
            envdiff=diff(parent_env,saved_env)
            allowed={"/rewards/base_height_l2/weight","/rewards/flat_orientation_l2/weight","/seed"}
            assert set(envdiff)<=allowed,envdiff
            observed=[saved_env["rewards"][k]["weight"] for k in ("base_height_l2","flat_orientation_l2")]
            assert observed==cfg["weights"] and saved_env["seed"]==cfg["seed"]
            assert (cp/"env.yaml").read_bytes()==(B0/"env.yaml").read_bytes()
            learner=diff(json.loads((B0/"agent.json").read_text()), json.loads((cp/"agent.json").read_text()))
            assert set(learner)<={"/agent/load_optimizer","/agent/load_reward_normalizer","/agent/seed"}
            assert provenance[str(step)]["actor.pt"]==json.loads((cp/"sim2sim/actor/manifest.json").read_text())["checkpoint_sha256"]
            provenance[str(step)].update(env_diff=envdiff,learner_diff=learner)
        assert result["checkpoint_sha256"]==provenance["10000"]["actor.pt"]
        data=rows(folder/"metrics.jsonl"); terms=rows(folder/"terms.jsonl"); sup=rows(folder/"support.jsonl")
        assert [r["step"] for r in data]==[r["step"] for r in terms]==[r["step"] for r in sup]==list(range(100,10001,100))
        for step in (5000,10000):
            subset=[r for r in data if step-1000<r["step"]<=step]
            tailterms=[r for r in terms if step-1000<r["step"]<=step]
            tailsup=[r for r in sup if step-1000<r["step"]<=step]
            vals=lambda key: np.mean([r[key] for r in subset if key in r])
            rec=dict(policy=label,step=step,sha256=provenance[str(step)]["actor.pt"],updates=subset[-1]["updates"],
                     transitions_per_second=subset[-1]["transitions_per_second"],
                     denom=tailsup[-1]["denom"],outside_mass_max=max(r["outside"] for r in sup if r["step"]<=step),
                     edge_mass_max=max(r["edge"] for r in sup if r["step"]<=step),
                     raw_nstep_median=tailsup[-1]["raw_nstep"][1],
                     normalized_nstep_median=tailsup[-1]["normalized_nstep"][1],
                     return_absmax=tailsup[-1]["return_absmax"],
                     episode_return=vals("episode_return_mean"),last1k_height_mm=1000*vals("env/Episode_Metrics/height_error_m"),
                     last1k_roll_deg=np.rad2deg(vals("env/Episode_Metrics/roll_error_rad")),
                     last1k_pitch_deg=np.rad2deg(vals("env/Episode_Metrics/pitch_error_rad")),
                     episode_height_term=vals("env/Episode_Reward/base_height_l2"),
                     height_abs_share=np.mean([r["fractional_absolute"]["base_height_l2"] for r in tailterms]),
                     h_plateau_fraction=np.mean([r["groups"]["plateau"]["n"]/(r["groups"]["moving"]["n"]+r["groups"]["stop"]["n"]) for r in tailterms]))
            records.append(rec)
        ctrl.output_json(analysis/(label+"_checkpoints.json"),provenance)
        # The offline directory is also recorded verbatim in the console logs.
        for line in (root/"train"/(label+".log")).read_text().splitlines():
            if "Run data is saved locally in " in line:
                path=Path(line.split("Run data is saved locally in ",1)[1].strip())
                if path.is_dir(): link(path,folder/"wandb_offline")
    csv_save(analysis/"training_audit.csv",records)

def native_report(root, analysis):
    out=[]
    for manifest in sorted((root/"eval").glob("*/native_*/manifest.json")):
        m=json.loads(manifest.read_text());z=np.load(manifest.parent/"rollout.npz")
        frames=z["frames"];failures=z["reason"]
        for i,(name,n) in enumerate(zip(z["names"],z["first_failure"])):
            stop=len(frames) if n==-1 else n+1
            y=frames[:stop,i,6:12];cmd=frames[:stop,i,:6]
            row=dict(policy=manifest.parents[1].name,suite=m["suite"],case=name,draw=i%m["draws_per_case"],
                     duration=stop*.02,complete=n==-1,first_failure=failures[i],window="all")
            for ref,goal in (("applied",cmd),("requested",z["requested"][:stop,i])):
                out.append(dict(**row,ref=ref,**(tracking(y[25:],goal[25:]) if stop>25 else {})))
                if n==-1:
                    out.append(dict(**{**row,"window":"late"},ref=ref,**tracking(y[-500:],goal[-500:])))
    csv_save(analysis/"native_physical.csv",out)
    late={ (r["policy"],r["case"]):r for r in out
           if r["suite"]=="screen" and r["ref"]=="applied" and r["window"]=="late" }
    pairs=[]
    for (policy,case),r in late.items():
        if policy=="B0" or ("B0",case) not in late:
            continue
        b=late["B0",case]
        pairs.append(dict(policy=policy,case=case,**{
            k+"_mae_delta":r[k+"_mae"]-b[k+"_mae"] for k in ("vx","vy","wz","roll","pitch","height")}))
    csv_save(analysis/"native_paired_deltas.csv",pairs)

def figures(root,f,index,compare):
    pols=["B0"]+sorted({p for p,d,c in index if p.endswith("10000")})
    cases=["height_up","forward_high","reverse_high","left_high","right_high","curve_height","combined"]
    fig,axs=plt.subplots(1,2,figsize=(13,3+len(pols)*.3),layout="constrained")
    for ax,dom in zip(axs,("sim100","sim1")):
        v=np.array([[float(index[p,dom,c]["height_mae"])*1000 if (p,dom,c) in index else np.nan for c in cases] for p in pols])
        im=ax.imshow(v,cmap="YlOrRd",vmin=0,vmax=max(75,np.nanmax(v)),aspect="auto")
        for (i,k),x in np.ndenumerate(v):
            ax.text(k,i,f"{x:.1f}",ha="center",va="center",color="white" if x>.72*im.get_clim()[1] else "black")
        ax.set(xticks=range(len(cases)),xticklabels=cases,yticks=range(len(pols)),yticklabels=pols,title=dom+"  |  height MAE (mm)")
        ax.tick_params(axis="x",rotation=35)
    fig.savefig(f/"height_by_condition.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,dom in zip(axs,("sim100","sim1")):
        for r in compare:
            if r["domain"]!=dom:continue
            ax.scatter(r["worst_vx_increase"],r["height_mm"])
            ax.annotate(r["policy"].split("_")[0],(r["worst_vx_increase"],r["height_mm"]),xytext=(3,4),textcoords="offset points")
        ax.axvline(.01,color=".5",ls="--"); ax.set(title=dom,xlabel="Worst condition vx MAE increase (m/s)",ylabel="Driving height MAE (mm)")
    fig.savefig(f/"height_speed_tradeoff.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(12,6),layout="constrained")
    for ax,c in zip(axs.ravel(),("height_up","curve_height","combined","forward_high")):
        for p in pols:
            path=root/"eval"/p/"sim100"/c/"policy.npz"
            if not path.exists():continue
            with np.load(path) as z:
                tt=z["t_post"]; ax.plot(tt,z["body_gt"][:,9],label=p.split("_")[0],lw=1)
                if p=="B0":
                    ax.plot(tt,z["command_applied"][:,5],"k--",lw=1,label="Applied")
                    ax.plot(tt,z["requested"][:,5],"k:",lw=1,label="Requested")
        ax.set(xlabel="Time (s)",ylabel="Height (m)",title=c)
    axs[0,0].legend(ncol=3,fontsize=7)
    fig.savefig(f/"height_response.png",dpi=160);plt.close(fig)

    fig,axs=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    for train in sorted((root/"train").glob("*/support.jsonl")):
        support=rows(train)
        terms=rows(train.with_name("terms.jsonl"))
        label=train.parent.name.split("_")[0]
        steps=[r["step"] for r in support]
        axs[0,0].plot(steps,[r["denom"] for r in support],label=label)
        axs[0,1].plot(steps,[r["normalized_nstep"][1] for r in support],label=label)
        axs[1,0].plot(steps,[100*r["fractional_absolute"]["base_height_l2"] for r in terms],label=label)
        axs[1,1].plot(steps,[r["outside"] for r in support],label=label)
    for ax,y in zip(axs.ravel(),("Reward normalizer denominator","Median normalized n-step reward",
                                 "Height share of absolute terms (%)","Mass outside critic support")):
        ax.set(xlabel="Vector step",ylabel=y)
    axs[0,0].legend()
    fig.savefig(f/"reward_diagnostics.png",dpi=160);plt.close(fig)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--analysis-dir",type=Path)
    a=p.parse_args()
    root=a.root.resolve()
    analysis=a.analysis_dir or root/"analysis"
    evaluation_audit(root,analysis)
    train_audit(root,analysis)
    native_report(root,analysis)
    index=idxstats(read(analysis/"tracking.csv"));summary=[];pairs=[];pareto=[]
    screen=case_sets()[1]["screen"]
    for p in ["B0",*sorted({p for p,d,c in index if p.endswith("10000")})]:
        for dom in ("sim100","sim1"):
            cases=[c for c in screen if (p,dom,c) in index and not c.startswith("sequence")]
            if not all(c in cases for c in CORE):continue
            def mae(pol,c,k):
                return float(index[pol,dom,c][k+"_mae"])
            row=dict(policy=p,domain=dom,height_mm=np.mean([mae(p,c,"height") for c in CORE])*1000)
            for k in ("vx","vy","wz","roll","pitch","height"):
                delta=[mae(p,c,k)-mae("B0",c,k) for c in cases]
                row["worst_"+k+"_increase"]=max(delta)
                row["worst_"+k+"_case"]=cases[np.argmax(delta)]
            for axis in ("roll","pitch"):
                subset=[c for c in cases if c in ("combined","pose_joint","stop_"+axis)]
                row["commanded_"+axis+"_mae_deg"]=np.rad2deg(np.mean([mae(p,c,axis) for c in subset]))
            for c in cases:
                for other in ("B0","B1_s42_10000"):
                    if (other,dom,c) not in index:continue
                    pairs.append(dict(policy=p,domain=dom,case=c,against=other,**{k+"_mae_delta":mae(p,c,k)-mae(other,c,k) for k in ("vx","vy","wz","height","roll","pitch")}))
            summary.append(row)
    for dom in ("sim100","sim1"):
        subset=[r for r in summary if r["domain"]==dom]
        if not subset: continue
        stop={r["policy"]:float(r["max_displacement_m"]) for r in read(analysis/"transitions.csv")
              if r["domain"]==dom and r["case"]=="stop" and r["axis"]=="vx"}
        vals=np.array([[r["height_mm"],r["commanded_roll_mae_deg"],r["commanded_pitch_mae_deg"],r["worst_vx_increase"],
                     r["worst_wz_increase"],stop[r["policy"]]] for r in subset])
        for row,x in zip(subset,vals):
            pareto.append(dict(policy=row["policy"],domain=dom,nondominated=not np.any(np.all(vals<=x,axis=1)&np.any(vals<x,axis=1)),stop_max_m=x[-1]))
    csv_save(analysis/"paired_deltas.csv",pairs);csv_save(analysis/"operating_points.csv",summary)
    csv_save(analysis/"pareto.csv",pareto)
    figures(root,analysis,index,summary)
if __name__=="__main__":
    main()
