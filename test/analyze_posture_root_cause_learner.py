"""DESKTOP_DRY_RUN. Frozen critics and rewards on recorded Native transitions."""
import numpy as np
import torch

from analyze_posture_followup import nstep
from analyze_posture_root_cause import PHASE1, PHASE2, PHASE3, RESULT, WHEELS
from analyze_posture_root_cause import actor_tools, arrays, checkpoint_paths, identifier, load
from report_posture_phase1 import csv_save


def networks(path, metadata):
    from flash_rl.agents.flashSAC.network import FlashSACDoubleCritic
    cfg = metadata["agent"]
    args = [cfg[b] for b in ("critic_num_blocks","critic_hidden_dim","critic_num_bins","critic_min_v","critic_max_v")]
    for file in ("critic.pt", "target_critic.pt"):
        net = FlashSACDoubleCritic(args[0], metadata["critic_obs_dim"]+metadata["action_dim"], *args[1:])
        state = torch.load(path/file,map_location="cpu",weights_only=True)["network_state_dict"]
        net.load_state_dict(state)
        yield net.eval()


def denominator(path,cfg):
    state=torch.load(path/"reward_normalizer.pt",map_location="cpu",weights_only=True)
    return max(float((state["G_rms_var"]+1e-8).sqrt()),float(state["G_r_max"])/cfg["normalized_G_max"])


def commands(motion):
    x,w=motion[:,0],motion[:,2]
    names=np.full(len(x),"stop",dtype="<U16")
    names[(x>.05)&(np.abs(w)<=.1)]="forward"
    names[(x<-.05)&(np.abs(w)<=.1)]="reverse"
    names[(np.abs(x)<=.05)&(w>.1)]="left_turn"
    names[(np.abs(x)<=.05)&(w<-.1)]="right_turn"
    for sign, side in ((1,"forward"),(-1,"reverse")):
        names[(sign*x>.05)&(w>.1)]=side+"_left"
        names[(sign*x>.05)&(w<-.1)]=side+"_right"
    return names


def recompute():
    import train_posture_phase1 as training
    from evaluate_posture_phase3 import torch_policy

    training.train.runtime.setup_imports(False)
    from flash_rl.agents.flashSAC.update import _compute_categorical_td_target, _select_min_q_log_probs

    torch.set_num_threads(1)
    checkpoints=checkpoint_paths()
    predict=actor_tools(checkpoints)
    critic_rows,reward_rows, projection_rows=[],[],[]
    subjects=("B0","B1","H1","H2","H3","W1","P2H","Z25","V25")
    for arm in subjects:
        policy=identifier(arm)
        path=checkpoints[policy]
        model=torch_policy(path)
        meta=load(path/"ddt.json")
        cfg=meta["agent"]
        critic,target=networks(path,meta)
        temp=torch.load(path/"temperature.pt",map_location="cpu",weights_only=True)["network_state_dict"]["log_temp"].exp()
        den=denominator(path,cfg)
        atoms=torch.linspace(cfg["critic_min_v"],cfg["critic_max_v"],cfg["critic_num_bins"])
        for source in ("B0_73101","B0_73102","H1_73101","H1_73102","H2_73101","H3_73101","B1_73101"):
            folder=PHASE2/"diagnostics"/source
            info=load(folder/"manifest.json")
            z=arrays(folder/"transitions.npz")
            nt,ne=z["actor_obs"].shape[:2]
            tick,world=np.unravel_index(np.random.default_rng(82001).choice((nt-2)*ne,2048,replace=False),(nt-2,ne))
            obs=z["actor_obs"][tick,world]
            crit=z["critic_obs"][tick,world]
            vx=crit[:,0]/2
            motion=z["velocity_applied"][tick,world]
            modes=commands(motion)
            a=predict(policy,obs,vx)
            b=predict("B0",obs,vx)
            gain=np.array(meta["action_gain_positive"],dtype=np.float32)
            assert meta["action_gain_positive"]==meta["action_gain_negative"]
            a,b=a/gain,b/gain
            c,d=a.copy(),a.copy()
            c[:,WHEELS]+=(b[:,WHEELS]-a[:,WHEELS]).mean(1,keepdims=True)
            dif=(b[:,WHEELS]-a[:,WHEELS])/2
            d[:,WHEELS]+=dif-dif[:,::-1]
            a0=a.copy()
            a0[:]=z["action"][tick,world]
            terms=z["terms"][:,:ne].copy()
            raw=z["reward"][:,:ne]
            dt=info["dt"]
            np.testing.assert_allclose(terms.sum(-1)*dt,raw,atol=1e-5,rtol=0)
            i=info["terms"].index("base_height_l2")
            h=z["height_error"][:,:ne]
            weight={"H1":-50,"H2":-100,"H3":-250,"W1":-25,"P2H":-25,"Z25":-25,"V25":-25}.get(arm,-10)
            shape=h**2
            if arm=="P2H":
                shape=np.where(np.abs(h)>.02,.04*np.abs(h)-.0004,shape)
            terms[:,:,i]=weight*shape*z["upright"][:,:ne]
            rebuilt=terms.sum(-1)*dt
            terminated,truncated=z["terminated"][:,:ne],z["truncated"][:,:ne]
            total,spans=nstep(rebuilt,terminated,truncated,cfg["gamma"])
            end=tick+spans[tick,world]-1
            nobs=z["actor_next"][end,world]
            nx=z["critic_next"][end,world]
            if meta["actor_obs_dim"]==39:
                nobs=np.column_stack((nobs,nx[:,0]/2 if arm=="V25" else np.zeros(len(nx))))
            with torch.inference_mode(), torch.random.fork_rng():
                torch.manual_seed(82002)
                inputs=torch.from_numpy(crit)
                q0=critic(inputs,torch.from_numpy(a),training=False)[0].amin(0).numpy()
                np.testing.assert_equal(len(q0),len(tick))
                for label,act in (("B0",b),("common_from_B0",c),("differential_from_B0",d),("logged",a0)):
                    if np.abs(act).max()>1.0001:
                        valid=np.abs(act).max(1)<=1.0001
                    else:
                        valid=np.ones(len(act),bool)
                    q=critic(inputs,torch.from_numpy(act.clip(-1,1)),training=False)[0].amin(0).numpy()
                    for mode in np.unique(modes):
                        keep=valid&(modes==mode)
                        if keep.any():
                            critic_rows.append(dict(policy=policy,source=source,mode=mode,action=label,n=int(keep.sum()),
                                q_delta=float((q-q0)[keep].mean()),fraction_preferred=float(np.mean(q[keep]>q0[keep]))))
                next_a,detail=model.actor(torch.from_numpy(nobs.astype(np.float32, copy=False)),training=False)
                next_q,detail_q=target(torch.from_numpy(nx),next_a,training=False)
                logs=_select_min_q_log_probs(next_q,detail_q["log_prob"])
                done=torch.from_numpy(terminated[end,world]).float()
                discount=torch.from_numpy((cfg["gamma"]**spans[tick,world]).astype(np.float32))
                entropy=temp*detail["log_prob"]
                rr=torch.from_numpy(total[tick,world]/den)
                target_args=dict(target_log_probs=logs,done=done,actor_entropy=entropy,gamma=discount,
                    num_bins=cfg["critic_num_bins"],min_v=cfg["critic_min_v"],max_v=cfg["critic_max_v"])
                project=getattr(_compute_categorical_td_target,"_torchdynamo_orig_callable",_compute_categorical_td_target)
                mass=project(reward=rr,**target_args)
                np.testing.assert_allclose(mass.sum(1).numpy(),1,atol=1e-5)
                projected=(mass*atoms).sum(1).numpy()
                for mode in np.unique(modes):
                    keep=modes==mode
                    projection_rows.append(dict(policy=policy,source=source,mode=mode,n=int(keep.sum()),
                        denominator=den,raw_nstep=float(total[tick,world][keep].mean()),normalized_nstep=float(rr.numpy()[keep].mean()),
                        projected_target=float(projected[keep].mean()),timeout_bootstrap_rows=int(truncated[end,world][keep].sum()),
                        actual_terminal_rows=int(terminated[end,world][keep].sum())))
                    for term,num in zip(info["terms"],(terms[tick,world]*dt)[keep].mean(0)):
                        reward_rows.append(dict(policy=policy,source=source,mode=mode,term=term,n=int(keep.sum()),
                            weight_dt_mean=float(num)))
    csv_save(RESULT/"critic_action_preferences.csv",critic_rows)
    csv_save(RESULT/"reward_terms_reconstructed.csv",reward_rows)
    csv_save(RESULT/"nstep_reconstructed.csv",projection_rows)



def stop_reference():
    rows=[]
    for folder in sorted((PHASE2/"diagnostics").glob("*_*")):
        if not (folder/"transitions.npz").is_file():
            continue
        info=load(folder/"manifest.json")
        z=arrays(folder/"transitions.npz")
        nt,ne=z["actor_obs"].shape[:2]
        stop=(np.abs(z["velocity_applied"][:,:ne])<=np.array([.02,.02,.03])).all(2)
        reset=z["elapsed_ticks"][:,:ne]<=1
        position=z["root_position"][:,:,:2]
        actual=z["terms"][:,:ne,info["terms"].index("zero_command_position_drift")]
        for world in range(ne):
            active=stop[:,world]
            start=np.flatnonzero(active & (~np.r_[False,active[:-1]] | reset[:,world]))
            for first in start:
                end=first+1
                while end<nt and active[end] and not reset[end,world]:
                    end+=1
                if end-first<50:
                    continue
                sl=slice(first,end)
                distance=np.linalg.norm(position[sl,world]-position[first,world],axis=1)
                current=np.linalg.norm(position[sl,world]-z["anchor"][sl,world,:2],axis=1)
                latched=z["latch"][sl,world]
                original=actual[sl,world]
                np.testing.assert_allclose(original,np.exp(-8*current)*latched,atol=3e-5,rtol=1e-5)
                fixed=np.exp(-8*distance)*latched
                rows.append(dict(run=folder.name,world=world,start=first,end=end,seconds=(end-first)*info["dt"],
                    fixed_world_max_m=float(distance.max()),current_anchor_max_m=float(current.max()),
                    active_fraction=float(latched.mean()),actual_reward_sum=float(original.sum()*info["dt"]),
                    fixed_reference_reward_sum=float(fixed.sum()*info["dt"]),
                    fixed_minus_actual=float((fixed-original).sum()*info["dt"])))
    csv_save(RESULT/"stop_reference_reward.csv",rows)


def learner_scales():
    rows=[]
    for phase in (PHASE1,PHASE2,PHASE3):
        for path in sorted((phase/"train").glob("*/support.jsonl")):
            import json
            for line in path.read_text().splitlines():
                d=json.loads(line)
                rows.append(dict(run=path.parent.name,step=d["step"],denominator=d["denom"],outside=d["outside"],
                    raw_median=d["raw_nstep"][1],normalized_median=d["normalized_nstep"][1]))
    csv_save(RESULT/"learner_scales.csv",rows)


if __name__=="__main__":
    print("[DESKTOP_DRY_RUN] Frozen critic preferences and categorical targets on recorded Native samples",flush=True)
    learner_scales()
    recompute()
    stop_reference()
