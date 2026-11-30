"""TRAINING_SIM. Matched nominal and saved-domain randomized native pose evaluations."""
import argparse
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import torch
from evaluate_posture_phase1 import B0, DR, case_sets
from evaluate_control_characteristics import ORIGINAL, sha256, output_json

sys.path.insert(0,str(ORIGINAL))
from mj_lab.flash_sac import runtime
from mj_lab.robots.tita.common.robot_cfg import JOINTS

def array(t):
    return t.detach().cpu().numpy().copy()

@torch.inference_mode()
def evaluate(folder, ckpt, suite, initial_root):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.utils.lab_api.math import quat_apply, euler_xyz_from_quat
    runtime.setup_imports(False)
    from export import load_policy
    checkpoint,meta=runtime.read_checkpoint(ckpt,task="flat_roll_pitch_height")
    for path,expected in meta["training_source_sha256"].items():
        assert sha256(ORIGINAL/path)==expected
    model=load_policy(checkpoint,meta).cuda()
    cases,sets=case_sets()
    names=list(DR if suite=="dr" else sets[suite])
    repeats=32 if suite=="dr" else 1
    names=[n for n in names for _ in range(repeats)]
    size=len(names)
    folder.mkdir(parents=True,exist_ok=False)
    with (checkpoint/"env.pkl").open("rb") as f:
        cfg=pickle.load(f)
    cfg.scene.num_envs,cfg.seed,cfg.episode_length_s=size,73011,65.
    if suite=="dr":
        cfg.events.pop("push_robot")
    else:
        friction=cfg.events["physics_material"]
        friction.params["ranges"]=(.8,.8)
        cfg.events={"physics_material":friction}
        for motor in cfg.scene.entities["robot"].articulation.actuators:
            motor.delay_min_lag=motor.delay_max_lag=0
        cfg.observations["policy"].enable_corruption=False
        cfg.commands["base_velocity"].sensor_bias=False
    env=ManagerBasedRlEnv(cfg,device="cuda:0")
    try:
        env.reset()
        robot=env.scene["robot"]
        d=robot.data
        vel=env.command_manager.get_term("base_velocity")
        pose=env.command_manager.get_term("base_pose")
        vel.target[:]=vel.command[:]=0.
        vel.time_left[:]=pose.time_left[:]=1e9
        pose.target[:]=pose.command[:]=pose.command.new_tensor([0,0,.335])
        def tensor(values):
            return torch.as_tensor(np.asarray(values),device=env.device,dtype=torch.float32)
        if suite!="dr":
            z=np.load(initial_root/"stop"/"initial.npz")
            prior=np.load(initial_root/"stop"/"policy.npz")
            q=tensor(np.tile(z["qpos"],(size,1)))
            dq=tensor(np.tile(z["qvel"],(size,1)))
            root=q[:,:7].clone()
            root[:,:3]+=env.scene.env_origins
            robot.write_root_link_pose_to_sim(root)
            robot.write_root_link_velocity_to_sim(torch.cat((dq[:,:3],quat_apply(root[:,3:],dq[:,3:6])),1))
            order=[JOINTS.index(j) for j in robot.joint_names]
            robot.write_joint_state_to_sim(q[:,7:][:,order],dq[:,6:][:,order])
            env.action_manager.process_action(tensor(np.tile(z["last_action"],(size,1))))
            vel.gyro_bias.zero_()
            vel.radius_scale.fill_(1.)
            vel.wheel_stationary[:]=bool(prior["position_latched"][0])
            vel.wheel_error[:]=float(prior["obs"][0,33]/5)
            vel.heading_integral[:]=float(prior["obs"][0,34]/2)
            vel.initializing[:]=False
        env.sim.forward()
        env.sim.sense()
        obs=env.observation_manager.compute_group("policy",update_history=False)
        mj=env.sim.mj_model
        body_ids=robot.indexing.body_ids
        physical=dict(initial_root=array(d.root_link_pos_w-env.scene.env_origins),initial_quat=array(d.root_link_quat_w),
                 initial_lin_b=array(d.root_link_lin_vel_b),initial_ang_b=array(d.root_link_ang_vel_b),
                 joint_names=robot.joint_names,initial_q=array(d.joint_pos),initial_dq=array(d.joint_vel),
                 gyro_bias=array(vel.gyro_bias),gravity_bias=array(vel.gravity_bias),angular_bias=array(vel.angular_bias),
                 joint_bias=array(vel.joint_bias),radius_scale=array(vel.radius_scale),first_obs=array(obs))
        for field in ("body_mass","body_ipos","body_inertia","geom_friction"):
            physical[field]=array(getattr(env.sim.model,field))
        physical["bodies"]=[mj.body(i).name for i in range(mj.nbody)]
        physical["geoms"]=[mj.geom(i).name for i in range(mj.ngeom)]
        for i,a in enumerate(robot.actuators):
            physical[f"motor{i}_names"]=a.target_names
            physical[f"motor{i}_kp"]=array(a.stiffness)
            physical[f"motor{i}_kd"]=array(a.damping)
            if a._delay_buffer is not None:
                physical[f"motor{i}_lag"]=array(a._delay_buffer.current_lags)
        np.savez_compressed(folder/"draws.npz",**physical)
        schedules=[]
        for name in names:
            sched=[]
            for seconds,(x,w),rph,_ in cases[name]:
                sched+= [(x,0,w,*rph)]*round(seconds/.02)
            schedules.append(sched)
        requested=tensor(np.asarray(schedules).transpose(1,0,2))
        nt=len(requested)
        frames=np.empty((nt,size,15),dtype=np.float32)
        first_failure=np.full(size,-1)
        reason=np.full(size,"",dtype="<U40")
        for tick,req in enumerate(requested):
            vel.command[:]=vel.target[:]=req[:,:3]
            pose.target[:]=req[:,3:]
            obs[:,6:9]=vel.command*obs.new_tensor([2,2,.25])
            current=torch.cat((vel.command,pose.command),1)
            torch.testing.assert_close(obs[:,35:38],pose.command,atol=1e-6,rtol=0.)
            a=model.actor.get_mean_and_std(obs,training=False)[0].tanh()
            applied=a*torch.where(a>=0,model.action_gain_positive,model.action_gain_negative)
            nextobs,_,term,trunc,_=env.step(applied)
            obs=nextobs["policy"].clone()
            r,p,y=euler_xyz_from_quat(d.root_link_quat_w)
            state=torch.stack((d.root_link_lin_vel_b[:,0],d.root_link_lin_vel_b[:,1],d.root_link_ang_vel_b[:,2],
                        torch.atan2(r.sin(),r.cos()),torch.atan2(p.sin(),p.cos()),
                        d.root_link_pos_w[:,2]-env.scene.env_origins[:,2],y,
                        d.root_link_pos_w[:,0]-env.scene.env_origins[:,0],
                        d.root_link_pos_w[:,1]-env.scene.env_origins[:,1]),1)
            frames[tick]=array(torch.cat((current,state),1))
            ids=(term|trunc).nonzero().flatten()
            if len(ids):
                for i in ids.tolist():
                    if first_failure[i]<0:
                        first_failure[i]=tick
                        reason[i]="+".join(k for k in env.termination_manager.active_terms if env.termination_manager.get_term(k)[i])
                # Preserve surviving worlds' sensor RNG sequence and returned observations.
                with torch.random.fork_rng(devices=[0]):
                    resetobs,_=env.reset(env_ids=ids)
                obs[ids]=resetobs["policy"][ids]
                vel.time_left[ids]=pose.time_left[ids]=1e9
        assert np.isfinite(frames).all()
        np.savez_compressed(folder/"rollout.npz",frames=frames,names=names,first_failure=first_failure,
                reason=reason,requested=array(requested),fields=["cmd_vx","cmd_vy","cmd_wz","cmd_roll","cmd_pitch","cmd_h",
                "vx","vy","wz","roll","pitch","height","yaw","world_x","world_y"])
        output_json(folder/"manifest.json",dict(execution_domain="TRAINING_SIM",suite=suite,checkpoint_sha256=meta["actor_sha256"],
            seed=cfg.seed,worlds=size,failures=int((first_failure>=0).sum()),ticks=nt,episode_seconds=65,
            draw_file="draws.npz",push=False,source_root=str(ORIGINAL),draws_per_case=repeats))
    finally:
        env.close()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("suite",choices=("screen","full","dr"))
    p.add_argument("initial_root",type=Path)
    a=p.parse_args()
    evaluate(a.folder,a.checkpoint,a.suite,a.initial_root)
