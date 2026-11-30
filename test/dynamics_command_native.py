"""VALIDATION_SIM: replay the physics pilot in the native mjlab Warp environment."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dynamics_command_physics import ACTOR_SHA, JOINTS, LEGS, NEUTRAL, SPEED, TARGET_MAX, TARGET_MIN, WHEEL_JOINTS
from dynamics_command_physics import DoubleSupportModel, digest
from dynamics_command_rollout import EDGES, TOLERANCE, feedforward_brake, reference
from mj_lab.robots.tita.roll_pitch_height.flat_env_roll_pitch_height_cfg import TitaFlatRollPitchHeightEnvCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import euler_xyz_from_quat, quat_apply


def prepare(edge, trims):
    label, start_name, end_name, duration = edge
    first, last = trims[start_name], trims[end_name]
    model = DoubleSupportModel(first["mu"])
    start, finish = [reference(model, r["state"]) for r in (first, last)]
    first_cmd, last_cmd = np.asarray(first["command"]), np.asarray(last["command"])
    if first_cmd[0] != 0. and last_cmd[0] == 0.:
        duration, schedule, _ = feedforward_brake(model, start, first_cmd, last_cmd)
    else:
        schedule = None
    ticks = np.arange(round((duration+10.)/.02))
    s = np.minimum(ticks*.02/duration, 1.)
    t = s**3 * (10. - 15.*s + 6.*s**2)
    trajectories = [a + t[:, None]*(b-a) for a, b in zip(
        (*start[:2], first_cmd), (*finish[:2], last_cmd))]
    if schedule is not None:
        for column, values in zip(trajectories, zip(*schedule)):
            column[:len(values)] = values
    ref, target, applied = trajectories
    gain = start[2] + t[:, None, None]*(finish[2]-start[2])
    qpos = np.asarray(first["state"]["qpos"]).copy()
    qpos[2] = start[0][0]
    return label, duration, qpos, np.asarray(first["state"]["qvel"]), ref, target, gain, applied


def native(edge, trims, worlds, seed, device, randomize=False):
    label, duration, qpos, qvel, ref, target, gain, applied = prepare(edge, trims)
    cfg = TitaFlatRollPitchHeightEnvCfg(worlds, play=not randomize)
    cfg.seed = seed
    cfg.episode_length_s = 20.
    mu = trims[edge[1]]["mu"]
    friction = cfg.events["physics_material"]
    if randomize:
        friction.params["ranges"] = (max(.2, .75*mu), 1.25*mu)
        selected = ("physics_material", "add_base_mass", "add_base_inertia", "add_base_com", "randomize_motors")
        cfg.events = {name: cfg.events[name] for name in selected}
    else:
        friction.params["ranges"] = (mu, mu)
        cfg.events = {"physics_material": friction}
        for motor in cfg.scene.entities["robot"].articulation.actuators:
            motor.delay_min_lag = motor.delay_max_lag = 0
    env = ManagerBasedRlEnv(cfg, device=device)
    try:
        obs, _ = env.reset()
        robot = env.scene["robot"]
        d = robot.data
        sensor = env.sim.mj_model.sensor("robot/trunk_accel")
        accel_columns = slice(int(sensor.adr[0]), int(sensor.adr[0] + sensor.dim[0]))

        def tensor(x):
            return torch.as_tensor(x, dtype=torch.float32, device=env.device)

        pos = tensor(qpos).repeat(worlds, 1)
        vel = tensor(qvel).repeat(worlds, 1)
        root = pos[:, :7].clone()
        root[:, :3] += env.scene.env_origins
        robot.write_root_link_pose_to_sim(root)
        robot.write_root_link_velocity_to_sim(torch.cat((vel[:, :3], quat_apply(root[:, 3:], vel[:, 3:6])), 1))
        native_order = [JOINTS.index(name) for name in robot.joint_names]
        estimate_order = [robot.joint_names.index(name) for name in JOINTS]
        robot.write_joint_state_to_sim(pos[:, 7:][:, native_order], vel[:, 6:][:, native_order])
        env.sim.forward()
        env.sim.sense()
        obs = env.get_observations()
        reference_state, target_tensor, gains = tensor(ref), tensor(target), tensor(gain)
        lower, upper, neutral = tensor(TARGET_MIN), tensor(TARGET_MAX), tensor(NEUTRAL)
        speed_limit = tensor(SPEED)
        initial_xy = d.root_link_pos_w[:, :2].clone()
        failed = torch.full((worlds,), -1, dtype=torch.long, device=env.device)
        loss_ticks = torch.zeros_like(failed)
        max_loss = torch.zeros_like(failed)
        frames = []
        sensor_frames = []
        imu_frames = []
        truth_frames = []
        for tick in range(len(ref)):
            r, p, y = euler_xyz_from_quat(d.root_link_quat_w)
            angles = [torch.atan2(angle.sin(), angle.cos()) for angle in (r, p)]
            world_linear = d.root_link_lin_vel_w
            c, s = y.cos(), y.sin()
            heading_linear = torch.stack((c*world_linear[:, 0] + s*world_linear[:, 1],
                                          -s*world_linear[:, 0] + c*world_linear[:, 1],
                                          world_linear[:, 2]), 1)
            height = d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
            q, dq = d.joint_pos[:, estimate_order], d.joint_vel[:, estimate_order]
            state = torch.cat((height[:, None], torch.stack(angles, 1), q[:, LEGS],
                               heading_linear, d.root_link_ang_vel_b, dq), 1)
            goals = (target_tensor[tick] - (state-reference_state[tick]) @ gains[tick].T).clamp(lower, upper)
            actions = (goals-neutral) / .25
            actions[:, WHEEL_JOINTS] = goals[:, WHEEL_JOINTS] / 20.
            sensor_frames.append(obs["policy"].clone())
            imu_frames.append(env.sim.data.sensordata[:, accel_columns].clone())
            truth_frames.append(torch.cat((d.root_link_lin_vel_b, height[:, None]), 1))
            obs, _, term, trunc, _ = env.step(actions)
            feet = env.scene["feet"].data.force.norm(dim=-1)
            loss_ticks = torch.where((feet < 1.).any(1), loss_ticks + 1, 0)
            max_loss = torch.maximum(loss_ticks, max_loss)
            knee = env.scene["knees"].data.force.norm(dim=-1)
            unphysical = ((d.joint_vel[:, estimate_order].abs() > speed_limit).any(1) |
                          (knee > 1.).any(1) | (loss_ticks > 5))
            failed = torch.where((failed < 0) & (term | trunc | unphysical), tick, failed)
            roll, pitch, _ = euler_xyz_from_quat(d.root_link_quat_w)
            height = d.root_link_pos_w[:, 2]-env.scene.env_origins[:, 2]
            frames.append(torch.stack((d.root_link_lin_vel_b[:, 0], d.root_link_ang_vel_b[:, 2],
                                       torch.atan2(roll.sin(), roll.cos()), torch.atan2(pitch.sin(), pitch.cos()),
                                       height, d.root_link_lin_vel_w[:, :2].norm(dim=1),
                                       *(d.root_link_pos_w[:, :2] - initial_xy).unbind(1)), 1))
            ids = (term | trunc).nonzero().flatten()
            if len(ids):
                obs, _ = env.reset(env_ids=ids)
        samples = torch.stack(frames).cpu().numpy()
        failed = failed.cpu().numpy()
        max_loss = max_loss.cpu().numpy()
        sensor_data = torch.stack(sensor_frames).cpu().numpy()
        imu_data = torch.stack(imu_frames).cpu().numpy()
        truth = torch.stack(truth_frames).cpu().numpy()
    finally:
        env.close()

    errors = np.abs(samples[:, :, :5] - applied[:, None, :])
    rows = []
    for i in range(worlds):
        valid_ticks = len(ref) if failed[i] < 0 else failed[i] + 1
        samples[valid_ticks:, i] = np.nan
        truth[valid_ticks:, i] = np.nan
        stopped = (samples[:valid_ticks, i, 5] < .10) & (np.abs(samples[:valid_ticks, i, 1]) < .15)
        brake = None
        if edge[1] in ("high_reverse", "low_friction_forward"):
            confirm = np.flatnonzero(np.convolve(stopped, np.ones(10), mode="valid") == 10) if len(stopped) >= 10 else []
            if len(confirm):
                tick = confirm[0]+9
                xy = np.vstack(([0., 0.], samples[:tick+1, i, 6:]))
                brake = dict(confirmed_s=float((tick+1)*.02),
                             distance_m=float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()))
        final = errors[-150:, i].mean(0) if failed[i] < 0 else None
        rows.append(dict(first_failure_tick=int(failed[i]), final_mae=final.tolist() if final is not None else None,
                         all_mae=errors[:valid_ticks, i].mean(0).tolist(), observed_within_tolerance=bool(
                             final is not None and np.all(final <= TOLERANCE)),
                         longest_bilateral_support_loss_s=float(max_loss[i]*.02), brake=brake))
    return label, rows, samples, applied, sensor_data, imu_data, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trim", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dr-draws", type=int, default=0)
    args = parser.parse_args()
    cases = json.loads(args.trim.read_text())["cases"]
    result, series = {}, {}
    for edge in EDGES:
        label, rows, samples, applied, sensor_data, imu_data, truth = native(
            edge, cases, args.dr_draws or 1, 42, args.device, bool(args.dr_draws))
        result[label] = rows
        series[label] = samples
        series[label + "_applied"] = applied
        series[label + "_policy_input"] = sensor_data
        series[label + "_trunk_specific_force"] = imu_data
        series[label + "_prestep_truth"] = truth
        passed = sum(row["observed_within_tolerance"] for row in rows)
        print(f"[VALIDATION_SIM] native {label}: {passed}/{len(rows)} with completed hold in tolerance",
              flush=True)
    info = dict(execution_domain="VALIDATION_SIM", evidence_status="SUSPICIOUS", actor_sha256=ACTOR_SHA,
                trim_sha256=digest(args.trim), nominal_physics=not args.dr_draws, seed=42, cases=result)
    with args.output.open("x") as stream:
        stream.write(json.dumps(info, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), **series)


if __name__ == "__main__":
    main()
