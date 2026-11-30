"""VALIDATION_SIM: common fixed-command runs for baseline and history checkpoints."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import pickle
from unittest.mock import patch

import numpy as np

import evaluate_control_characteristics as control
from evaluate_velocity_prioritized_stop import cases as previous_cases
from score_history_policy import joint_limits, score, score_sim2sim

DR_GROUPS = {
    "friction": ("physics_material",),
    "mass_com": ("add_base_mass", "add_base_com"),
    "inertia": ("add_base_inertia",),
    "motor": ("randomize_motors",),
    "sensor": (),
    "delay": (),
    "push": ("push_robot",),
    "combined": ("physics_material", "add_base_mass", "add_base_com",
                 "add_base_inertia", "randomize_motors", "push_robot"),
}


def cases():
    definitions, suites = previous_cases()
    segment = control.segment
    definitions.update(
        reverse_left=[segment(60, (-.8, .8))],
        reverse_right=[segment(60, (-.8, -.8))],
        left_turn_stop=[segment(10, (0, 1.)), segment(50)],
        right_turn_stop=[segment(10, (0, -1.)), segment(50)],
        stop_long_300=[segment(300)],
        rc_long_600=definitions["sequence"] * 10,
        pose_step_stop=[segment(10), segment(50, pose=(.174533, .087266, .370))],
        pose_step_drive=[segment(10, (.8, .8)), segment(50, (.8, .8), (.174533, .087266, .370))],
    )
    added = ("reverse_left", "reverse_right", "left_turn_stop", "right_turn_stop",
             "stop_long_300", "rc_long_600", "pose_step_stop", "pose_step_drive")
    return definitions, {"representative": [*suites["screen"], *added],
                         "edge": sorted(suites["edge"]),
                         "development": ["stop", "forward_nominal", "reverse_high", "turn_left",
                                         "combined", "sequence", "forward_stop", "left_turn_stop"]}


def sim2sim(job):
    from sim2sim_ros2_jazzy.adapter import ObservationBuilder
    import onnxruntime as ort

    output, checkpoint, name, solver, seed, initial = job
    definitions, _ = cases()
    os.environ["ROS_DOMAIN_ID"] = str(10 + os.getpid() % 80)
    baseline, _ = control.verify_bundle(control.CKPT)
    baseline_cfg = json.loads(baseline.read_text())
    original_prepare = control.prepare_node

    def prepare(node):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        boot = ort.InferenceSession(str(baseline.parent / "policy.onnx"), sess_options=options,
                                    providers=["CPUExecutionProvider"])
        with (patch.object(node, "policy", boot),
              patch.object(node, "obs_builder", ObservationBuilder(baseline_cfg))):
            original_prepare(node)
        model, data = node.env.model, node.env.data
        with np.load(initial) as snapshot:
            data.qpos[:] = snapshot["qpos"]
            data.qvel[:] = snapshot["qvel"]
        node.env.mujoco.mj_forward(model, data)
        node.last_action.fill(0.)
        node.obs_builder.reset()

    with (patch.object(control, "CKPT", checkpoint),
          patch.object(control, "prepare_node", prepare),
          patch.object(control, "scenarios", return_value=definitions)):
        control.sim_run(output, name, solver, None, seed, False)
    result = score_sim2sim(output)
    control.output_json(output / "absolute_scores.json", result)
    return result


def requested_array(segments, dt):
    values = []
    previous = np.zeros(2)
    for seconds, motion, pose, ramp in segments:
        t = np.arange(round(seconds / dt)) * dt
        if ramp:
            motion_values = previous + (np.asarray(motion) - previous) * np.minimum(1., t[:, None] / ramp)
        else:
            motion_values = np.broadcast_to(motion, (len(t), 2))
        values.append(np.column_stack((motion_values[:, 0], np.zeros(len(t)), motion_values[:, 1],
                                      np.broadcast_to(pose, (len(t), 3)))))
        previous = np.asarray(motion)
    return np.concatenate(values).astype(np.float32)


def native(output, checkpoint, names, initial, seed, dr_group=None, repeats=1):
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.utils.lab_api.math import euler_xyz_from_quat, quat_apply

    from mj_lab.flash_sac import TitaFlashSACEnv, runtime
    from mj_lab.robots.tita.common import mdp
    from mj_lab.robots.tita.common.robot_cfg import JOINTS
    runtime.setup_imports(False)
    from export import load_policy

    definitions, _ = cases()
    names = [name for name in names for _ in range(repeats)]
    checkpoint, meta = runtime.read_checkpoint(checkpoint)
    policy = load_policy(checkpoint, meta).cuda()
    n = len(names)
    with (checkpoint / "env.pkl").open("rb") as source:
        cfg = pickle.load(source)
    with np.load(initial) as snapshot:
        qpos, qvel = (torch.as_tensor(np.tile(snapshot[key], (n, 1)), dtype=torch.float32, device="cuda:0")
                      for key in ("qpos", "qvel"))
    cfg.scene.num_envs, cfg.seed = n, seed
    cfg.episode_length_s = 610.
    cfg.scripted_fraction = 0.
    enabled = set(DR_GROUPS.get(dr_group, ()))
    if "physics_material" not in enabled:
        cfg.events["physics_material"].params["ranges"] = (.8, .8)
    cfg.events = {name: event for name, event in cfg.events.items()
                  if name == "physics_material" or name in enabled}
    noisy = dr_group in ("sensor", "combined")
    cfg.observations["policy"].enable_corruption = noisy
    cfg.commands["base_velocity"].sensor_bias = noisy
    for motor in cfg.scene.entities["robot"].articulation.actuators:
        motor.delay_min_lag = 0
        motor.delay_max_lag = 4 if dr_group in ("delay", "combined") else 0

    raw = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        wrapper = TitaFlashSACEnv(raw, **runtime.action_mapping_kwargs(meta))
        wrapper.reset()
        robot = raw.scene["robot"]
        d = robot.data
        if dr_group == "delay":
            for motor in robot.actuators:
                motor.set_lags(torch.randint(0, 5, (n,), device=raw.device))
        velocity, pose = (raw.command_manager.get_term(key) for key in ("base_velocity", "base_pose"))
        root = qpos[:, :7].clone()
        root[:, :3] += raw.scene.env_origins
        robot.write_root_link_pose_to_sim(root)
        robot.write_root_link_velocity_to_sim(torch.cat((qvel[:, :3], quat_apply(root[:, 3:], qvel[:, 3:6])), -1))
        order = [JOINTS.index(name) for name in robot.joint_names]
        robot.write_joint_state_to_sim(qpos[:, 7:][:, order], qvel[:, 6:][:, order])
        if not noisy:
            velocity.gyro_bias.zero_()
            velocity.radius_scale.fill_(1.)
        pose.command[:] = pose.command.new_tensor([0., 0., .335])
        raw.sim.forward()
        raw.sim.sense()
        dt = raw.step_dt
        traces = [requested_array(definitions[name], dt) for name in names]
        lengths = [len(trace) for trace in traces]
        goal = torch.tensor(np.stack([np.pad(trace, ((0, max(lengths)-len(trace)), (0, 0)), mode="edge")
                                      for trace in traces], 1), device=raw.device)
        rows = torch.arange(n, device=raw.device)
        bounds = torch.tensor(joint_limits(robot.joint_names), device=raw.device, dtype=torch.float32)
        max_torque = torch.tensor([12. if name.endswith("_leg_4") else 60. for name in robot.joint_names],
                                  device=raw.device)
        substep_violation = torch.zeros(n, dtype=torch.bool, device=raw.device)
        compute_substep = raw.metrics_manager.compute_substep

        def check_substep():
            compute_substep()
            substep_violation.logical_or_(
                (mdp.contacts(raw, "knees", history=False).amax(-1) > 1.)
                | (mdp.contacts(raw, "base", history=False).amax(-1) > 1.)
                | ((d.joint_pos < bounds[:, 0] - 1e-4) | (d.joint_pos > bounds[:, 1] + 1e-4)).any(-1)
                | (d.qfrc_actuator.abs() > max_torque + 1e-4).any(-1))

        raw.metrics_manager.compute_substep = check_substep
        tick = 0
        velocity.time_left.fill_(1e9)
        pose.time_left.fill_(1e9)
        def apply(rows, _reset=False):
            ref = goal[tick, rows]
            velocity.command[rows] = velocity.target[rows] = ref[:, :3]
            pose.target[rows] = ref[:, 3:]
            return torch.cat((ref[:, (0, 2)], pose.command[rows]), -1)

        if wrapper.history is not None:
            wrapper.history.commands = apply
        apply(rows)
        raw_obs = raw.observation_manager.compute(update_history=False)
        obs = wrapper.history.observe(raw_obs, rows, wrapper.previous, reset=True) if wrapper.history else raw_obs
        applied_log, states, failed = [], [], np.full(n, -1)
        for k in range(max(lengths)):
            apply(rows)
            if wrapper.history is None:
                obs["policy"][:, 6:9] = velocity.command * goal.new_tensor([2., 2., .25])
            action = policy(obs["policy"])
            applied_log.append(torch.cat((velocity.command, pose.command), -1).cpu().numpy())
            substep_violation.zero_()
            raw_obs, _, term, trunc, _ = raw.step(action)
            angles = torch.stack(euler_xyz_from_quat(d.root_link_quat_w), -1)
            xyz = d.root_link_pos_w - raw.scene.env_origins
            states.append(torch.cat((d.root_link_lin_vel_b[:, :2], d.root_link_ang_vel_b[:, 2:3],
                                     angles[:, :2], xyz[:, 2:3], xyz[:, :2], angles[:, 2:3]), -1).cpu().numpy())
            unsafe = term | trunc | substep_violation
            fail = unsafe.cpu().numpy()
            failed[(failed < 0) & fail] = k
            ids = (term | trunc).nonzero().flatten()
            tick = min(k + 1, len(goal) - 1)
            if wrapper.history is not None:
                wrapper.previous.copy_(action / torch.where(action >= 0, policy.action_gain_positive,
                                                            policy.action_gain_negative))
                obs = wrapper.history.observe(raw_obs, rows, wrapper.previous)
                if len(ids):
                    reset_obs, _ = wrapper._reset_observations(env_ids=ids)
                    obs["policy"][ids] = reset_obs["policy"][ids]
            else:
                obs = raw_obs
                if len(ids):
                    reset_obs, _ = raw.reset(env_ids=ids)
                    obs["policy"][ids] = reset_obs["policy"][ids]
            velocity.time_left[ids] = pose.time_left[ids] = 1e9

        output.mkdir(parents=True, exist_ok=False)
        actual, applied, requested = np.stack(states), np.stack(applied_log), goal.cpu().numpy()
        results = []
        for i, name in enumerate(names):
            completed = failed[i] < 0 or failed[i] >= lengths[i]
            end = lengths[i] if completed else failed[i] + 1
            s = actual[:end, i]
            scored = score(applied[:end, i], requested[:end, i], s[:, :6], s[:, 6:8], s[:, 8],
                           definitions[name], dt, completed, qpos[i, :2].cpu().numpy())
            results.append(dict(case=name, draw=i % repeats, **scored))
        np.savez_compressed(output / "rollout.npz", names=names, actual=actual, applied=applied,
                            requested=requested, first_failure=failed)
        control.output_json(output / "absolute_scores.json", results)
        control.output_json(output / "manifest.json", dict(execution_domain="VALIDATION_SIM",
                            checkpoint_sha256=meta["actor_sha256"], dt=dt, seed=seed,
                            cases=names, dr_group=dr_group, repeats=repeats))
    finally:
        raw.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("native", "sim2sim"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("initial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--suite", choices=("development", "representative", "edge"), default="development")
    parser.add_argument("--case", action="append")
    parser.add_argument("--seed", type=int, default=73011)
    parser.add_argument("--dr-group", choices=DR_GROUPS)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    definitions, suites = cases()
    names = args.case or suites[args.suite]
    if not set(names) <= definitions.keys():
        parser.error("Unknown case")
    if args.repeats < 1 or args.backend != "native" and (args.dr_group or args.repeats != 1):
        parser.error("Positive repetition counts and DR are supported by Native")
    if args.backend == "native":
        import torch
        with torch.inference_mode():
            native(args.output, args.checkpoint.resolve(), names, args.initial, args.seed,
                   args.dr_group, args.repeats)
    else:
        jobs = [(args.output / domain / name, args.checkpoint.resolve(), name, solver, args.seed, args.initial)
                for domain, solver in (("sim100", "baseline"), ("sim1", "impratio=1")) for name in names]
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(sim2sim, jobs))
