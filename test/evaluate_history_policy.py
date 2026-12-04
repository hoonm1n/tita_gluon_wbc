"""VALIDATION_SIM: common fixed-command runs for baseline and history checkpoints."""

import argparse
import hashlib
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

    output, checkpoint, name, solver, seed, initial, *rates = job
    physics_hz = rates[0] if rates else None
    fixed_path = rates[2] if len(rates) > 2 else None
    fixed_actions = None
    if fixed_path is not None:
        with np.load(fixed_path) as trace:
            fixed_actions = trace["action"]
        ticks = round(sum(segment[0] for segment in cases()[0][name]) / .02)
        if fixed_actions.shape != (ticks, 8) or not np.isfinite(fixed_actions).all():
            raise ValueError("Fixed Action diagnostics require a complete finite policy trace")
    definitions, _ = cases()
    os.environ["ROS_DOMAIN_ID"] = str(10 + os.getpid() % 80)
    baseline, _ = control.verify_bundle(control.CKPT)
    baseline_cfg = json.loads(baseline.read_text())
    original_prepare = control.prepare_node
    write_json = control.output_json

    def write_effective(path, value):
        if physics_hz is not None and path == output / "config.json":
            value["control"].update(sim_timestep=1 / physics_hz, decimation=physics_hz // 50,
                                    pd_period_s=.002)
        if fixed_path is not None and path == output / "manifest.json":
            value["fixed_action_sha256"] = control.sha256(fixed_path)
        write_json(path, value)

    def prepare(node):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        boot = ort.InferenceSession(str(baseline.parent / "policy.onnx"), sess_options=options,
                                    providers=["CPUExecutionProvider"])
        with (patch.object(node, "policy", boot),
              patch.object(node, "obs_builder", ObservationBuilder(baseline_cfg))):
            original_prepare(node)
        model, data = node.env.model, node.env.data
        if physics_hz is not None:
            node.env.mujoco.mj_resetData(model, data)
            node.env.noise_time = None
        with np.load(initial) as snapshot:
            data.qpos[:] = snapshot["qpos"]
            data.qvel[:] = snapshot["qvel"]
            if physics_hz is not None and "ctrl" in snapshot:
                data.ctrl[:] = snapshot["ctrl"]
        node.env.mujoco.mj_forward(model, data)
        if physics_hz is not None:
            data.qacc_warmstart.fill(0.)
            node.env._reset_delay()
        node.last_action.fill(0.)
        node.obs_builder.reset()

    with (patch.object(control, "CKPT", checkpoint),
          patch.object(control, "output_json", write_effective),
          patch.object(control, "prepare_node", prepare),
          patch.object(control, "scenarios", return_value=definitions)):
        control.sim_run(output, name, solver, None, seed, False,
                        compact=physics_hz is not None and not (len(rates) > 1 and rates[1]),
                        fixed_actions=fixed_actions)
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


def native(output, checkpoint, names, initial, seed, dr_group=None, repeats=1, physics_hz=None):
    import torch
    from mjlab.utils.lab_api.math import euler_xyz_from_quat, quat_apply

    from mj_lab.flash_sac import TitaFlashSACEnv, make_native_env, runtime
    from mj_lab.robots.tita.common import mdp
    from mj_lab.robots.tita.common.robot_cfg import JOINTS
    runtime.setup_imports(False)
    from export import load_policy

    definitions, _ = cases()
    names = [name for name in names for _ in range(repeats)]
    checkpoint, meta = runtime.read_checkpoint(checkpoint)
    if physics_hz is not None and meta.get("physics_timestep_s", 1 / physics_hz) != 1 / physics_hz:
        raise ValueError("Evaluation physics must match the candidate's validated training timestep")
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

    push_digest = None
    if physics_hz is not None:
        from mjlab.managers import EventTermCfg
        from mj_lab.robots.tita.roll_pitch_height.history_pd500_env import configure_clocks

        push = cfg.events.get("push_robot")
        if push is not None:
            schedule = {}
            for row, name in enumerate(names):
                case_seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
                rng = np.random.default_rng([seed, case_seed, row % repeats])
                tick = 0
                while tick < round(sum(segment[0] for segment in definitions[name]) / .02):
                    tick += int(np.ceil(rng.uniform(*push.interval_range_s) / .02))
                    delta = [rng.uniform(*push.params["velocity_range"].get(axis, (0., 0.)))
                             for axis in ("x", "y", "z", "roll", "pitch", "yaw")]
                    schedule.setdefault(tick, []).append((row, delta))
            push_digest = hashlib.sha256(json.dumps(schedule, sort_keys=True).encode()).hexdigest()
            prepared = {
                tick: (torch.tensor([row for row, _ in draws], device="cuda:0"),
                       torch.tensor([values for _, values in draws], device="cuda:0"))
                for tick, draws in schedule.items()
            }

            def train_style_push(env, _env_ids):
                if env.common_step_counter in prepared:
                    rows, delta = prepared[env.common_step_counter]
                    robot = env.scene["robot"]
                    robot.write_root_link_velocity_to_sim(robot.data.root_link_vel_w[rows] + delta, env_ids=rows)

            cfg.events["push_robot"] = EventTermCfg(func=train_style_push, mode="step")
        configure_clocks(cfg, physics_hz)
    raw = make_native_env(cfg, device="cuda:0")
    try:
        wrapper = TitaFlashSACEnv(raw, **runtime.action_mapping_kwargs(meta))
        wrapper.reset()
        robot = raw.scene["robot"]
        d = robot.data
        if dr_group == "delay":
            for motor in robot.actuators:
                lags = torch.randint(0, 5, (n,), device=raw.device)
                if physics_hz is not None:
                    lags = (5 * lags + 1) // 2
                motor.set_lags(lags)
        velocity, pose = (raw.command_manager.get_term(key) for key in ("base_velocity", "base_pose"))
        root = qpos[:, :7].clone()
        root[:, :3] += raw.scene.env_origins
        robot.write_root_link_pose_to_sim(root)
        robot.write_root_link_velocity_to_sim(torch.cat((qvel[:, :3], quat_apply(root[:, 3:], qvel[:, 3:6])), -1))
        order = [JOINTS.index(name) for name in robot.joint_names]
        robot.write_joint_state_to_sim(qpos[:, 7:][:, order], qvel[:, 6:][:, order])
        if not noisy and hasattr(velocity, "gyro_bias"):
            velocity.gyro_bias.zero_()
            velocity.radius_scale.fill_(1.)
        pose.command[:] = pose.command.new_tensor([0., 0., .335])
        raw.sim.forward()
        if physics_hz is not None:
            raw.sim.data.qacc_warmstart.zero_()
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
        if physics_hz is not None:
            control_indices = [int(motor.ctrl_ids[index]) for name in JOINTS
                               for motor in robot.actuators
                               for index, joint in enumerate(motor.target_names) if joint == name]
            pd_tick_count = 0
            actual_ctrl = []
            write_actuators = raw._write_actuators
            per_policy_pd = torch.empty((10, n, len(JOINTS)), device=raw.device)

            def record_pd():
                nonlocal pd_tick_count
                write_actuators()
                per_policy_pd[pd_tick_count % 10] = raw.sim.data.ctrl[:, control_indices]
                pd_tick_count += 1

            raw._write_actuators = record_pd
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
        action_log = []
        steps = max(lengths)
        for k in range(steps):
            if physics_hz is not None and k % 5000 == 0:
                print(f"[VALIDATION_SIM] Native {output.name}: {k}/{steps} policy steps, physics {physics_hz} Hz",
                      flush=True)
            apply(rows)
            if wrapper.history is None:
                obs["policy"][:, 6:9] = velocity.command * goal.new_tensor([2., 2., .25])
            action = policy(obs["policy"])
            if physics_hz is not None:
                action_log.append((action / torch.where(action >= 0, policy.action_gain_positive,
                                                         policy.action_gain_negative)).cpu().numpy())
            applied_log.append(torch.cat((velocity.command, pose.command), -1).cpu().numpy())
            substep_violation.zero_()
            if physics_hz is not None:
                torch.cuda.manual_seed(seed + k + 1)
            raw_obs, _, term, trunc, _ = raw.step(action)
            if physics_hz is not None:
                if pd_tick_count != (k + 1) * 10:
                    raise RuntimeError("Native PD clock drift")
                actual_ctrl.append(per_policy_pd.permute(1, 0, 2).cpu().numpy())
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
        timings = {}
        if physics_hz is not None:
            limits = max_torque.new_tensor([12. if name.endswith("_leg_4") else 60. for name in JOINTS])
            torques = np.stack(actual_ctrl)
            actions = np.stack(action_log)
            np.savez_compressed(output / "control.npz", torque=torques, action=actions,
                                limits=limits.cpu().numpy(), joints=JOINTS)
            timings = dict(dt_physics=1/physics_hz, dt_pd=.002, pd_ticks=pd_tick_count,
                           physics_ticks=raw._sim_step_counter, residual=None,
                           initial_sha256=control.sha256(initial), push_sha256=push_digest)
        np.savez_compressed(output / "rollout.npz", names=names, actual=actual, applied=applied,
                            requested=requested, first_failure=failed)
        control.output_json(output / "absolute_scores.json", results)
        control.output_json(output / "manifest.json", dict(execution_domain="VALIDATION_SIM",
                            checkpoint_sha256=meta["actor_sha256"], dt=dt, seed=seed,
                            cases=names, dr_group=dr_group, repeats=repeats, **timings))
        if physics_hz is not None:
            safe = sum(row["safety"] for row in results)
            print(f"[VALIDATION_SIM] Native {output.name}: {safe}/{len(results)} safe", flush=True)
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
    parser.add_argument("--physics-hz", type=int, choices=(1000, 2000, 4000))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fixed-actions", type=Path, help="Sim2Sim diagnostic Action trace directory")
    parser.add_argument("--full-trace", action="store_true",
                        help="Keep detailed physics traces for a short Sim2Sim diagnosis")
    parser.add_argument("--dr-group", choices=DR_GROUPS)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    definitions, suites = cases()
    names = args.case or suites[args.suite]
    if not set(names) <= definitions.keys():
        parser.error("Unknown case")
    if args.fixed_actions and (args.backend != "sim2sim" or args.physics_hz is None):
        parser.error("Fixed Action diagnostics require Sim2Sim and explicit physics")
    if args.repeats < 1 or args.backend != "native" and (args.dr_group or args.repeats != 1):
        parser.error("Positive repetition counts and DR are supported by Native")
    if args.backend == "native":
        import torch
        with torch.inference_mode():
            native(args.output, args.checkpoint.resolve(), names, args.initial, args.seed,
                   args.dr_group, args.repeats, args.physics_hz)
    else:
        jobs = [(args.output / domain / name, args.checkpoint.resolve(), name, solver, args.seed, args.initial, args.physics_hz, args.full_trace,
                 args.fixed_actions / domain / name / "policy.npz" if args.fixed_actions else None)
                for domain, solver in (("sim100", "baseline"), ("sim1", "impratio=1")) for name in names]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(sim2sim, jobs))
