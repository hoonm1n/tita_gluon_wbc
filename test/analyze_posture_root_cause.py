"""DESKTOP_DRY_RUN. Analyze the saved Phase 1–3 posture tracking experiments."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_posture_phase1 import B0, case_sets, ctrl
from report_posture_phase1 import CHANNELS, Q_RANGE, SPEED_LIMIT, csv_save, read
from analyze_control_characteristics import wheel_odometry

EXP = ctrl.REPO / "docs/exp"
PHASE1 = EXP / "2026-11-24/posture_height_phase1"
PHASE2 = EXP / "2026-11-24/posture_height_followup"
PHASE3 = EXP / "2026-11-25/posture_height_phase3"
RESULT = EXP / "2026-11-25/posture_tracking_root_cause"
WHEELS = [3, 7]
LEGS = [0, 1, 2, 4, 5, 6]
DOMAINS = ("sim100", "sim1")
CASES, SUITES = case_sets()
PRIMARY = {
    "H3": ["forward_12", "forward_high", "combined"],
    "H1": ["reverse_nominal", "reverse_high", "left_high", "right_high"],
    "W1": ["reverse_nominal", "reverse_high", "forward_high", "sequence_mirror"],
    "H2": ["curve", "curve_right_nominal", "curve_height", "curve_right_high"],
    "V25": ["stop", "sequence_mirror", "reverse_high", "combined"],
}
PAIRS = {
    "B1": "B0", "C1": "B0", "C2": "C1", "H1": "B1", "H2": "B1", "H3": "B1",
    "W1": "B1", "W2": "B1", "P2H": "W1", "Z25": "W1", "V25": "Z25",
}
BATCH_CASES = sorted(set(sum(PRIMARY.values(), [])) | {"turn_left", "right_nominal", "forward_nominal",
                                                      "sequence", "stop", "height_up"})


def load(path):
    return json.loads(path.read_text())


def checkpoint_paths():
    paths = {"B0": B0}
    for path in sorted((PHASE1 / "train").glob("*/model_*")):
        if (path / "actor.pt").exists():
            paths[path.parent.name + "_" + path.name.split("_")[-1]] = path.resolve()
    for name, run in load(PHASE2 / "analysis/audit.json")["training"].items():
        for step, rec in run["snapshots"].items():
            path = Path(rec["checkpoint"])
            assert ctrl.sha256(path / "actor.pt") == rec["actor_sha256"]
            paths[name + "_" + step] = path
    for rec in load(PHASE3 / "analysis/audit.json")["checkpoints"]:
        path = Path(rec["path"])
        assert ctrl.sha256(path / "actor.pt") == rec["actor_sha256"]
        paths[f"{rec['arm']}_{rec['step']}"] = path
    return paths


def identifier(arm, step=10000):
    seed = 43 if arm in ("C1", "C2") else 42
    return "B0" if arm == "B0" else f"{arm}_s{seed}_{step}"


def trace_path(policy, domain, case):
    for phase in (PHASE3, PHASE2, PHASE1):
        for section in ("eval", "early_eval"):
            path = phase / section / policy / domain / case
            if (path / "manifest.json").is_file():
                return path
    return None


def arrays(path):
    with np.load(path) as data:
        return dict(data)


def control_metrics(root, checkpoints):
    matrices = {}
    trans, gates, snapshots = {}, {}, {}
    inputs = []
    for phase, section in ((PHASE1, "final_analysis"), (PHASE2, "analysis"), (PHASE3, "analysis")):
        for filename in ("tracking", "early_tracking", "transitions", "gate_failures"):
            path = phase / section / (filename + ".csv")
            if not path.is_file():
                continue
            inputs.append(dict(path=str(path), sha256=ctrl.sha256(path)))
            for row in read(path):
                if row["case"] not in SUITES["screen"] and filename != "gate_failures":
                    continue
                key = tuple(row[k] for k in ("policy", "domain", "case"))
                if filename.endswith("tracking"):
                    matrices[key + tuple(row[k] for k in ("phase", "ref", "window"))] = dict(
                        row, source=str(path))
                elif filename == "transitions":
                    trans[key + (row["phase"], row["axis"])] = dict(row, source=str(path))
                else:
                    gates[key + (row["gate"], row["axis"])] = dict(row, source=str(path))
    for key, row in matrices.items():
        baseline = matrices.get(("B0", *key[1:]))
        if baseline:
            for axis in CHANNELS:
                row[axis + "_delta_mae"] = float(row[axis + "_mae"]) - float(baseline[axis + "_mae"])
    for policy, path in checkpoints.items():
        meta = load(path / "ddt.json")
        sha = ctrl.sha256(path / "actor.pt")
        assert sha == meta["actor_sha256"]
        assert ctrl.sha256(path / "env.pkl") == meta["env_config_sha256"]
        snapshots[policy] = dict(path=str(path), actor_sha256=sha,
            critic_sha256=ctrl.sha256(path/"critic.pt"), target_critic_sha256=ctrl.sha256(path/"target_critic.pt"),
            seed=meta["agent"]["seed"], actor_dim=meta["actor_obs_dim"], critic_dim=meta["critic_obs_dim"],
            replay_saved=(path/"replay_buffer.pt").is_file(), lr_decay=meta["agent"]["learning_rate_decay_step"])
    csv_save(root/"failure_matrix.csv", list(matrices.values()))
    csv_save(root/"transitions.csv", list(trans.values()))
    csv_save(root/"gate_failures.csv", list(gates.values()))
    ctrl.output_json(root/"manifest.json", dict(execution_domain="DESKTOP_DRY_RUN", evidence_status="PASS",
        baseline=snapshots["B0"]["actor_sha256"], provenance=ctrl.git_provenance(ctrl.REPO),
        checkpoints=snapshots, inputs=inputs, matrix_rows=len(matrices), screen_cases=list(SUITES["screen"])))


def actor_tools(checkpoints):
    import torch
    from evaluate_posture_phase3 import torch_policy
    torch.set_num_threads(1)
    models = {}

    def predict(policy, obs, vx):
        if policy not in models:
            model = torch_policy(checkpoints[policy])
            models[policy] = model
        model = models[policy]
        x = obs[:, :38]
        if model.actor.embedder.w.w.weight.shape[-1] == 39:
            x = np.column_stack((x, vx if policy.startswith("V25") else np.zeros_like(vx)))
        with torch.inference_mode():
            return model(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))).numpy()
    return predict


def windows(data, substep=None):
    rel_t = data["phase_time"] + .02
    for phase in np.unique(data["phase"]):
        same = data["phase"] == phase
        reached = same & np.isclose(data["command_applied"], data["requested"], atol=5e-7, rtol=0).all(1)
        horizon = rel_t[reached][0] if reached.any() else np.inf
        end = rel_t[same][-1]
        for key, keep in (
            ("first_100ms", rel_t <= .100001),
            ("ramp", rel_t < horizon),
            ("post_ramp2", (rel_t >= horizon) & (rel_t < horizon+2)),
            ("late", rel_t > 50),
            ("tail2", rel_t > end-2+1e-8),
        ):
            mask = same & keep
            if substep is not None:
                mask = mask[substep]
            if mask.any():
                yield int(phase), key, mask


def quaternion_x(q):
    w, x, y, z = q.T
    return np.column_stack((1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)))


def components(data):
    wheels = data[:, WHEELS]
    return np.column_stack((wheels.mean(1), np.diff(wheels, axis=1)[:, 0]/2))


def cross_observation(root, checkpoints):
    predict = actor_tools(checkpoints)
    rows, sensitivity = [], []
    for policy in checkpoints:
        if policy == "B0":
            continue
        arm, _, step = policy.split("_")
        peers = {identifier(PAIRS[arm], int(step)), "B0"}
        for peer in sorted(peers & checkpoints.keys()):
            for domain in DOMAINS:
                for case in BATCH_CASES:
                    sources = [(p, trace_path(p, domain, case)) for p in (policy, peer)]
                    for source, path in sources:
                        if path is None:
                            continue
                        data = arrays(path / "policy.npz")
                        physics = arrays(path / "physics.npz")
                        _, first = np.unique(physics["policy_tick"], return_index=True)
                        first = first[:len(data["obs"])]
                        q, v = physics["qpos_pre"][first], physics["qvel_pre"][first]
                        vx = np.sum(quaternion_x(q[:, 3:7]) * v[:, :3], axis=1)
                        np.testing.assert_allclose(physics["t_pre"][first], data["t_infer_sim"], atol=1e-8, rtol=0)
                        for ph, win, mask in windows(data):
                            indices = np.flatnonzero(mask)[::max(1, mask.sum()//64)]
                            obs, speed = data["obs"][indices], vx[indices]
                            a, b = predict(policy, obs, speed), predict(peer, obs, speed)
                            logged = data["action"][indices]
                            own = a if source == policy else b
                            np.testing.assert_allclose(own, logged, atol=2e-5, rtol=2e-4)
                            target = (components(a)-components(b))*20
                            rows.append(dict(policy=policy, peer=peer, source_state=source, domain=domain, case=case,
                                phase=ph, window=win, samples=len(indices), self_error=float(np.max(np.abs(own-logged))),
                                common_target_delta=float(target[:,0].mean()), differential_target_delta=float(target[:,1].mean()),
                                common_target_rms=float(np.sqrt(np.mean(target[:,0]**2))),
                                differential_target_rms=float(np.sqrt(np.mean(target[:,1]**2))),
                                leg_target_delta_rms=float(np.sqrt(np.mean(((a-b)[:,LEGS]*.25)**2)))))
                            if source != policy or peer != "B0" or int(step) != 10000 or case not in PRIMARY.get(arm, ()):
                                continue
                            # Partition the existing trajectory into observed neighborhoods by replacing
                            # one group with its nearest chronological neighbor within the same window.
                            for name, group in (("command", [6,7,8,35,36,37]), ("gravity", [3,4,5]),
                                                ("joint", list(range(9,25))), ("last_action", list(range(25,33))),
                                                ("stop_state", [33,34]), ("oracle_vx", [])):
                                if len(indices)<2 or (name=="oracle_vx" and not policy.startswith("V25")):
                                    continue
                                alt = obs.copy()
                                alt_speed = speed.copy()
                                neighbor = np.r_[1, np.arange(len(obs)-1)]
                                if group:
                                    alt[:, group] = obs[neighbor][:, group]
                                    input_rms = np.sqrt(np.mean((alt[:,group]-obs[:,group])**2))
                                else:
                                    alt_speed = speed[neighbor]
                                    input_rms = np.sqrt(np.mean((alt_speed-speed)**2))
                                moved = (components(predict(policy, alt, alt_speed))-components(a))*20
                                sensitivity.append(dict(policy=policy,domain=domain,case=case,phase=ph,window=win,
                                    group=name,input_rms=float(input_rms), output_common_rms=float(np.sqrt(np.mean(moved[:,0]**2))),
                                    output_differential_rms=float(np.sqrt(np.mean(moved[:,1]**2)))))
    csv_save(root/"same_observation.csv", rows)
    csv_save(root/"observation_sensitivity.csv", sensitivity)


def physical(root):
    rows=[]
    chosen = {(arm, case) for arm, cases in PRIMARY.items() for case in cases}
    chosen |= {("B0",case) for case in BATCH_CASES}
    chosen |= {(arm, case) for arm in ("B1","C1","C2","W2","P2H","Z25")
               for case in ("stop","sequence_mirror","reverse_high","combined","curve")}
    for arm, case in sorted(chosen):
        policy = identifier(arm)
        for domain in DOMAINS:
            path = trace_path(policy, domain, case)
            if path is None:
                continue
            meta = load(path/"manifest.json")
            p, f = arrays(path/"policy.npz"), arrays(path/"physics.npz")
            n = len(p["obs"])
            tick = f["policy_tick"].astype(int)
            keep = tick<n
            f = {k:v[keep] for k,v in f.items()}
            tick = tick[keep]
            _, first = np.unique(tick, return_index=True)
            np.testing.assert_allclose(p["t_infer_sim"], f["t_pre"][first], atol=1e-8, rtol=0)
            cfg = load(path/"config.json")
            terms = cfg["policy_interface"]["actions"]
            scales = np.asarray([t["scale"] for t in terms])
            offsets = np.asarray([t["offset"] for t in terms])
            clips = np.asarray([t["clip"] for t in terms])
            target = np.clip(f["action_pd"]*scales+offsets, clips[:,0],clips[:,1])
            limit = np.asarray(meta["torque_limit"])
            torque = np.clip(f["preclip"],-limit,limit)
            np.testing.assert_allclose(target,f["target"],atol=5e-6,rtol=1e-6)
            np.testing.assert_allclose(torque,f["postclip"],atol=5e-6,rtol=1e-6)
            np.testing.assert_allclose(f["qfrc_actuator"], f["postclip"], atol=5e-5, rtol=1e-6)
            odom, both = wheel_odometry(f)
            wheel_target = components(f["target"])
            wheel_actual = components(f["sensor_dq"])
            for phase, win, m in windows(p,tick):
                pol = np.unique(tick[m])
                contacts = f["contacts"][m]
                active = contacts[:,:,0]>0
                tor = f["postclip"][m]
                clipped = np.abs(f["preclip"][m]-tor)>1e-6
                q = f["qpos_pre"][m,7:][:,LEGS]
                limits = Q_RANGE[LEGS]
                hard_margin = np.minimum(q-limits[:,0], limits[:,1]-q)
                err = p["body_gt"][pol][:,[0,1,5,6,7,9]]-p["command_applied"][pol]
                dual = m & both
                rows.append(dict(policy=policy,domain=domain,case=case,phase=phase,window=win,
                    source=str(path),samples=int(m.sum()), vx_bias=float(err[:,0].mean()),
                    vy_bias=float(err[:,1].mean()),wz_bias=float(err[:,2].mean()),height_bias_mm=float(1000*err[:,5].mean()),
                    roll_mae_deg=float(np.rad2deg(np.abs(err[:,3]).mean())),pitch_mae_deg=float(np.rad2deg(np.abs(err[:,4]).mean())),
                    common_goal=float(wheel_target[m,0].mean()),common_actual=float(wheel_actual[m,0].mean()),
                    differential_goal=float(wheel_target[m,1].mean()),differential_actual=float(wheel_actual[m,1].mean()),
                    wheel_target_rmse=float(np.sqrt(np.mean((f["target"][m][:,WHEELS]-f["sensor_dq"][m][:,WHEELS])**2))),
                    torque_clip_rate=float(clipped.mean()), target_clip_rate=float((np.abs(f["target_raw"][m]-f["target"][m])>1e-6).mean()),
                    actuator_peak=float(np.max(np.abs(tor))),wheel_torque_margin=float(np.min((limit-np.abs(tor))[:,WHEELS])),
                    leg_torque_margin=float(np.min((limit-np.abs(tor))[:,LEGS])),hard_leg_margin=float(hard_margin.min()),
                    speed_margin=float(np.min(SPEED_LIMIT-np.abs(f["qvel_pre"][m,6:]))),
                    torque_rms=float(np.sqrt(np.mean(tor**2))),both_contact=float(both[m].mean()),active_wheel_samples=int(active.sum()),
                    slip_long_abs=float(np.abs(contacts[:,:,2][active]).mean()) if active.any() else None,
                    slip_lat_abs=float(np.abs(contacts[:,:,3][active]).mean()) if active.any() else None,
                    normal_l_minus_r=float((contacts[:,0,1]-contacts[:,1,1]).mean()),
                    odom_simple_rmse=float(np.sqrt(np.mean((odom[dual,1]-odom[dual,0])**2))) if dual.any() else None,
                    odom_slip_adjusted_rmse=float(np.sqrt(np.mean((odom[dual,2]-odom[dual,0])**2))) if dual.any() else None,
                    latch_rate=float(p["position_latched"][pol].mean()),
                    wheel_obs_max_m=float(np.max(np.abs(p["obs"][pol,33]))/5)))
    csv_save(root/"mechanisms.csv",rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit","cross","physics"))
    args=parser.parse_args()
    print(f"[DESKTOP_DRY_RUN] {args.stage}",flush=True)
    if args.stage=="audit":
        control_metrics(RESULT,checkpoint_paths())
    elif args.stage=="cross":
        cross_observation(RESULT,checkpoint_paths())
    else:
        physical(RESULT)


if __name__=="__main__":
    main()
