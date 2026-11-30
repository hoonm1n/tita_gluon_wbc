"""DESKTOP_DRY_RUN. Compare complete screens and isolate reward scale on the same transitions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from evaluate_posture_phase1 import B0, case_sets, ctrl
from report_posture_phase1 import (
    CHANNELS, Q_RANGE, SPEED_LIMIT, analyze, csv_save, gates, response, tracking,
)
from summarize_posture_phase1 import diff

CASES, SUITES = case_sets()
PHASE1 = Path("docs/exp/2026-11-24/posture_height_phase1")
SWEEP = ("B1", "H1", "H2", "H3")


def native_rows(folder, name):
    with np.load(folder / "rollout.npz") as stream:
        frames, names, requests, fail, reasons = (
            stream[k] for k in ("frames", "names", "requested", "first_failure", "reason"))
    with np.load(folder / "draws.npz") as stream:
        initial, quat = stream["initial_root"], stream["initial_quat"]
    motor_file = folder / "actuation.npz"
    motors = None
    if motor_file.exists():
        with np.load(motor_file) as stream:
            motors = dict(stream)
    stats, trans, motor, failures = [], [], [], []
    for i, case in enumerate(names):
        case = str(case)
        start = 0
        stop = len(frames) if fail[i] < 0 else int(fail[i])
        if fail[i] >= 0:
            failures.append(dict(policy=name, domain="native", case=case,
                                 gate="early_termination", axis=str(reasons[i])))
        common = dict(policy=name, domain="native", case=case)
        init_yaw = np.arctan2(2 * (quat[i, 0] * quat[i, 3] + quat[i, 1] * quat[i, 2]),
                              1 - 2 * (quat[i, 2]**2 + quat[i, 3]**2))
        for phase, segment in enumerate(CASES[case]):
            duration = segment[0]
            end = start + round(duration / .02)
            clip = slice(start, min(end, stop))
            state = frames[clip, i]
            if not len(state):
                break
            t = .02 * np.arange(1, len(state) + 1)
            actual, applied, requested = state[:, 6:12], state[:, :6], requests[clip, i]
            reached = np.flatnonzero(np.isclose(requested, applied, atol=5e-7, rtol=0).all(1))
            ramp_end = t[reached[0]] if reached.size else np.inf
            partial = dict(common, phase=phase, completed=end <= stop, elapsed_s=t[-1])
            for window, mask in (("all", t >= .5), ("late", (t > 50) & (end <= stop)),
                                 ("tail2", t > duration - 2), ("ramp", t < ramp_end),
                                 ("post_ramp2", (t >= ramp_end) & (t < ramp_end + 2))):
                if not mask.any():
                    continue
                for ref, goal in (("applied", applied), ("requested", requested)):
                    stats.append(dict(partial, window=window, ref=ref, **tracking(actual[mask], goal[mask])))
            origin = frames[start - 1, i, 13:15] if start else initial[i, :2]
            yaw = frames[start - 1, i, 12] if start else init_yaw
            heading = np.unwrap(np.r_[yaw, state[:, 12]])[1:] - yaw
            path = state[:, 13:15] - origin
            displacement = np.linalg.norm(path, axis=1)
            for j, axis in enumerate(CHANNELS):
                band = (.02, .02, .02, np.deg2rad(.5), np.deg2rad(.5), .005)[j]
                prior = frames[start - 1, i, 6+j] if start else actual[0, j]
                trans.append(dict(partial, axis=axis, **response(t, actual[:, j], prior, requested[-1, j], band),
                                  displacement_m=displacement[-1], max_displacement_m=displacement.max(),
                                  cross_track_max_m=np.abs(path @ [-np.sin(yaw), np.cos(yaw)]).max(),
                                  heading_max_deg=np.rad2deg(np.abs(heading).max())))
            start = end
        if motors is not None and stop:
            ticks = stop * 4
            for j, joint in enumerate(motors["joint_names"]):
                idx = ("left", "right").index(str(joint).split("_")[1])*4 + int(str(joint)[-1]) - 1
                q = motors["joint_position"][:ticks, i, j]
                motor.append(dict(common, joint=str(joint), rms=np.sqrt(np.mean(motors["torque"][:ticks, i, j]**2)),
                                  saturation=motors["saturated"][:ticks, i, j].mean(),
                                  hard_q=((q < Q_RANGE[idx, 0]) | (q > Q_RANGE[idx, 1])).sum() if idx % 4 != 3 else 0,
                                  speed_above_urdf=(np.abs(motors["joint_velocity"][:ticks, i, j]) > SPEED_LIMIT[idx]).sum(),
                                  base_ticks=(motors["base"][:ticks, i] > 1).sum(),
                                  knee_ticks=(motors["knee"][:ticks, i] > 1).sum(), complete=fail[i] < 0))
    return stats, trans, motor, failures


def screen(root):
    report = root / "analysis"
    report.mkdir(exist_ok=True)
    stats, trans, motors, failures, summary = [], [], [], [], []
    by_policy = defaultdict(set)
    for folder in sorted((root / "eval").glob("*")):
        for domain in ("sim100", "sim1"):
            for name in SUITES["screen"]:
                case = folder / domain / name
                if not (case / "manifest.json").exists():
                    continue
                a, b, c = analyze(case)
                stats.extend(a)
                trans.extend(b)
                motors.extend(c)
                by_policy[folder.name, domain].add(name)
    for (policy, domain), present in by_policy.items():
        if set(SUITES["screen"]) != present:
            continue
        f, result = gates(stats, trans, motors, SUITES["screen"], domain, policy)
        failures.extend(f)
        summary.append(result)
    b0_native = root / "eval/B0/native"
    if not (b0_native / "actuation.npz").exists():
        b0_native = PHASE1 / "eval/B0/native_screen"
    b_stats, b_trans, b_motor, _ = native_rows(b0_native, "B0")
    for folder in sorted((root / "eval").glob("*")):
        if folder.name == "B0":
            continue
        native = next((folder / name for name in ("native", "native_screen")
                       if (folder / name / "manifest.json").exists()), None)
        if native is None:
            continue
        s, t, m, early = native_rows(native, folder.name)
        complete_motor = bool(m and b_motor)
        with np.load(b0_native/"draws.npz") as base, np.load(native/"draws.npz") as candidate:
            assert set(base.files) == set(candidate.files)
            for field in base.files:
                np.testing.assert_array_equal(base[field], candidate[field], err_msg=f"{folder.name}/{field}")
        with np.load(b0_native/"rollout.npz") as base, np.load(native/"rollout.npz") as candidate:
            for field in ("names", "requested"):
                np.testing.assert_array_equal(base[field], candidate[field], err_msg=f"{folder.name}/{field}")
        f, result = gates(b_stats+s, b_trans+t, b_motor+m if complete_motor else [],
                          SUITES["screen"], "native", folder.name)
        failures.extend(f + early)
        summary.append(dict(result, failures=len(f)+len(early), motor_measured=complete_motor))
        stats.extend(s)
        trans.extend(t)
        motors.extend(m)
    stats.extend(b_stats)
    trans.extend(b_trans)
    motors.extend(b_motor)
    late = {(r["policy"], r["domain"], r["case"]): r for r in stats
            if r["phase"] == 0 and r["window"] == "late" and r["ref"] == "applied"}
    by_screen = {(r["policy"], r["domain"]): r for r in summary}
    for row in summary:
        policy, domain = row["policy"], row["domain"]
        for axis in ("roll", "pitch"):
            cases = ("combined", "pose_joint", "stop_" + axis)
            field = axis + "_mae"
            if not all((policy, domain, case) in late for case in cases):
                continue
            candidate = np.mean([late[policy, domain, case][field] for case in cases])
            baseline = np.mean([late["B0", domain, case][field] for case in cases])
            row[axis+"_mae_deg"] = np.rad2deg(candidate)
            row[axis+"_improvement_pct"] = 100*(1-candidate/baseline)
        if policy == "B0":
            continue
        step = policy.rsplit("_", 1)[-1]
        other = ("C1_s43_" if "_s43_" in policy else "B1_s42_")+step
        control = by_screen.get((other, domain))
        if control:
            row["control"] = other
            row["height_delta_vs_control_mm"] = row["core_height_mm"]-control["core_height_mm"]
    for name, values in (("screen", summary), ("gate_failures", failures), ("tracking", stats),
                         ("transitions", trans), ("actuation", motors)):
        csv_save(report / (name + ".csv"), values)
    late_failures = defaultdict(list)
    for item in failures:
        if item["gate"] == "late_regression" and item["axis"] in ("vx", "vy", "wz"):
            late_failures[item["policy"], item["domain"]].append(item)
    worst = []
    for (policy, domain), items in late_failures.items():
        for axis in ("vx", "vy", "wz"):
            same_axis = [row for row in items if row["axis"] == axis]
            if not same_axis:
                continue
            row = max(same_axis, key=lambda r: float(r["candidate"])-float(r["baseline"]))
            worst.append(dict(row, count=len(same_axis), delta=float(row["candidate"])-float(row["baseline"])))
    csv_save(report/"worst_speed.csv", worst)


def cross(root):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    exports = {"B0": B0}
    for arm in SWEEP:
        for step in (5000, 10000):
            exports[f"{arm}_{step}"] = PHASE1 / f"train/{arm}_s42/model_{step}"
    sessions = {name: ort.InferenceSession(str(ckpt / "sim2sim/actor/policy.onnx"), options,
                                           providers=["CPUExecutionProvider"])
                for name, ckpt in exports.items()}
    results = []
    for source in exports:
        if source == "B0":
            folder = PHASE1 / "eval/B0"
        else:
            arm, step = source.split("_")
            folder = (root if step == "5000" else PHASE1) / f"eval/{arm}_s42_{step}"
        for case in ("stop", "reverse_nominal", "curve", "curve_right_nominal", "combined"):
            for domain in ("sim100", "sim1"):
                with np.load(folder / domain / case / "policy.npz") as stream:
                    obs = stream["obs"][-500::10].reshape(-1, 38).astype(np.float32)
                    logged = stream["action"][-500::10].reshape(-1, 8)
                for model, session in sessions.items():
                    out = np.stack([session.run(None, {session.get_inputs()[0].name: row[None]})[0].ravel()
                                    for row in obs])
                    if model == source:
                        np.testing.assert_allclose(out, logged, atol=1e-6, rtol=0)
                    wheels = out[:, [3, 7]]
                    results.append(dict(source=source, model=model, domain=domain, case=case, samples=len(out),
                                        wheel_left=wheels[:, 0].mean(), wheel_right=wheels[:, 1].mean(),
                                        wheel_common=wheels.mean(), wheel_differential=np.diff(wheels, axis=1).mean()/2,
                                        leg_delta_rms=np.sqrt(np.mean((out[:, [0, 1, 2, 4, 5, 6]]
                                                                       - logged[:, [0, 1, 2, 4, 5, 6]])**2))))
    csv_save(root / "analysis/cross_observation.csv", results)


def audit(root):
    import yaml

    old_env = yaml.safe_load((B0 / "mjlab_env.yaml").read_text())
    old_agent = json.loads((B0 / "agent.json").read_text())
    summaries = {}
    for manifest in sorted((root / "train").glob("*/followup.json")):
        arm = json.loads(manifest.read_text())
        invocation = arm["argv"][arm["argv"].index("--run_name")+1]
        parent = json.loads((manifest.parent/"protocol.json").read_text())
        assert all(ctrl.sha256(Path(p)) == h for p, h in parent["checkpoint_files"].items())
        assert all(ctrl.sha256(Path(parent["source"])/p) == h for p, h in parent["training_sources"].items())
        assert ctrl.sha256(Path(__file__).with_name("train_posture_phase1.py")) == parent["wrapper_sha256"]
        results = [p for p in root.parent.glob("tita_mjlab_*_args.json") if json.loads(p.read_text()).get("run_name") == invocation]
        done = [p.with_name(p.name.replace("_args.json", "_result.json")) for p in results]
        passed = [json.loads(p.read_text()) for p in done if p.exists() and json.loads(p.read_text())["evidence_status"] == "PASS"]
        if not passed:
            continue
        assert len(passed) == 1
        result = passed[0]
        assert result["step"] == arm["steps"] and result["updates"] == 2*arm["steps"]-52
        source = Path(result["checkpoint"]).parent
        snapshots = {}
        for step in (1000, 2500, 5000, 10000):
            cp = source / f"model_{step}"
            if not cp.exists():
                continue
            env = yaml.safe_load((cp/"mjlab_env.yaml").read_text())
            learner = json.loads((cp/"agent.json").read_text())
            env_delta = diff(old_env, env)
            learner_delta = diff(old_agent, learner)
            allowed = {"/seed", "/rewards/base_height_l2/weight", "/rewards/flat_orientation_l2/weight"}
            if arm["height_cost"] != "legacy_l2":
                allowed.update(("/rewards/base_height_l2/func", "/rewards/base_height_l2/params/kind",
                                "/rewards/base_height_l2/params/cost", "/rewards/base_height_l2/params/delta"))
            assert set(env_delta) <= allowed, env_delta
            assert set(learner_delta) <= {"/agent/seed", "/agent/load_optimizer", "/agent/load_reward_normalizer"}, learner_delta
            assert learner["agent"]["learning_rate_decay_step"] == 200000
            assert learner["agent"]["seed"] == env["seed"] == arm["seed"]
            assert not learner["agent"]["load_optimizer"] and not learner["agent"]["load_reward_normalizer"]
            assert env["rewards"]["base_height_l2"]["weight"] == arm["height_weight"]
            assert env["rewards"]["flat_orientation_l2"]["weight"] == arm["orientation_weight"]
            sha = ctrl.sha256(cp/"actor.pt")
            if step == result["step"]:
                assert result["checkpoint_sha256"] == sha
            snapshots[str(step)] = dict(checkpoint=str(cp), actor_sha256=sha,
                env_diff=env_delta, learner_diff=learner_delta)
        summaries[manifest.parent.name] = dict(steps=arm["steps"], updates=result["updates"], snapshots=snapshots)

    paired = {}
    for folder in sorted((root/"eval").iterdir()):
        if folder.name == "B0" or not folder.is_dir():
            continue
        matches = {}
        for domain in ("sim100", "sim1"):
            count = 0
            for name in SUITES["screen"]:
                baseline = root/"eval/B0"/domain/name
                trial = folder/domain/name
                if not (trial/"manifest.json").exists():
                    continue
                a, b = [json.loads((p/"manifest.json").read_text()) for p in (baseline, trial)]
                assert ctrl.sha256(trial/"config.json") == b["effective_config_sha256"]
                non_config = {"checkpoint_sha256", "onnx_sha256", "saved_config_sha256", "effective_config_sha256",
                              "wall_seconds", "started_monotonic_ns", "ticks", "physics_ticks", "evidence_status"}
                assert {k:v for k,v in a.items() if k not in non_config} == {k:v for k,v in b.items() if k not in non_config}
                with np.load(baseline/"initial.npz") as first, np.load(trial/"initial.npz") as second:
                    for key in first.files:
                        np.testing.assert_array_equal(first[key], second[key])
                with np.load(baseline/"policy.npz") as first, np.load(trial/"policy.npz") as second:
                    for key in ("tick", "phase", "requested", "command_applied"):
                        np.testing.assert_array_equal(first[key][:b["ticks"]], second[key])
                count += 1
            matches[domain] = count
        paired[folder.name] = matches
    ctrl.output_json(root/"analysis/audit.json", dict(training=summaries, paired_sim=paired))


def nstep(reward, terminated, truncated, gamma):
    done = terminated | truncated
    length = len(reward)-2
    spans = np.full(done[:length].shape, 3, dtype=np.int64)
    spans[done[:length]] = 1
    spans[(spans == 3) & done[1:length+1]] = 2
    total = reward[:length].copy()
    for offset in (1, 2):
        total += gamma**offset * reward[offset:offset+length] * (spans > offset)
    return total, spans


def normalization(rewards, done, gamma, bound):
    discounted = np.zeros(rewards.shape[1], np.float64)
    mean = m2 = largest = 0.
    count = .0001
    out = []
    for reward, finished in zip(rewards, done):
        discounted = gamma * discounted * (~finished) + reward
        largest = max(largest, np.abs(discounted).max())
        size = len(discounted)
        shift = discounted.mean()-mean
        joined = count+size
        m2 += ((discounted-discounted.mean())**2).sum() + shift**2 * count*size/joined
        mean += shift*size/joined
        count = joined
        out.append(max(np.sqrt((m2+.0001)/count+1e-8), largest/bound))
    return np.asarray(out)


def diagnose(root):
    import torch
    import train_posture_phase1 as phase1
    from train_posture_followup import height_loss

    phase1.train.runtime.setup_imports(False)
    from flash_rl.agents.flashSAC.agent import FlashSACConfig
    from flash_rl.agents.flashSAC.update import _compute_categorical_td_target, _select_min_q_log_probs

    torch.set_num_threads(2)
    project = getattr(_compute_categorical_td_target, "_torchdynamo_orig_callable", _compute_categorical_td_target)
    cfg_data = json.loads((B0 / "agent.json").read_text())["agent"]
    cfg = FlashSACConfig(**{**cfg_data, "device_type": "cpu", "buffer_device_type": "cpu",
                           "buffer_max_length": 4096, "buffer_min_length": 2048, "load_optimizer": False,
                           "load_reward_normalizer": False})
    agent = phase1.train.runtime.make_agent(SimpleNamespace(num_envs=256, actor_obs_dim=38, critic_obs_dim=42,
                                                           action_dim=8), cfg)
    agent.load(str(B0))
    parent_norm = torch.load(B0/"reward_normalizer.pt", map_location="cpu", weights_only=True)
    parent_d = max(float((parent_norm["G_rms_var"]+1e-8).sqrt()), float(parent_norm["G_r_max"])/cfg.normalized_G_max)
    outputs, exposure = [], []
    for file in sorted((root/"diagnostics").glob("*/manifest.json")):
        info = json.loads(file.read_text())
        with np.load(file.parent/"transitions.npz") as z:
            reward, term, trunc, err, upright = (z[k] for k in ("reward","terminated","truncated","height_error","upright"))
            done = term | trunc
            t = z["terms"][:, :, info["terms"].index("base_height_l2")]
            others = reward-t*info["dt"]
            applied, requested, velocity = (z[k] for k in ("pose_applied", "pose_requested", "velocity_applied"))
            label = np.full(reward.shape, "stop", dtype="<U15")
            x, yaw = velocity[:, :, 0], velocity[:, :, 2]
            label[(x>.05)&(abs(yaw)<=.1)] = "forward"
            label[(x<-.05)&(abs(yaw)<=.1)] = "reverse"
            label[(abs(x)<=.05)&(yaw>.1)] = "left_turn"
            label[(abs(x)<=.05)&(yaw<-.1)] = "right_turn"
            for sign, direction in ((1, "fwd"), (-1, "rev")):
                label[(sign*x>.05)&(yaw>.1)] = direction+"_left_curve"
                label[(sign*x>.05)&(yaw<-.1)] = direction+"_right_curve"
            plateau = (np.abs(applied-requested)<1e-6).all(2)
            streak = np.zeros(reward.shape[1], dtype=int)
            retained = np.zeros_like(plateau)
            for tick, at in enumerate(plateau):
                same = (label[tick] == label[tick-1]) & (requested[tick] == requested[tick-1]).all(1) & ~done[tick-1] if tick else False
                streak = np.where(at, np.where(same, streak+1, 1), 0)
                retained[tick] = streak >= 150
            for mode in np.unique(label):
                for band, mask in (("all", np.ones_like(plateau)), ("high", requested[:,:,2] >= .37),
                                   ("low", requested[:,:,2] <= .30)):
                    strata = (label == mode) & mask
                    if strata.any():
                        exposure.append(dict(run=file.parent.name, mode=mode, band=band, ticks=int(strata.sum()),
                                             plateau=plateau[strata].mean(), held3=retained[strata].mean()))
            # Split intervals on applied motion mode, requested pose or episode boundaries.
            intervals = defaultdict(list)
            for e in range(reward.shape[1]):
                changes = np.r_[True, (label[1:,e] != label[:-1,e]) | done[:-1,e] |
                                np.any(requested[1:,e] != requested[:-1,e], axis=1)]
                starts = np.flatnonzero(changes)
                for start, end in zip(starts, np.r_[starts[1:], len(reward)]):
                    height = requested[start,e,2]
                    band = "high" if height >= .37 else "low" if height <= .30 else "middle"
                    intervals[str(label[start,e]), band].append(int(retained[start:end,e].any()))
            for (mode, band), reached in intervals.items():
                exposure.append(dict(run=file.parent.name, mode=mode, band=band, intervals=len(reached),
                                     intervals_held3=int(sum(reached)), interval_held3_rate=np.mean(reached)))
            _, spans = nstep(reward, term, trunc, cfg.gamma)
            chosen = np.random.default_rng(82001).choice((len(reward)-2)*16, 2048, replace=False)
            ti, en = np.unravel_index(chosen, (len(reward)-2, 16))
            endpoint = ti + spans[ti,en] - 1
            with torch.no_grad(), torch.random.fork_rng():
                torch.manual_seed(82002)
                next_a, aux = agent._actor(observations=torch.from_numpy(z["actor_next"][endpoint,en]), training=False)
                entropy = agent._temperature() * aux["log_prob"]
                q, aux = agent._target_critic(observations=torch.from_numpy(z["critic_next"][endpoint,en]),
                                               actions=next_a, training=True)
                logs = _select_min_q_log_probs(q, aux["log_prob"])
                atoms = torch.linspace(cfg.critic_min_v, cfg.critic_max_v, cfg.critic_num_bins)
                discount = torch.from_numpy((cfg.gamma ** spans[ti,en]).astype(np.float32))
                terminated = torch.from_numpy(term[endpoint,en])
                bootstrap = discount[:,None] * (atoms-entropy.reshape(-1,1)) * (~terminated[:,None])
            err_tensor = torch.from_numpy(err)
            unit = err_tensor.abs()/.02
            exp = lambda x: -torch.expm1(-x.square())
            shapes = {"legacy_10": (-10, err_tensor.square()),
                      "L2_25": (-25, height_loss(err_tensor, "legacy_l2", .02)),
                      "normalized_25": (-25, height_loss(err_tensor, "normalized_l2", .02)),
                      "Huber_25": (-25, height_loss(err_tensor, "huber", .02)),
                      "L1_25": (-25, .02**2*unit),
                      "exp_25": (-25, .02**2*exp(unit)/exp(torch.tensor(1.))),
                      "multiexp_25": (-25, .02**2*(exp(unit)+exp(unit/3))/(exp(torch.tensor(1.))+exp(torch.tensor(1/3))))}
            torch.testing.assert_close(shapes["L2_25"][1], shapes["normalized_25"][1], atol=1e-8, rtol=1e-6)
            for name, (weight, loss) in shapes.items():
                height = weight * upright * loss.numpy() * info["dt"]
                raw = others + height
                recorded = normalization(raw, done, cfg.gamma, cfg.normalized_G_max)
                total, _ = nstep(raw, term, trunc, cfg.gamma)
                for scale, d in (("parent_global_fixed", parent_d), ("stream_final", recorded[-1])):
                    nr = torch.from_numpy((total[ti,en]/d).astype(np.float32))
                    target = nr[:,None] + bootstrap
                    probs = project(target_log_probs=logs, reward=nr, done=terminated.float(), actor_entropy=entropy, gamma=discount,
                                    num_bins=cfg.critic_num_bins, min_v=cfg.critic_min_v, max_v=cfg.critic_max_v)
                    for band, mask in (("all", np.ones(len(ti), bool)), ("small", np.abs(err[ti,en]) < .02),
                                       ("large", np.abs(err[ti,en]) >= .05)):
                        if mask.any():
                            outputs.append(dict(run=file.parent.name, cost=name, scale=scale, band=band, n=int(mask.sum()),
                                denom=d, height_abs=np.abs(height[ti,en][mask]).mean(), raw_p50=np.median(total[ti,en][mask]),
                                normalized_p50=nr[mask].median().item(), target_mean=(probs[mask]*atoms).sum(1).mean().item(),
                                outside=(logs[mask].exp()*((target[mask]<atoms[0])|(target[mask]>atoms[-1]))).sum(1).mean().item(),
                                edge=probs[mask][:,[0,-1]].sum(1).mean().item()))
    (root/"analysis").mkdir(exist_ok=True)
    csv_save(root/"analysis/real_batch_targets.csv", outputs)
    csv_save(root/"analysis/exposure.csv", exposure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("screen", "cross", "diagnose", "audit"))
    args = parser.parse_args()
    {"screen": screen, "cross": cross, "diagnose": diagnose, "audit": audit}[args.action](args.root)
