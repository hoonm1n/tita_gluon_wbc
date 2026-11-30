"""DESKTOP_DRY_RUN. Analyze saved stop references, Oracle results and input timing."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import analyze_posture_followup as phase2
from report_posture_phase1 import CORE, analyze, csv_save

OLD = Path(__file__).resolve().parents[1] / "docs/exp/2026-11-24/posture_height_followup"
CASES = ("stop", "reverse_high", "curve_height", "curve_right_high", "combined", "sequence", "sequence_mirror")
POLICIES = ("B0", "W1_s42_10000", "B1_s42_10000", "C1_s43_10000", "P2H_s42_10000")


def trace(path):
    with np.load(path / "policy.npz") as p, np.load(path / "physics.npz") as f:
        select = np.unique(f["policy_tick"], return_index=True)[1]
        target, wheels = f["target"][select][:, [3, 7]], f["sensor_dq"][select][:, [3, 7]]
        return dict(t=p["t_post"], qpos=p["qpos"], vx=p["body_gt"][:, 0],
                    command=p["command_applied"], wheel_obs=p["obs"][:, 33]/5,
                    latch=p["position_latched"], target=target, wheels=wheels,
                    slip=f["contacts"][select][:, :, 2], load=f["contacts"][select][:, :, 1])


def diagnose(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for domain in ("sim100", "sim1"):
        for case in CASES:
            fig, axes = plt.subplots(4, 1, sharex=True, figsize=(9, 8))
            for policy in POLICIES:
                path = OLD / "eval" / policy / domain / case
                z = trace(path)
                stopped = np.max(np.abs(z["command"][:, :3]), axis=1) < 1e-7
                if case.startswith("sequence"):
                    starts = np.flatnonzero(stopped & ~np.r_[False, stopped[:-1]])
                    first = starts[-1]
                else:
                    first = 0
                xy = z["qpos"][first:, :2]
                with np.load(path / "initial.npz") as init:
                    anchor = init["qpos"][:2] if first == 0 else z["qpos"][first-1, :2]
                dist = np.linalg.norm(xy - anchor, axis=1)
                sl = slice(first, None)
                time = z["t"][sl] - z["t"][first] + .02
                late = time >= time[-1] - 10.
                mean = z["target"][sl].mean(1)
                actual = z["wheels"][sl].mean(1)
                rows.append(dict(policy=policy, domain=domain, case=case,
                    displacement_max=float(dist.max()), displacement_final=float(dist[-1]),
                    late_vx=float(z["vx"][sl][late].mean()),
                    latch_fraction=float(z["latch"][sl].mean()),
                    late_wheel_obs_abs_max=float(np.abs(z["wheel_obs"][sl][late]).max()),
                    late_wheel_goal_mean=float(mean[late].mean()), late_wheel_actual_mean=float(actual[late].mean()),
                    late_wheel_goal_half_difference=float(np.diff(z["target"][sl][late], axis=1).mean()/2),
                    late_wheel_actual_half_difference=float(np.diff(z["wheels"][sl][late], axis=1).mean()/2),
                    slip_abs_mean=float(np.abs(z["slip"][sl][late]).mean()),
                    wheel_load_mean=float(z["load"][sl][late].mean())))
                axes[0].plot(time, z["vx"][sl], label=policy)
                axes[1].plot(time, dist)
                axes[1].plot(time, np.abs(z["wheel_obs"][sl]), linestyle=":", color=axes[1].lines[-1].get_color())
                axes[2].plot(time, mean)
                axes[2].plot(time, actual, linestyle=":", color=axes[2].lines[-1].get_color())
                axes[3].plot(time, np.abs(z["slip"][sl]).mean(1))
            for axis, label in zip(axes, ("Body vx [m/s]", "Distance / wheel error [m]",
                                           "Goal / measured [rad/s]", "Mean abs slip [m/s]")):
                axis.set_ylabel(label)
            axes[0].legend(fontsize=8, ncol=3)
            axes[-1].set_xlabel("Time from segment start [s]")
            fig.tight_layout()
            if case in ("stop", "reverse_high", "sequence_mirror", "combined"):
                fig.savefig(root / "analysis" / f"{domain}_{case}.png", dpi=120)
            plt.close(fig)
    csv_save(root/"analysis/d0_sim.csv", rows)
    timing, anchor_rows = [], []
    for path in sorted((OLD/"diagnostics").glob("*_*/transitions.npz")):
        with np.load(path) as z:
            command = z["velocity_applied"][:, :16]
            position, anchor = z["root_position"][:, :, :2], z["anchor"][:, :, :2]
            tick = z["elapsed_ticks"][:, :16]
            pre_vx = z["critic_obs"][:, :, 0] / 2
            gt = z["body_velocity"][:, :, 0]
            for offset in (-1, 0, 1):
                i = np.arange(1, len(pre_vx)-1)
                valid = (tick[i+offset]-tick[i]) == offset
                valid &= (tick[i]-tick[i-1]) == 1
                err = (pre_vx[i]-gt[i+offset])[valid]
                timing.append(dict(run=path.parent.name, reward_sample_offset=offset, n=len(err),
                                   rmse_m_s=float(np.sqrt(np.mean(err**2)))))
            near_zero = (np.abs(command) <= np.array([.02, .02, .03])).all(-1)
            for i in range(position.shape[1]):
                starts = near_zero[:, i] & (~np.r_[False, near_zero[:-1, i]] | (tick[:, i] <= 1))
                start = None
                for j in range(len(position)):
                    if not near_zero[j, i]:
                        start = None
                        continue
                    if starts[j]:
                        start = j
                    if start is None or j-start < 50:
                        continue
                    fixed = np.linalg.norm(position[j, i]-position[start, i])
                    if fixed >= .02:
                        anchor_rows.append(dict(run=path.parent.name, world=i, start=int(start), end=j,
                            vx=float(gt[j, i]), fixed_m=float(fixed),
                            current_anchor_m=float(np.linalg.norm(position[j, i]-anchor[j, i])),
                            anchor_movement_m=float(np.linalg.norm(anchor[j, i]-anchor[start, i])),
                            latch=bool(z["latch"][j, i]), wheel_error_m=float(z["wheel_error"][j, i])))
    csv_save(root/"analysis/d0_timing.csv", timing)
    csv_save(root/"analysis/d0_native_anchor.csv", anchor_rows)


def score(root):
    phase2.screen(root)
    def read(name):
        with (root/"analysis"/name).open() as stream:
            return list(csv.DictReader(stream))
    screen = {(r["policy"], r["domain"]): r for r in read("screen.csv")}
    rows = []
    for (name, domain), v in screen.items():
        if not name.startswith("V25_"):
            continue
        z = screen["Z"+name[1:], domain]
        rows.append(dict(candidate=name, control=z["policy"], domain=domain,
                         height_oracle_mm=v["core_height_mm"], height_zero_mm=z["core_height_mm"],
                         delta_mm=float(v["core_height_mm"])-float(z["core_height_mm"]),
                         gates_oracle=v["failures"], gates_zero=z["failures"]))
    csv_save(root/"analysis/oracle_pairs.csv", rows)

    track = read("tracking.csv")
    late = {(r["policy"], r["domain"], r["case"]): r for r in track
            if r["phase"] == "0" and r["window"] == "late" and r["ref"] == "applied"}
    masks, masked_completion = [], []
    for folder in sorted((root/"masked").glob("*")):
        name = folder.name
        data = []
        for domain in ("sim100", "sim1"):
            for case in sorted((folder/domain).glob("*/manifest.json")):
                saved = json.loads(case.read_text())
                missed = saved["ticks"] < round(saved["requested_seconds"]/saved["dt_policy"])
                with (case.parent/"events.csv").open() as events:
                    failures = list(csv.DictReader(events))
                masked_completion.append(dict(policy=name, domain=domain, case=case.parent.name,
                    elapsed_s=saved["ticks"] * saved["dt_policy"], complete=not missed,
                    reason=";".join(event["reason"] for event in failures) if failures else ""))
                data.extend(analyze(case.parent)[0])
        if (folder/"native/manifest.json").exists():
            data.extend(phase2.native_rows(folder/"native", name)[0])
            with np.load(folder/"native/rollout.npz") as z:
                for case, first, reason in zip(z["names"], z["first_failure"], z["reason"]):
                    masked_completion.append(dict(policy=name, domain="native", case=case,
                        elapsed_s=(z["frames"].shape[0] if first < 0 else first+1)*.02,
                        complete=first < 0, reason=reason))
        for item in data:
            key = name, item["domain"], item["case"]
            if item["phase"] != 0 or item["window"] != "late" or item["ref"] != "applied" or key not in late:
                continue
            masks.append(dict(policy=name, domain=key[1], case=key[2],
                              **{a+"_delta": float(item[a+"_mae"])-float(late[key][a+"_mae"])
                                 for a in ("vx", "vy", "wz", "height", "roll", "pitch")}))
    csv_save(root/"analysis/masked_deltas.csv", masks)
    csv_save(root/"analysis/masked_completion.csv", masked_completion)

    early = []
    for folder in sorted((root/"early_eval").glob("*")):
        for manifest in sorted(folder.glob("sim*/*/manifest.json")):
            early.extend(analyze(manifest.parent)[0])
    csv_save(root/"analysis/early_tracking.csv", early)

    supplements = []
    for (name, domain), r in screen.items():
        if name == "B0":
            continue
        for metric, limit in (("curve_height_mm", 50), ("combined_mm", 50)):
            if float(r[metric]) > limit:
                supplements.append(dict(policy=name, domain=domain, metric=metric, actual=r[metric], limit=limit))
    csv_save(root/"analysis/height_absolute.csv", supplements)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    domains = ("sim100", "sim1", "native")
    base_native = np.mean([float(late["B0", "native", case]["height_mae"])*1000 for case in CORE])
    screen["B0", "native"] = {"core_height_mm": base_native}
    policies = sorted({name for name, _ in screen}, key=lambda name: (name != "B0", name))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for axis, domain in zip(axes, domains):
        names = [name for name in policies if (name, domain) in screen]
        scores = [screen[name, domain] for name in names]
        colors = ["#777777" if name == "B0" else "#247b8f" if name.startswith("V") else "#978041"
                  for name in names]
        axis.bar(np.arange(len(names)), [float(r["core_height_mm"]) for r in scores], color=colors)
        axis.axhline(.75 * float(screen["B0", domain]["core_height_mm"]), linestyle=":", color="black")
        axis.set_xticks(np.arange(len(names)), names, rotation=45, ha="right")
        axis.set_title(domain)
    axes[0].set_ylabel("Core driving Height MAE [mm]")
    fig.tight_layout()
    fig.savefig(root/"analysis/height_comparison.png", dpi=144)
    plt.close(fig)
    policies = ("B0", "Z25_s42_10000", "V25_s42_10000")
    for domain in ("sim100", "sim1"):
        for case in ("reverse_high", "sequence_mirror", "combined"):
            fig, axes = plt.subplots(4, 1, sharex=True, figsize=(9, 7))
            sources = [(name, root/"eval"/name/domain/case) for name in policies]
            sources += [("V25 input masked", root/"masked"/policies[-1]/domain/case)]
            for name, folder in sources:
                if not (folder/"manifest.json").exists():
                    continue
                z = trace(folder)
                first = 0
                if case == "sequence_mirror":
                    stopped = np.max(np.abs(z["command"][:, :3]), axis=1) < 1e-7
                    first = np.flatnonzero(stopped & ~np.r_[False, stopped[:-1]])[-1]
                sl = slice(first, None)
                time = z["t"][sl] - z["t"][first] + .02
                with np.load(folder/"initial.npz") as init:
                    origin = init["qpos"][:2] if first == 0 else z["qpos"][first-1,:2]
                axes[0].plot(time, z["vx"][sl], label=name)
                axes[1].plot(time, z["target"][sl].mean(1))
                axes[1].plot(time, z["wheels"][sl].mean(1), linestyle=":", color=axes[1].lines[-1].get_color())
                if case == "sequence_mirror":
                    xy = z["qpos"][sl, :2]
                    axes[2].plot(time, np.linalg.norm(xy-origin, axis=1))
                    axes[2].plot(time, np.abs(z["wheel_obs"][sl]), linestyle=":", color=axes[2].lines[-1].get_color())
                else:
                    axes[2].plot(time, (z["qpos"][sl, 2]-z["command"][sl, 5])*1000)
                axes[3].plot(time, np.abs(z["slip"][sl]).mean(1))
            labels = ["Body vx [m/s]", "Wheel goal / actual [rad/s]",
                      "Displacement [m]" if case == "sequence_mirror" else "Height error [mm]", "Abs slip [m/s]"]
            for axis, label in zip(axes, labels):
                axis.set_ylabel(label)
            axes[0].legend(fontsize=8)
            axes[-1].set_xlabel("Time from segment start [s]")
            fig.tight_layout()
            fig.savefig(root/"analysis"/f"oracle_{domain}_{case}.png", dpi=120)
            plt.close(fig)


def same_observation(root):
    import torch
    from evaluate_posture_phase3 import torch_policy

    rows = []
    for run in sorted((root/"train").glob("V25_*/run_result.json")):
        name = run.parent.name + "_10000"
        path = Path(json.loads(run.read_text())["checkpoint"])
        model = torch_policy(path)
        with torch.inference_mode():
            for domain in ("sim100", "sim1"):
                for case in CASES:
                    with np.load(root/"eval"/name/domain/case/"policy.npz") as z:
                        original = torch.from_numpy(z["obs"][::5])
                        full = model(original).numpy()
                        np.testing.assert_allclose(full, z["action"][::5], atol=1e-5, rtol=1e-4)
                    masked = original.clone()
                    masked[:, 38] = 0
                    delta = model(masked).numpy() - full
                    wheels = delta[:, [3, 7]]
                    rows.append(dict(policy=name, domain=domain, case=case, samples=len(original),
                        wheel_common_delta_rms=float(np.sqrt(np.mean(wheels.mean(1)**2))),
                        wheel_difference_delta_rms=float(np.sqrt(np.mean((np.diff(wheels, axis=1)/2)**2))),
                        leg_delta_rms=float(np.sqrt(np.mean(delta[:, [0,1,2,4,5,6]]**2)))))
    csv_save(root/"analysis/same_observation_mask.csv", rows)


def audit(root):
    import yaml
    from evaluate_posture_phase1 import B0, case_sets, ctrl

    baseline = yaml.safe_load((B0/"mjlab_env.yaml").read_text())
    agent = json.loads((B0/"agent.json").read_text())["agent"]
    records = []
    _, suites = case_sets()
    for folder in sorted((root/"train").glob("*/run_result.json")):
        info = json.loads(folder.read_text())
        run = folder.parent.name
        final = Path(info["checkpoint"])
        assert info["step"] == 10000 and info["updates"] == 19948
        for step in (1000, 2500, 5000, 10000):
            path = final.parent/f"model_{step}"
            meta = json.loads((path/"ddt.json").read_text())
            assert (meta["actor_obs_dim"], meta["critic_obs_dim"], meta["action_dim"]) == (39,42,8)
            cfg = yaml.safe_load((path/"mjlab_env.yaml").read_text())
            extension = cfg["observations"]["policy"]["terms"].pop("phase3_extra")
            assert extension["params"]["mode"] == ("vx" if run.startswith("V") else "zero")
            assert extension["scale"] is None and extension["noise"] is None
            assert cfg["rewards"]["base_height_l2"]["weight"] == -25
            cfg["rewards"]["base_height_l2"]["weight"] = -10.
            changed = {k: [baseline[k], v] for k,v in cfg.items() if v != baseline[k]}
            assert set(changed) <= {"seed"}, changed.keys()
            effective = json.loads((path/"agent.json").read_text())["agent"]
            delta = {k: [agent[k], val] for k,val in effective.items() if val != agent[k]}
            assert set(delta) <= {"seed", "load_reward_normalizer", "load_optimizer"}, delta
            assert effective["learning_rate_decay_step"] == 200000
            assert not effective["load_optimizer"] and not effective["load_reward_normalizer"]
            assert ctrl.sha256(path/"actor.pt") == meta["actor_sha256"]
            assert all(ctrl.sha256(ctrl.ORIGINAL/key) == value for key, value in meta["training_source_sha256"].items())
            assert ctrl.sha256(path/"env.pkl") == meta["env_config_sha256"]
            _, bundle = ctrl.verify_bundle(path)
            assert bundle["inference_input"] == 39 and bundle["simulation_only"]
            eval_root = root/("eval" if step >= 5000 else "early_eval")/f"{run}_{step}"
            expected = set(suites["screen"] if step >= 5000 else CASES)
            mode = extension["params"]["mode"]
            for domain, variant in (("sim100", "baseline"), ("sim1", "impratio=1")):
                manifests = sorted((eval_root/domain).glob("*/manifest.json"))
                assert {m.parent.name for m in manifests} == expected, (run, step, domain)
                for m in manifests:
                    item = json.loads(m.read_text())
                    assert item["checkpoint_sha256"] == meta["actor_sha256"]
                    assert item["onnx_sha256"] == bundle["onnx_sha256"]
                    assert (item["variant"], item["extension"]) == (variant, mode)
                    assert (m.parent/"oracle_timing.npz").exists()
            if step >= 5000:
                item = json.loads((eval_root/"native/manifest.json").read_text())
                assert item["checkpoint_sha256"] == meta["actor_sha256"]
                assert item["worlds"] == len(expected) and item["extension"] == mode
                assert (eval_root/"native/actuation.npz").is_file()
            records.append(dict(arm=run, step=step, path=str(path), actor_sha256=meta["actor_sha256"],
                                mode=mode, agent_diff=delta, other_env_diff=changed, cases_per_domain=len(expected)))
    ctrl.output_json(root/"analysis/audit.json", dict(execution_domain="DESKTOP_DRY_RUN",
        evidence_status="PASS", source_b0_sha256=ctrl.sha256(B0/"actor.pt"), checkpoints=records))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("diagnose", "score", "audit", "mask"))
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    {"diagnose": diagnose, "score": score, "audit": audit, "mask": same_observation}[args.action](args.root)
