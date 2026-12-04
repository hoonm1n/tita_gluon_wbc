"""VALIDATION_SIM: compare 500 Hz Base-only runs at two physics timesteps."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate_history_policy import cases

ACTOR_SHA = "7b7e9bdfbe75d48b98e08d2516e913f2d6a2d9df828a64c59af45c6f158d6de3"
SUITES = ("representative", "edge", "combined")
DOMAINS = ("native", "sim1", "sim100")
PAIRS = ((1000, 2000), (2000, 4000))
REQUIRED_SUITES = tuple((domain, suite) for domain in DOMAINS for suite in SUITES
                        if domain == "native" or suite != "combined")


def read(path):
    return json.loads(path.read_text())


def sim_rows(folder, suite, hz):
    definitions, suites = cases()
    for case in suites[suite]:
        path = folder / case
        manifest = read(path / "manifest.json")
        validate_manifest(manifest, hz, manifest["dt_policy"])
        with np.load(path / "policy.npz") as policy, np.load(path / "physics.npz") as physics:
            predicted_times = np.arange(len(physics["t_pd_sim"])) * .002
            np.testing.assert_allclose(physics["t_pd_sim"], predicted_times, atol=1e-7, rtol=0)
            if (len(predicted_times) != manifest["ticks"] * 10
                    or manifest["physics_ticks"] != manifest["ticks"] * (hz // 50)):
                raise ValueError(f"Unexpected Sim2Sim tick counts in {path}")
            sat = np.abs(physics["pd"][:, [3, 7]]) >= np.asarray(manifest["torque_limit"])[[3, 7]] - 1e-6
            score = read(path / "absolute_scores.json")
            provenance = [(k, manifest[k]) for k in (
                "seed", "mujoco", "onnx_sha256", "saved_config_sha256", "xml_sha256",
                "gain_kp", "gain_kd", "torque_limit", "solver", "impratio", "integrator",
                "iterations", "ls_iterations", "mass", "inertia", "com", "armature",
                "geom_friction", "geom_dim", "geom_solref", "geom_solimp")]
            with np.load(path / "initial.npz") as initial:
                provenance += [(key, initial[key].tolist()) for key in ("qpos", "qvel", "last_action", "ctrl")]
            yield (case, 0), score, policy["requested"], policy["command_applied"], sat, provenance


def native_rows(folder, hz, suite):
    manifest = read(folder / "manifest.json")
    validate_manifest(manifest, hz, manifest["dt"])
    with np.load(folder / "rollout.npz") as trace, np.load(folder / "control.npz") as control:
        torques, limits = control["torque"], control["limits"]
        requested, applied, failures = trace["requested"], trace["applied"], trace["first_failure"]
        if (torques.shape[2] != 10 or manifest["pd_ticks"] != len(torques) * 10
                or manifest["physics_ticks"] != len(torques) * (hz // 50)):
            raise ValueError(f"Unexpected Native tick counts in {folder}")
        rows = read(folder / "absolute_scores.json")
        if suite == "combined":
            expected = {(name, draw) for name in
                        ("stop", "forward_nominal", "reverse_high", "left_turn_stop", "combined")
                        for draw in range(64)}
        else:
            expected = {(name, 0) for name in cases()[1][suite]}
        if {(row["case"], row["draw"]) for row in rows} != expected or len(rows) != len(expected):
            raise ValueError(f"Incomplete Native suite {suite}: {folder}")
        provenance = [(k, manifest[k]) for k in ("seed", "cases", "dr_group", "repeats", "initial_sha256")]
        provenance.append(("push_sha256", manifest.get("push_sha256")))
        for col, score in enumerate(rows):
            segments = cases()[0][score["case"]]
            duration = round(sum(row[0] for row in segments) / .02)
            failure = int(failures[col])
            end = duration if failure < 0 else min(duration, failure + 1)
            sat = np.abs(torques[:end, col][:, :, [3, 7]]) >= limits[[3, 7]] - 1e-6
            yield (score["case"], score["draw"]), score, requested[:end, col], applied[:end, col], sat.reshape(-1, 2), provenance


def validate_manifest(manifest, hz, policy_dt):
    if (manifest["checkpoint_sha256"] != ACTOR_SHA or manifest["seed"] != 84379
            or manifest.get("residual") is not None or manifest.get("fixed_action_sha256") is not None
            or manifest["dt_pd"] != .002
            or manifest["dt_physics"] != 1 / hz or policy_dt != .02):
        raise ValueError("Expected frozen Base-only 200K, seed 84379 and the declared clocks")


def compare(old_rows, new_rows):
    definitions, _suites = cases()
    differences, errors, saturation = [], {0: [], 2: []}, []
    size = 0
    for old, new in zip(old_rows, new_rows, strict=True):
        key, old_score, request, applied, old_sat, provenance = old
        new_key, new_score, new_request, new_applied, new_sat, new_provenance = new
        if key != new_key or provenance != new_provenance:
            raise ValueError(f"Unpaired rollout: {key}")
        common = min(len(applied), len(new_applied))
        np.testing.assert_allclose(request[:common], new_request[:common], atol=1e-6, rtol=0)
        np.testing.assert_allclose(applied[:common], new_applied[:common], atol=1e-6, rtol=0)
        if old_score["safety"] != new_score["safety"]:
            differences.append(dict(case=key[0], draw=key[1], coarse_safe=old_score["safety"],
                                    fine_safe=new_score["safety"]))
        cut = common * 10
        saturation.append([old_sat[:cut].sum(axis=0), new_sat[:cut].sum(axis=0)])
        size += cut
        for definition, a, b in zip(definitions[key[0]], old_score.get("segments", ()), new_score.get("segments", ())):
            duration, motion = definition[:2]
            if duration < 30 or not (a["complete"] and b["complete"]):
                continue
            for axis, target in zip((0, 2), motion, strict=True):
                if target:
                    errors[axis].append([a["steady_mae"][axis], b["steady_mae"][axis]])
    if not size:
        raise ValueError("No paired PD intervals")
    ratios = np.sum(saturation, axis=0) / size
    result = {"safety_differences": differences, "paired_pd_intervals": size,
              "wheel_saturation_pct": (ratios * 100).tolist(),
              "wheel_difference_pp": (np.abs(ratios[0] - ratios[1]) * 100).tolist()}
    passed = not differences and max(result["wheel_difference_pp"]) <= 2 + 1e-12
    for channel, axis in (("vx", 0), ("yaw", 2)):
        values = errors[axis]
        means = np.mean(values, axis=0).tolist() if values else None
        delta = abs(means[0] - means[1]) if means else None
        result[channel] = dict(segments=len(values), mae=means, difference=delta)
        if delta is not None:
            passed &= delta <= .005 + 1e-12
    return dict(pass_pair=bool(passed), **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("coarse_hz", type=int)
    parser.add_argument("fine_hz", type=int)
    parser.add_argument("report", type=Path)
    parser.add_argument("--development", action="store_true", help="Diagnostic only")
    parser.add_argument("--suite-only", choices=[f"{domain}/{suite}" for domain, suite in REQUIRED_SUITES],
                        action="append", help="Check a subset for rejection evidence")
    parser.add_argument("--prior-rejection", type=Path, help="Required when selecting 0.5 ms")
    args = parser.parse_args()
    pair = (args.coarse_hz, args.fine_hz)
    if pair not in PAIRS:
        parser.error("Use 1000/2000 or 2000/4000")
    if args.development and args.suite_only:
        parser.error("Choose development or a subset of production suites")
    full = not (args.development or args.suite_only)
    prior_sha = None
    if full and pair == PAIRS[1]:
        if not args.prior_rejection:
            parser.error("Pass the 1 ms rejection report before evaluating 0.5 ms for adoption")
        prior = read(args.prior_rejection)
        if (prior.get("rates_hz") != list(PAIRS[0]) or prior.get("actor_sha256") != ACTOR_SHA
                or prior.get("evidence_status") != "FAIL"
                or not any(key in {f"{d}/{s}" for d, s in REQUIRED_SUITES} and not row["pass_pair"]
                           for key, row in prior.get("results", {}).items())):
            parser.error("Prior report does not establish a 1 ms rejection in a required suite")
        prior_sha = hashlib.sha256(args.prior_rejection.read_bytes()).hexdigest()
    if args.development:
        evaluations = [(domain, "development") for domain in DOMAINS]
    elif args.suite_only:
        evaluations = [tuple(value.split("/")) for value in dict.fromkeys(args.suite_only)]
    else:
        evaluations = REQUIRED_SUITES
    results = {}
    for domain, suite in evaluations:
        if domain == "native":
            locations = [args.root / str(hz) / domain / suite for hz in pair]
            rows = [native_rows(path, hz, suite) for path, hz in zip(locations, pair, strict=True)]
        else:
            locations = [args.root / str(hz) / "sim2sim" / suite / domain for hz in pair]
            rows = [sim_rows(path, suite, hz) for path, hz in zip(locations, pair, strict=True)]
        results[f"{domain}/{suite}"] = compare(*rows)
    passed = all(row["pass_pair"] for row in results.values())
    if full:
        for domain in DOMAINS:
            for axis in ("vx", "yaw"):
                if not any(row[axis]["segments"] for key, row in results.items() if key.startswith(domain + "/")):
                    raise ValueError(f"No valid paired tracking samples for {domain}/{axis}")
    evidence = "FAIL" if not passed else "PASS" if full or args.development else "NOT_TESTED"
    report = dict(execution_domain="VALIDATION_SIM", evidence_status=evidence,
                  actor_sha256=ACTOR_SHA, rates_hz=pair, results=results,
                  selected_hz=args.coarse_hz if passed and full else None,
                  prior_rejection_sha256=prior_sha)
    with args.report.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
