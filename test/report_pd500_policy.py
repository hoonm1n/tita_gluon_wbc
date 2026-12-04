"""VALIDATION_SIM: final Base-only scores and control metrics for the PD500 groups."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_history_policy import cases
from score_history_policy import wrap

CORE = ("forward_nominal", "reverse_nominal", "turn_left", "right_nominal", "stop",
        "stop_long_300", "forward_stop", "reverse_stop", "pose_step_stop", "pose_step_drive")


def read(path):
    return json.loads(path.read_text())


def peak_hz(data, frequency):
    if len(data) < 3:
        return None
    values = np.abs(np.fft.rfft((data - data.mean(axis=0)) * np.hanning(len(data))[:, None], axis=0))
    bins = np.argmax(values[1:], axis=0) + 1
    return np.where(values[1:].max(axis=0) > 0, bins * frequency / len(data), 0).tolist()


def rms_change(data):
    return np.sqrt(np.mean(np.diff(data, axis=0) ** 2, axis=0)).tolist() if len(data) > 1 else None


def control_metrics(score, action, torque, saturated, truth, applied, heading):
    if not (len(action) and len(torque)):
        return score
    saturation_runs = []
    for channel in saturated.T:
        edges = np.flatnonzero(np.diff(np.r_[False, channel, False]))
        saturation_runs.append(float(np.max(edges[1::2] - edges[::2], initial=0) * .002))
    errors = truth - applied
    errors[:, 3:5] = wrap(errors[:, 3:5])
    transition_iae = []
    for segment in score.get("segments", ()):
        if not segment["complete"]:
            break
        start = round(segment["start_s"] * 50)
        transition_iae.append((.02 * abs(errors[start:start + 100]).sum(axis=0)).tolist())
    inclination = np.arccos((np.cos(truth[:, 3]) * np.cos(truth[:, 4])).clip(-1., 1.))
    return {
        **score,
        "transition_iae_first_2s": transition_iae,
        "peak_tilt_rad": float(inclination.max()),
        "exceeded_hardware_fall_tilt": bool((inclination > .65).any()),
        "saturation_fraction": saturated.mean(axis=0).tolist(),
        "max_contiguous_saturation_s": saturation_runs,
        "action_delta_rms": rms_change(action),
        "torque_delta_rms_nm": rms_change(torque),
        "action_peak_hz": peak_hz(action, 50),
        "torque_peak_hz": peak_hz(torque, 500),
        "max_unwrapped_heading_deg": float(np.rad2deg(np.max(np.abs(np.unwrap(heading) - heading[0])))),
    }


def validate(manifest, physics_hz, policy_period):
    if (manifest["seed"] != 84379 or manifest.get("residual") is not None
            or manifest["dt_physics"] != 1 / physics_hz or manifest["dt_pd"] != .002
            or policy_period != .02):
        raise ValueError("Unexpected seed, disturbance controller or periods")


def scores(root, domain, suite, physics_hz):
    definitions, suites = cases()
    if domain == "native":
        path = root / domain / suite
        manifest = read(path / "manifest.json")
        validate(manifest, physics_hz, manifest["dt"])
        summary = read(path / "absolute_scores.json")
        with np.load(path / "rollout.npz") as trace, np.load(path / "control.npz") as control:
            actions, torques, limits = control["action"], control["torque"], control["limits"]
            actual, applied, failures = trace["actual"], trace["applied"], trace["first_failure"]
            for index, score in enumerate(summary):
                ticks = round(sum(s[0] for s in definitions[score["case"]]) / .02)
                failure = int(failures[index])
                end = ticks if failure < 0 else min(ticks, failure + 1)
                torque = torques[:end, index].reshape(-1, 8)
                yield control_metrics(score, actions[:end, index], torque,
                                      abs(torque) >= limits - 1e-6,
                                      actual[:end, index, :6], applied[:end, index], actual[:end, index, 8])
    else:
        for case in suites[suite]:
            path = root / "sim2sim" / suite / domain / case
            manifest = read(path / "manifest.json")
            validate(manifest, physics_hz, manifest["dt_policy"])
            score = dict(case=case, draw=0, **read(path / "absolute_scores.json"))
            with np.load(path / "policy.npz") as policy, np.load(path / "physics.npz") as physics:
                yield control_metrics(score, policy["normalized_action"], physics["ctrl"],
                                      abs(physics["pd"]) >= np.asarray(manifest["torque_limit"]) - 1e-6,
                                      policy["body_gt"][:, [0, 1, 5, 6, 7, 9]], policy["command_applied"],
                                      policy["body_gt"][:, 8])


def summary(rows, definitions):
    safe = sum(row["safety"] for row in rows)
    moving = count_motion = 0
    for row in rows:
        moving_indices = [i for i, segment in enumerate(definitions[row["case"]]) if any(segment[1])]
        if not moving_indices:
            continue
        count_motion += 1
        segments = row.get("segments", ())
        moving += row["safety"] and all(i < len(segments) and segments[i]["pass_minimum"] for i in moving_indices)
    return dict(safe=safe, total=len(rows), moving_minimum=moving, moving_total=count_motion,
                exceeded_hardware_fall_tilt=sum(row.get("exceeded_hardware_fall_tilt", False) for row in rows))


def evaluate(candidate, reference, hz):
    definitions, _ = cases()
    out = {}
    success = True
    for domain in ("native", "sim1", "sim100"):
        for suite in ("representative", "edge", "combined"):
            if domain != "native" and suite == "combined":
                continue
            rows = list(scores(candidate, domain, suite, hz))
            frozen = list(scores(reference, domain, suite, hz))
            if [(r["case"], r["draw"]) for r in rows] != [(r["case"], r["draw"]) for r in frozen]:
                raise ValueError(f"Unmatched final evaluation {domain}/{suite}")
            actual, baseline = summary(rows, definitions), summary(frozen, definitions)
            if suite == "representative":
                score_by_case = {row["case"]: row for row in rows}
                misses = [case for case in CORE if not score_by_case[case]["pass_minimum"]]
                passed = actual["safe"] == actual["total"] and not misses
            else:
                misses = []
                passed = all(actual[key] >= baseline[key] for key in ("safe", "moving_minimum"))
            success &= passed
            out[f"{domain}/{suite}"] = dict(pass_policy=passed, core_misses=misses,
                                            candidate=actual, frozen_200k=baseline, cases=rows)
    return dict(evidence_status="PASS" if success else "FAIL",
                execution_domain="VALIDATION_SIM", physics_hz=hz, results=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("frozen_reference", type=Path)
    parser.add_argument("timestep_report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    hz = read(args.timestep_report).get("selected_hz")
    if hz not in (1000, 2000):
        parser.error("A passing timestep decision is required")
    report = evaluate(args.candidate, args.frozen_reference, hz)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return 0 if report["evidence_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
