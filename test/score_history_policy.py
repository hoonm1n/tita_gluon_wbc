"""VALIDATION_SIM: absolute representative RC metrics from TITA policy traces."""

import argparse
import csv
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


MIN_MAE = np.array([.10, .08, .12, math.radians(3), math.radians(3), .020])
MIN_RMSE = MIN_MAE * 1.5
TARGET_MAE = MIN_MAE * .5
TARGET_RMSE = MIN_MAE * .75
TARGET_RMSE[:3] = (.08, .06, .09)
ROBOT_XML = Path(__file__).resolve().parents[1] / "sim2sim/robot/tita/mujoco_corrected/robot.xml"


def joint_limits(names):
    joints = {joint.attrib.get("name"): joint.attrib.get("range")
              for joint in ET.parse(ROBOT_XML).iter("joint")}
    return np.asarray([list(map(float, joints[name].split())) for name in names])


def wrap(error):
    return np.arctan2(np.sin(error), np.cos(error))


def first_run(mask, ticks):
    if len(mask) < ticks:
        return None
    windows = np.convolve(mask, np.ones(ticks, dtype=int), mode="valid")
    spots = np.flatnonzero(windows == ticks)
    return int(spots[0]) if len(spots) else None


def score(applied, requested, truth, xy, yaw, segments, dt, safety, initial_xy=None):
    """Each row is one completed action interval. Axis order is vx,vy,wz,roll,pitch,h."""
    if not (len(applied) == len(requested) == len(truth) == len(xy) == len(yaw)):
        raise ValueError("Mismatched policy timelines")
    if applied.shape[1:] != (6,) or requested.shape != truth.shape or truth.shape != applied.shape:
        raise ValueError("Expected six command/actual axes")
    if not all(np.isfinite(x).all() for x in (applied, requested, truth, xy, yaw)):
        return {"safety": False, "pass_minimum": False, "reason": "non-finite trace"}
    error = truth - applied
    error[:, 3:5] = wrap(error[:, 3:5])
    speed = np.linalg.norm(truth[:, :2], axis=1)
    rows, start = [], 0
    for seconds, motion, _, _ in segments:
        end = start + round(seconds / dt)
        if end > len(error):
            rows.append({"complete": False, "pass_minimum": False, "pass_target": False, "start_s": start * dt})
            break
        valid = error[max(start, end - round(10 / dt)):end]
        mae = np.abs(valid).mean(0)
        rmse = np.sqrt((valid ** 2).mean(0))
        row = dict(complete=True, start_s=start*dt, steady_mae=mae.tolist(), steady_rmse=rmse.tolist(),
                   bias=valid.mean(0).tolist(), p95_abs=np.quantile(np.abs(valid), .95, axis=0).tolist())
        minimum = bool((mae <= MIN_MAE).all() and (rmse <= MIN_RMSE).all())
        target = bool((mae <= TARGET_MAE).all() and (rmse <= TARGET_RMSE).all())
        if motion[0] == 0. and motion[1] != 0.:
            tail = max(start, end - round(10 / dt))
            row["rotation_residual_m_s"] = float(speed[tail:end].mean())
            row["rotation_center_m"] = float(np.linalg.norm(xy[tail:end] - xy[tail], axis=1).max())
            minimum &= row["rotation_residual_m_s"] <= .05 and row["rotation_center_m"] <= .15
            target &= row["rotation_residual_m_s"] <= .025 and row["rotation_center_m"] <= .075
        moving_before = start and np.any(requested[start - 1, :3] != 0.)
        if moving_before and tuple(motion) == (0, 0):
            found = first_run((speed[start:end] < .10) & (np.abs(truth[start:end, 2]) < .15),
                              round(.20 / dt))
            previous_vx = float(requested[start - 1, 0])
            if found is None:
                minimum = target = False
            else:
                settled = start + found + round(.20 / dt) - 1
                base = max(0, start - 1)
                delay = (settled - start + 1) * dt
                distance = float(np.linalg.norm(np.diff(xy[base:settled + 1], axis=0), axis=1).sum())
                row.update(braking_s=delay, braking_m=distance)
                minimum &= delay <= 1.5
                target &= delay <= 1.0
                if np.isclose(abs(previous_vx), .8):
                    minimum &= distance <= .45
                    target &= distance <= .30
                stop = slice(settled, min(end, settled + round(20 / dt) + 1))
                drift = float(np.linalg.norm(xy[stop] - xy[settled], axis=1).max())
                heading = float(np.abs(wrap(yaw[stop] - yaw[settled])).max())
                row.update(stop_drift_m=drift, stop_heading_rad=heading,
                           stop_window_s=(stop.stop - stop.start - 1) * dt,
                           displacement_since_request_m=float(np.linalg.norm(xy[start:end] - xy[base], axis=1).max()))
                minimum &= drift <= .05 and heading <= math.radians(3)
                target &= drift <= .02 and heading <= math.radians(1.5)
        if not start and tuple(motion) == (0, 0) and seconds >= 20:
            drift = float(np.linalg.norm(xy[start:end] - (xy[start] if initial_xy is None else initial_xy),
                                         axis=1).max())
            heading = float(np.abs(wrap(yaw[start:end] - yaw[start])).max())
            row.update(stop_drift_m=drift, stop_heading_rad=heading)
            minimum &= drift <= (.15 if seconds >= 300 else .05) and heading <= math.radians(6 if seconds >= 300 else 3)
            target &= drift <= (.075 if seconds >= 300 else .02) and heading <= math.radians(3 if seconds >= 300 else 1.5)
        row.update(pass_minimum=bool(minimum), pass_target=bool(target))
        rows.append(row)
        previous_pose = requested[start - 1, 3:] if start else np.array([0., 0., .335])
        goal_pose = requested[end - 1, 3:]
        pose_settle = {}
        for axis in np.flatnonzero(np.abs(goal_pose - previous_pose) > 1e-5):
            channel = 3 + axis
            arrived = np.flatnonzero(np.abs(applied[start:end, channel] - goal_pose[axis]) <= 1e-4)
            if len(arrived):
                reached = start + int(arrived[0])
                found = first_run(np.abs(error[reached:end, channel]) <= MIN_MAE[channel], round(.50/dt))
                pose_settle[str(axis)] = None if found is None else found * dt
            else:
                pose_settle[str(axis)] = None
        if pose_settle:
            row["pose_settling_s"] = pose_settle
            row["pass_minimum"] &= all(t is not None and t <= 1.5 for t in pose_settle.values())
            row["pass_target"] &= all(t is not None and t <= 1.0 for t in pose_settle.values())
        if end - start >= round(1.5/dt) and tuple(motion) != (0, 0):
            step = requested[start, :3] - (requested[start - 1, :3] if start else 0.)
            settled_at = []
            overshoot = []
            for axis in np.flatnonzero(np.abs(step) >= .10):
                found = first_run(np.abs(error[start:end, axis]) <= MIN_MAE[axis], round(.50 / dt))
                if found is None:
                    row["pass_minimum"] = row["pass_target"] = False
                else:
                    settled_at.append(found * dt)
                    row["pass_minimum"] &= found * dt <= 1.5
                    row["pass_target"] &= found * dt <= 1.0
                ratio = float(np.maximum(0., np.sign(step[axis]) * error[start:end, axis]).max() / abs(step[axis]))
                overshoot.append(ratio)
                row["pass_minimum"] &= ratio <= .20
                row["pass_target"] &= ratio <= .10
            row.update(step_settling_s=settled_at, step_overshoot_ratio=overshoot)
        start = end
    return {"safety": bool(safety), "segments": rows, "pass_minimum": bool(safety and all(r["pass_minimum"] for r in rows)),
            "pass_target": bool(safety and all(r["pass_target"] for r in rows))}


def score_sim2sim(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    with np.load(folder / "policy.npz") as p, np.load(folder / "physics.npz") as sub, np.load(folder / "initial.npz") as initial, (
            folder / "events.csv").open() as stream:
        if "body_gt" not in p:
            return {"safety": False, "pass_minimum": False, "pass_target": False, "reason": "no policy samples"}
        truth = p["body_gt"]
        safe = not list(csv.DictReader(stream)) and len(truth) > 0
        if not manifest.get("compact_trace"):
            safe &= not np.any(sub["nonwheel_load"][:, :2] > 1.)
            safe &= not np.any(np.abs(sub["postclip"]) > np.asarray(manifest["torque_limit"]) + 1e-5)
            q = sub["qpos_post"][:, 7:15]
            bounds = joint_limits(manifest["joints"])
            safe &= bool((q >= bounds[:, 0] - 1e-4).all() and (q <= bounds[:, 1] + 1e-4).all())
        return score(p["command_applied"], p["requested"], truth[:, [0, 1, 5, 6, 7, 9]],
                     p["qpos"][:, :2], truth[:, 8], manifest["segments"], manifest["dt_policy"],
                     safe, initial["qpos"][:2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollout", type=Path)
    args = parser.parse_args()
    print(json.dumps(score_sim2sim(args.rollout), indent=2, allow_nan=False))
