"""Compare frozen B0 traces under the existing Native evaluation contract."""
import argparse
import json
from pathlib import Path

import numpy as np

# Preserve the original velocity and pose units. Compare both existing windows.
SIGNALS = ("vx", "vy", "wz", "roll", "pitch", "height")
WINDOWS = {"overall": (25, 3000), "steady": (2500, 3000)}
# Existing condition-level regression bounds in SI units.
PROTECTION = np.array([0.01, 0.01, 0.02, np.deg2rad(1), np.deg2rad(1), 0.005])
# Floors account for reporting resolution at zero local-repeat difference.
RESOLUTION = np.array([1e-4, 1e-4, 1e-4, np.deg2rad(0.01), np.deg2rad(0.01), 1e-4])


def read(folder):
    with np.load(folder / "rollout.npz") as trace:
        data = {key: trace[key] for key in ("names", "requested", "first_failure", "reason", "frames")}
    with np.load(folder / "draws.npz") as trace:
        data["draws"] = dict(trace)
    with np.load(folder / "actuation.npz") as trace:
        data["actuation"] = dict(trace)
    data["checkpoint"] = json.loads((folder / "manifest.json").read_text())["checkpoint_sha256"]
    return data


def contract(left, right):
    assert left["checkpoint"] == right["checkpoint"], "Policy SHA-256 differs"
    for key in ("names", "requested", "first_failure", "reason"):
        np.testing.assert_array_equal(left[key], right[key], err_msg=key)
    for key, value in left["draws"].items():
        other = right["draws"][key]
        if value.dtype.kind in "fc":
            np.testing.assert_allclose(value, other, rtol=1e-5, atol=1e-6, err_msg=key)
        else:
            np.testing.assert_array_equal(value, other, err_msg=key)


def mae(data):
    frames = data["frames"]
    assert frames.shape[0] == 3000, "Expected a complete 60-second nominal trace"
    assert (data["first_failure"] < 0).all(), "Nominal rollout ended early"
    error = frames[:, :, 6:12] - frames[:, :, :6]
    error[:, :, 3:5] = (error[:, :, 3:5] + np.pi) % (2 * np.pi) - np.pi
    return np.stack([np.abs(error[i:j]).mean(axis=0) for i, j in WINDOWS.values()])


def compare(reference, repeat, candidate):
    contract(reference, repeat)
    contract(reference, candidate)
    base = mae(reference)
    repeat_delta = np.abs(mae(repeat) - base)
    tolerance = np.minimum(PROTECTION, np.maximum(RESOLUTION, 3 * repeat_delta))
    difference = mae(candidate) - base
    rows = []
    for w, window in enumerate(WINDOWS):
        for c, name in enumerate(reference["names"]):
            for s, signal in enumerate(SIGNALS):
                delta, band = float(difference[w, c, s]), float(tolerance[w, c, s])
                rows.append(dict(case=str(name), window=window, signal=signal, delta=delta,
                                 tolerance=band, pass_check=abs(delta) <= band))
    for dataset in (repeat, candidate):
        np.testing.assert_array_equal(reference["actuation"]["joint_names"], dataset["actuation"]["joint_names"])
    def safety(data):
        arrays = data["actuation"]
        positions = data["frames"][:, :, 13:15]
        drift = np.linalg.norm(positions - positions[:1], axis=-1).max(axis=0)
        torque = np.sqrt(np.square(arrays["torque"]).mean(axis=(0, 2)))
        saturation = arrays["saturated"].mean(axis=(0, 2))
        return np.stack((drift, torque, saturation), axis=-1)

    safe_base = safety(reference)
    safe_delta = safety(candidate) - safe_base
    bound = np.column_stack((np.full(len(safe_base), 0.02), 0.10 * safe_base[:, 1],
                             np.full(len(safe_base), 0.005)))
    safe_repeat_delta = np.abs(safety(repeat) - safe_base)
    safe_band = np.minimum(bound, np.maximum([1e-4, 1e-3, 1e-4], 3 * safe_repeat_delta))
    for c, name in enumerate(reference["names"]):
        for i, metric in enumerate(("trajectory_extent", "torque_rms", "saturation_rate")):
            delta, band = float(safe_delta[c, i]), float(safe_band[c, i])
            rows.append(dict(case=str(name), window="overall", signal=metric,
                             delta=delta, tolerance=band, pass_check=abs(delta) <= band))
    for field in ("base", "knee"):
        mask = reference["actuation"][field] > 0
        repeat_mask = repeat["actuation"][field] > 0
        candidate_mask = candidate["actuation"][field] > 0
        for c, name in enumerate(reference["names"]):
            delta = int(np.count_nonzero(mask[:, c] != candidate_mask[:, c]))
            band = int(np.count_nonzero(mask[:, c] != repeat_mask[:, c]))
            rows.append(dict(case=str(name), window="overall", signal=f"{field}_contact_ticks",
                             delta=delta, tolerance=band, pass_check=delta <= band))
    reference_stable = bool((repeat_delta <= PROTECTION).all() and (safe_repeat_delta <= bound).all())
    candidate_in_band = all(row["pass_check"] for row in rows)
    return {"cases": len(reference["names"]), "comparison": rows,
            "reference_pair_within_protection": reference_stable,
            "candidate_in_band": candidate_in_band,
            "pass": reference_stable and candidate_in_band}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "repeat", "candidate", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = compare(read(args.reference), read(args.repeat), read(args.candidate))
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
    print(f"{report['cases']} cases, {sum(not row['pass_check'] for row in report['comparison'])} differences outside tolerance")
    print("Local repeat within protection:", report["reference_pair_within_protection"])
    raise SystemExit(0 if report["pass"] else 1)
