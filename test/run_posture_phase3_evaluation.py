"""VALIDATION_SIM. Evaluate registered Phase 3 checkpoints in their existing runtimes."""
import argparse
import json
import os
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
ENTRY = HERE / "evaluate_posture_phase3.py"
TORCH = Path.home() / "venvs/tita_mjlab/bin/python"
SIM = Path.home() / "venvs/tita_wbc_jazzy/bin/python"


def run(command, log, environment):
    with log.open("w") as stream:
        print(f"[VALIDATION_SIM] {command}", file=stream, flush=True)
        subprocess.run(list(map(str, command)), check=True, stdout=stream, stderr=subprocess.STDOUT, env=environment)


def evaluate(root, arm, *, native_only, sim_only):
    environment = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1",
                       ROS_LOG_DIR=str(root / "ros_logs"))
    mode = "vx" if arm.startswith("V") else "zero"
    run_name = "posture_followup_" + arm
    args = [p for p in root.parent.glob("tita_mjlab_*_args.json")
            if json.loads(p.read_text())["run_name"] == run_name]
    result = [json.loads(p.read_text()) for a in args
              if (p := a.with_name(a.name.replace("_args.json", "_result.json"))).exists()]
    successful = [r for r in result if r["evidence_status"] == "PASS"]
    assert len(successful) == 1, result
    record = successful[0]
    models = Path(record["checkpoint"]).parent
    (root / "train" / arm / "run_result.json").write_text(json.dumps(record, indent=2) + "\n")
    for step in (5000, 10000, 1000, 2500):
        out = root / ("eval" if step >= 5000 else "early_eval") / f"{arm}_{step}"
        out.mkdir(parents=True, exist_ok=True)
        checkpoint = models / f"model_{step}"
        if not native_only:
            bundle = checkpoint / "sim2sim/actor/manifest.json"
            if not bundle.exists():
                run([TORCH, ENTRY, "export", checkpoint], out/"export.log", environment)
            command = [SIM, ENTRY, "sim", out, "--checkpoint", checkpoint, "--mode", mode]
            if step < 5000:
                command.append("--diagnostic")
            run(command, out/"sim.log", environment)
            if mode == "vx" and step == 10000:
                masked = root / "masked" / f"{arm}_{step}"
                masked.mkdir(parents=True, exist_ok=True)
                run([SIM, ENTRY, "sim", masked, "--checkpoint", checkpoint, "--mode", "masked",
                     "--diagnostic"], masked/"sim.log", environment)
        if step >= 5000 and not sim_only:
            if not (out/"native/manifest.json").exists():
                run([TORCH, ENTRY, "native", out/"native", "--checkpoint", checkpoint, "--mode", mode],
                    out/"native.log", environment)
            if mode == "vx" and step == 10000:
                masked = root / "masked" / f"{arm}_{step}"
                masked.mkdir(parents=True, exist_ok=True)
                if not (masked/"native/manifest.json").exists():
                    run([TORCH, ENTRY, "native", masked/"native", "--checkpoint", checkpoint, "--mode", "masked"],
                        masked/"native.log", environment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("arm", nargs="+")
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--native-only", action="store_true")
    flags.add_argument("--sim-only", action="store_true")
    args = parser.parse_args()
    for arm in args.arm:
        evaluate(args.root.resolve(), arm, native_only=args.native_only, sim_only=args.sim_only)


if __name__ == "__main__":
    main()
