"""VALIDATION_SIM: evaluate the frozen 200K Base at either PD/physics rate."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from unittest.mock import patch

import evaluate_history_policy as history


REFERENCE = Path("docs/exp/2026-12-02/history_velocity_progress_ablation_200k")
CHECKPOINT = REFERENCE / "model_200000"
NATIVE_CHECKPOINT = (Path("test/history_work/velocity-progress-ablation-v1/tita_gluon_wbc_heading")
                     / "mj_lab/logs/flash_sac/tita_mjlab_211128_408919/model_200000")
ACTOR_HASH = "7b7e9bdfbe75d48b98e08d2516e913f2d6a2d9df828a64c59af45c6f158d6de3"
INITIAL = REFERENCE / "sim2sim/sim1/forward_nominal/initial.npz"
SEED = 84379


def sim_case(job):
    output, name, solver, rate, physics, baseline_prepare = job
    write_json = history.control.output_json
    sim_run = history.control.sim_run

    def write_effective_config(path, value):
        if path == output / "config.json":
            value["control"].update(sim_timestep=1 / rate, decimation=rate // 50)
        write_json(path, value)

    def run_separate_clocks(*args, **kwargs):
        return sim_run(*args, **kwargs, clocks=(50, rate, physics))

    if physics == rate and not baseline_prepare:
        override = patch.object(history.control, "output_json", write_effective_config)
    else:
        override = patch.object(history.control, "sim_run", run_separate_clocks)
    with override:
        history.sim2sim((output, CHECKPOINT.resolve(), name, solver, SEED, INITIAL))


def native_suite(output, names, rate, combined):
    import torch
    import mj_lab.flash_sac as flash_sac

    make_native_env = flash_sac.make_native_env
    for filename in ("actor.pt", "ddt.json", "env.pkl"):
        if history.control.sha256(NATIVE_CHECKPOINT / filename) != history.control.sha256(CHECKPOINT / filename):
            raise ValueError(f"Native checkpoint differs from the playback bundle for {filename}")

    def make_with_rate(cfg, **kwargs):
        cfg.sim.mujoco.timestep = 1 / rate
        cfg.decimation = rate // 50
        if combined and rate == 500:
            for motor in cfg.scene.entities["robot"].articulation.actuators:
                motor.delay_max_lag = 10
            event = cfg.events["randomize_motors"]
            randomize_motors = event.func

            def randomize_with_matched_lag(env, env_ids):
                randomize_motors(env, env_ids)
                buffers = {motor._delay_buffer for motor in env.scene["robot"].actuators}
                for buffer in buffers - {None}:
                    # Match the same 0/5/10/15/20 ms draws on the 2 ms grid.
                    lags = (buffer.current_lags[env_ids] * 5 + 1) // 2
                    buffer.set_lags(lags, env_ids)

            event.func = randomize_with_matched_lag
        return make_native_env(cfg, **kwargs)

    with torch.inference_mode(), patch.object(flash_sac, "make_native_env", make_with_rate):
        history.native(output, NATIVE_CHECKPOINT.resolve(), names, INITIAL, SEED,
                       "combined" if combined else None, 64 if combined else 1)

    manifest = output / "manifest.json"
    value = json.loads(manifest.read_text())
    assert value["dt"] == .02
    value.update(dt_physics=1 / rate, dt_pd=1 / rate, initial_sha256=history.control.sha256(INITIAL),
                 reference_delay_ms=([0, 5, 10, 15, 20] if rate == 200 else [0, 6, 10, 16, 20])
                 if combined else [0])
    history.control.output_json(manifest, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("native", "sim2sim"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--rate", type=int, choices=(200, 500), required=True)
    parser.add_argument("--suite", choices=("development", "representative", "edge", "combined"), required=True)
    parser.add_argument("--physics-rate", type=int, choices=(1000,))
    parser.add_argument("--baseline-prepare", action="store_true")
    parser.add_argument("--case", action="append")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.suite == "combined" and args.backend != "native":
        parser.error("Combined domain randomization uses the Native backend")
    if (args.physics_rate or args.baseline_prepare) and args.backend != "sim2sim":
        parser.error("Clock diagnostics use the Sim2Sim backend")

    _, bundle = history.control.verify_bundle(CHECKPOINT)
    if bundle["checkpoint_sha256"] != ACTOR_HASH:
        raise ValueError("Expected the frozen no-progress 200K Actor")
    _, suites = history.cases()
    combined = args.suite == "combined"
    if combined:
        reference = json.loads((REFERENCE / "combined_dr/manifest.json").read_text())
        names = list(dict.fromkeys(reference["cases"]))
    else:
        names = suites[args.suite]
    if args.case:
        if not set(args.case) <= set(names):
            parser.error("Requested case is outside the selected suite")
        names = args.case
    if args.backend == "native":
        native_suite(args.output, names, args.rate, combined)
    else:
        jobs = [(args.output / domain / case, case, solver, args.rate, args.physics_rate or args.rate,
                 args.baseline_prepare)
                for domain, solver in (("sim1", "impratio=1"), ("sim100", "baseline")) for case in names]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(sim_case, jobs))


if __name__ == "__main__":
    main()
