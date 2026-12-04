"""TRAINING_SIM: train TITA with mjlab physics and the existing FlashSAC learner."""

from collections import deque
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime
import json
import math
from pathlib import Path
import pickle
import random
import resource
import signal
import time
from uuid import uuid4

from mj_lab.flash_sac import TitaFlashSACEnv, make_native_env, runtime
from mj_lab.checkpoint import save_checkpoint
from mj_lab.robots.tita.common.robot_cfg import REPO_ROOT
from mj_lab.robots.tita.flat_env_cfg import TitaFlatEnvCfg
from mj_lab.robots.tita.roll_pitch_height.flat_env_roll_pitch_height_cfg import TitaFlatRollPitchHeightEnvCfg
from mj_lab.robots.tita.roll_pitch_height.history_env import TitaHistoryEnvCfg, TitaHistoryEstimatorEnvCfg
from mj_lab.robots.tita.roll_pitch_height.history_velocity_progress_env import (
    SCHEMA as VELOCITY_PROGRESS_SCHEMA, TASK as VELOCITY_PROGRESS_TASK, TitaHistoryVelocityProgressEnvCfg,
)
from mj_lab.robots.tita.roll_pitch_height import history_pd500_env as pd500
from mj_lab.robots.tita.sit_stand.sit_stand_env_cfg import TitaSitStandEnvCfg
from mj_lab.robots.tita.sit_stand.height_only_env_cfg import TitaHeightOnlyEnvCfg
from mj_lab.robots.tita.walk.walk_env_cfg import TitaWalkEnvCfg
from mj_lab.robots.tita.walk.inline_env_cfg import TitaInlineEnvCfg
from mj_lab.robots.tita.stand_one_leg.stand_one_leg_env_cfg import TitaStandOneLegEnvCfg
from mj_lab.robots.tita.stand_one_leg.stand_one_leg_reference_env_cfg import (
    TitaStandOneLegReferenceEnvCfg, TitaStandOneLegRightReferenceEnvCfg,
)
from mj_lab.robots.tita.stand_one_leg.stand_one_leg_anchor_env_cfg import (
    TitaStandOneLegAnchorEnvCfg, TitaStandOneLegRightAnchorEnvCfg,
)
from mj_lab.robots.tita.stand_one_leg.support_command_env_cfg import TitaSupportCommandEnvCfg, TitaSupportVelocityEnvCfg
from train import build_parser  # Shared CLI/defaults; importing does not start Isaac.


def main():
    parser = build_parser()
    parser.description = __doc__
    parser.set_defaults(task="inline")
    parser.add_argument('--standing-height-only', action='store_true',
                        help='Fresh sit_stand run: keep 0.25–0.5 m goals and base/knee contact termination throughout')
    parser.add_argument('--speed-ablation', choices=('A', 'B', 'C', 'D'),
                        help='Warm-start the flat pose task with control, command mix, precise reward, or both')
    parser.add_argument("--recovery-every", type=int, default=25000,
                        help="Save full replay and RNG at this interval for history tasks")
    parser.add_argument("--experiment-lineage", help="New velocity-progress run identity, reused on recovery")
    parser.add_argument("--physics-hz", type=int, choices=pd500.PHYSICS_HZ)
    parser.add_argument("--reward-group", choices=("progress", "no_progress"))
    args = parser.parse_args()
    pd500_task = args.task == pd500.TASK
    if pd500_task and not args.resume and (not args.physics_hz or not args.reward_group):
        parser.error("Scratch PD500 requires --physics-hz and --reward-group")
    if not pd500_task and (args.physics_hz or args.reward_group):
        parser.error("--physics-hz and --reward-group are specific to the PD500 task")
    if pd500_task and args.steps > pd500.MAIN_STEPS:
        parser.error("PD500 experiment ends at 200000 steps")
    progress_task = args.task in (VELOCITY_PROGRESS_TASK, pd500.TASK)
    if progress_task and not args.experiment_lineage:
        parser.error("This task requires --experiment-lineage for checkpoint recovery")
    if args.speed_ablation and (args.task != 'flat_roll_pitch_height' or not args.warm_start):
        parser.error('--speed-ablation requires --task flat_roll_pitch_height and --warm_start')
    tasks = {"flat": TitaFlatEnvCfg, "flat_roll_pitch_height": TitaFlatRollPitchHeightEnvCfg,
             "sit_stand": TitaSitStandEnvCfg, "height_only": TitaHeightOnlyEnvCfg,
             "walk": TitaWalkEnvCfg, "inline": TitaInlineEnvCfg,
             "stand_one_leg": TitaStandOneLegEnvCfg,
             "stand_one_leg_reference": TitaStandOneLegReferenceEnvCfg,
             "stand_one_leg_reference_right": TitaStandOneLegRightReferenceEnvCfg,
             "stand_one_leg_anchor_left": TitaStandOneLegAnchorEnvCfg,
             "stand_one_leg_anchor_right": TitaStandOneLegRightAnchorEnvCfg,
             "support_command": TitaSupportCommandEnvCfg, "support_velocity": TitaSupportVelocityEnvCfg,
             "flat_history": TitaHistoryEnvCfg, "flat_history_estimator": TitaHistoryEstimatorEnvCfg,
             VELOCITY_PROGRESS_TASK: TitaHistoryVelocityProgressEnvCfg,
             pd500.TASK: pd500.HistoryPd500EnvCfg}
    if args.task not in tasks:
        parser.error("--task must be " + ", ".join(tasks))
    if not args.headless:
        parser.error("Use headless training and mj_lab.scripts.play --video for preview")
    if args.standing_height_only and (args.task != 'sit_stand' or args.resume or args.warm_start):
        parser.error('--standing-height-only requires --task sit_stand and a fresh run')
    history_task = issubclass(tasks[args.task], TitaHistoryEnvCfg)
    if history_task and args.warm_start:
        parser.error("History tasks require fresh training or continuation of the same run")
    if args.recovery_every < 1:
        parser.error("--recovery-every must be positive")
    runtime.validate_training_args(args)
    runtime.setup_imports(args.compile)
    import numpy as np
    import torch
    from flash_rl.agents.flashSAC.agent import FlashSACConfig
    from video_logging import CheckpointVideoLogger

    source, metadata = runtime.read_checkpoint(args.resume or args.warm_start) if args.resume or args.warm_start else (None, None)
    if args.resume and (metadata.get("backend") != "mjlab" or metadata["task"] != args.task):
        parser.error("--resume requires a mjlab checkpoint of the selected task; use --warm_start for compatible weights")
    if pd500_task and not float(args.updates_per_step).is_integer():
        parser.error("PD500 requires a whole number of learner updates per vector step")
    if args.resume and history_task:
        if (not metadata.get("replay_saved") or not (source / "recovery.pt").is_file()
                or runtime.sha256(source / "recovery.pt") != metadata.get("recovery_sha256")):
            parser.error("History task resume requires a verified recovery checkpoint")
        saved = metadata["agent"]
        if (args.seed, args.buffer_size, args.min_buffer, args.batch_size) != (
                saved["seed"], saved["buffer_max_length"], saved["buffer_min_length"], saved["sample_batch_size"]):
            parser.error("Resume requires the saved seed and replay settings")
        if pd500_task and (args.n_step != saved["n_step"]
                or pd500.expected_updates(pd500.MAIN_STEPS, args.num_envs, args.min_buffer,
                                          args.n_step, int(args.updates_per_step))
                != saved.get("learning_rate_update_budget")):
            parser.error("PD500 recovery requires the saved batch, timestep and learner update budget")
    if progress_task and args.resume:
        if (metadata.get("observation_schema") != VELOCITY_PROGRESS_SCHEMA
                or metadata.get("experiment_lineage") != args.experiment_lineage
                or not metadata.get("experiment_run_id")
                or runtime.sha256(source / "replay_buffer.pt") != metadata.get("replay_sha256")):
            parser.error("Expected a recovery checkpoint of the same experiment lineage")
    start_step = metadata["step"] if args.resume else 0
    if args.steps <= start_step:
        parser.error("--steps must exceed the checkpoint step")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    now = datetime.now()
    run_id = now.strftime("tita_mjlab_%H%M%S_%f")
    evidence = REPO_ROOT / "docs/exp" / now.strftime("%Y-%m-%d")
    evidence.mkdir(parents=True, exist_ok=True)
    output = REPO_ROOT / "mj_lab/logs/flash_sac" / run_id
    output.mkdir(parents=True)
    runtime.write_json(evidence / f"{run_id}_args.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    if args.resume:
        with (source / "env.pkl").open("rb") as stream:
            cfg = pickle.load(stream)
        cfg.scene.num_envs = args.num_envs
        if pd500_task and ((args.physics_hz and args.physics_hz != round(1 / cfg.sim.mujoco.timestep))
                           or (args.reward_group and args.reward_group != cfg.reward_group)):
            parser.error("Recovery must keep the saved physics and reward group")
    elif pd500_task:
        cfg = pd500.HistoryPd500EnvCfg(args.num_envs, physics_hz=args.physics_hz, reward=args.reward_group)
    else:
        cfg = tasks[args.task](args.num_envs)
        if args.standing_height_only:
            cfg.curriculum_transition_step = None
    if args.speed_ablation in ('B', 'D'):
        cfg.commands["base_velocity"].speed_tracking_mix = True
    if args.speed_ablation in ('C', 'D'):
        cfg.rewards["track_lin_vel_xy_exp_3"].weight = 1.0
    if progress_task:
        if args.resume and (cfg.experiment_lineage != args.experiment_lineage
                            or cfg.experiment_run_id != metadata["experiment_run_id"]):
            parser.error("Recovery config and metadata lineage differ")
        cfg.experiment_lineage = args.experiment_lineage
        cfg.experiment_run_id = metadata["experiment_run_id"] if args.resume else uuid4().hex
    cfg.seed = args.seed
    # Old sit_stand checkpoints lack this schedule and retain their saved MDP.
    curriculum = cfg.set_training_step if "curriculum_transition_step" in vars(cfg) else None
    if curriculum:
        curriculum(start_step)
    resources = ExitStack()
    step, updates, last_saved = start_step, 0, -1
    checkpoint, checkpoint_hash = None, "N/A"
    status, detail = "BLOCKED", "Initialization incomplete"
    run = videos = writer = env = None
    try:
        raw = make_native_env(cfg, device=args.device)
        resources.callback(raw.close)
        action_mapping = runtime.action_mapping_kwargs(metadata) if metadata else {}
        # A new task may deliberately widen targets when loading source weights.
        # Checkpoints record the mapping actually used, including this override.
        for name in ("action_gain_negative", "action_gain_positive"):
            if hasattr(cfg, name):
                action_mapping[name] = getattr(cfg, name)
        env = TitaFlashSACEnv(raw, **action_mapping)
        if metadata:
            runtime.check_dimensions(env, metadata)
        runtime.select_buffer_device(args, env)
        learner_cfg = runtime.create_agent_config(args)
        if history_task:
            learner_cfg = replace(learner_cfg, actor_arch=getattr(cfg, "history_actor_arch", cfg.history_schema),
                                  actor_hidden_dim=256, critic_hidden_dim=384,
                                  state_estimation_weight=getattr(cfg, "state_estimation_weight", 0.))
        if pd500_task:
            budget = pd500.expected_updates(pd500.MAIN_STEPS, args.num_envs, args.min_buffer,
                                            args.n_step, int(args.updates_per_step))
            learner_cfg = replace(learner_cfg, learning_rate_update_budget=budget)
        if args.resume:
            learner_cfg = replace(FlashSACConfig(**metadata["agent"]),
                device_type=args.device, buffer_device_type=args.buffer_device,
                buffer_max_length=args.buffer_size, buffer_min_length=args.min_buffer,
                sample_batch_size=args.batch_size, use_compile=args.compile, use_amp=args.amp)
        elif args.warm_start:
            learner_cfg = replace(learner_cfg, load_optimizer=False, load_reward_normalizer=False)
        agent = runtime.make_agent(env, learner_cfg)
        if metadata:
            agent.load(str(source))
        interrupted = False

        def stop_after_step(_signum, _frame):
            nonlocal interrupted
            interrupted = True

        if env.history is not None:
            for sig in (signal.SIGTERM, signal.SIGINT):
                resources.callback(signal.signal, sig, signal.signal(sig, stop_after_step))
        if args.logger == "wandb":
            import wandb
            run = wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                name=args.run_name or run_id, mode=args.wandb_mode, id=args.wandb_run_id,
                resume="allow" if args.wandb_run_id else None, dir=str(evidence),
                config={**vars(args), "backend": "mjlab", "actor_obs_dim": env.actor_obs_dim,
                        "critic_obs_dim": env.critic_obs_dim, "algorithm": "FlashSAC"})
            resources.callback(run.finish)
            if args.video_interval:
                videos = CheckpointVideoLogger(run, wandb, evidence / f"{run_id}_videos", args.device,
                                               args.video_length, player_script=Path(__file__).with_name("play.py"))
                resources.callback(videos.close)
        elif args.logger == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(str(evidence / f"{run_id}_tensorboard"))
            resources.callback(writer.close)
        stream = resources.enter_context((evidence / f"{run_id}_metrics.jsonl").open("w"))
        obs = env.reset()
        if args.resume and env.history is not None:
            state = torch.load(source / "recovery.pt", map_location="cpu", weights_only=False)
            if state["num_envs"] != env.num_envs:
                raise ValueError("Resume requires the saved environment count")
            agent.load_replay_buffer(str(source))
            if agent.reward_normalizer:
                agent.reward_normalizer.G_r.zero_()
            torch.set_rng_state(state["torch"])
            if env.device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda"], env.device)
            np.random.set_state(state["numpy"])
            random.setstate(state["python"])
            updates = state["updates"]
            print(f"[TRAINING_SIM] Restored learner/replay at {start_step}; simulator episodes reset", flush=True)
        returns = torch.zeros(env.num_envs, device=env.device)
        lengths = torch.zeros_like(returns)
        episode_returns, episode_lengths = deque(maxlen=100), deque(maxlen=100)
        budget = state["budget"] if args.resume and env.history is not None else 0.0
        latest, started = {}, time.perf_counter()
        first_update_step = (args.min_buffer + env.num_envs - 1) // env.num_envs + args.n_step - 1
        status = "SUSPICIOUS"
        for step in range(start_step + 1, args.steps + 1):
            if curriculum and curriculum(step, raw):
                # Termination semantics change at the boundary: keep learned
                # weights/optimizers, discard old replay and pending n-step data.
                agent._replay_buffer.reset()
                obs = env.reset()
                returns.zero_()
                lengths.zero_()
                episode_returns.clear()
                episode_lengths.clear()
                if agent.reward_normalizer is not None:
                    agent.reward_normalizer.G_r.zero_()
                latest.clear()
                budget = 0.
                change = {"execution_domain": "TRAINING_SIM", "step": step,
                          "stage": cfg.curriculum_stage, "height_range": list(cfg.commands["base_pose"].height_range),
                          "contact_termination": cfg.curriculum_stage == 1, "replay_reset": True}
                runtime.write_json(evidence / f"{run_id}_curriculum_{step}.json", change)
                print(f"[TRAINING_SIM] Curriculum: {json.dumps(change)}", flush=True)
            actions = (agent.sample_actions(step, {"next_observation": obs}, training=True)
                       if metadata or updates or agent.can_start_training() else torch.rand(env.num_envs, env.action_dim, device=env.device) * 2 - 1)
            actions = torch.as_tensor(actions, device=env.device).clamp(-1, 1)
            next_obs, replay_next, reward, terminated, truncated, info = env.step(actions)
            agent.process_transition({"observation": obs, "action": actions, "next_observation": replay_next,
                                      "reward": reward, "terminated": terminated, "truncated": truncated})
            obs = next_obs
            returns += reward
            lengths += 1
            done = terminated | truncated
            if done.any():
                episode_returns.extend(returns[done].tolist())
                episode_lengths.extend(lengths[done].tolist())
                returns[done], lengths[done] = 0, 0
            if agent.can_start_training():
                budget += args.updates_per_step
                while budget + 1e-9 >= 1:
                    latest.update(agent.update())
                    if not all(math.isfinite(v) for v in latest.values()):
                        raise RuntimeError("Non-finite FlashSAC learning metrics")
                    updates += 1
                    budget -= 1
            if step % args.log_every == 0 or step == args.steps or (pd500_task and step == first_update_step):
                metrics = {"execution_domain": "TRAINING_SIM", "step": step, "updates": updates,
                           "reward_mean": reward.mean().item(), "terminated_count": int(terminated.sum()),
                           "truncated_count": int(truncated.sum()),
                           "transitions_per_second": (step - start_step) * env.num_envs / (time.perf_counter() - started), **latest}
                if progress_task:
                    metrics.update(raw.progress_metrics(agent.reward_normalizer))
                if pd500_task:
                    device_used = 0
                    if env.device.type == "cuda":
                        free_bytes, total_bytes = torch.cuda.mem_get_info(env.device)
                        device_used = total_bytes - free_bytes
                    metrics.update(
                        transitions=step * env.num_envs,
                        cuda_device_used_bytes=device_used,
                        replay_size=len(agent._replay_buffer),
                        actor_lr=agent._actor.optimizer.param_groups[0]["lr"],
                        critic_lr=agent._critic.optimizer.param_groups[0]["lr"],
                        temperature_lr=agent._temperature.optimizer.param_groups[0]["lr"],
                        cuda_peak_bytes=torch.cuda.max_memory_allocated(env.device) if env.device.type == "cuda" else 0,
                        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(env.device) if env.device.type == "cuda" else 0,
                        max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    )
                if curriculum:
                    metrics.update(curriculum_stage=cfg.curriculum_stage,
                                   curriculum_contact_termination=int(cfg.curriculum_stage == 1),
                                   curriculum_height_min=cfg.commands["base_pose"].height_range[0])
                if episode_returns:
                    metrics.update(episode_return_mean=float(np.mean(episode_returns)), episode_length_mean=float(np.mean(episode_lengths)))
                for key, value in info.get("log", {}).items():
                    if isinstance(value, (int, float)) or torch.is_tensor(value) and value.numel() == 1:
                        if math.isfinite(float(value)):
                            metrics["env/" + key] = float(value)
                stream.write(json.dumps(metrics, allow_nan=False) + "\n")
                stream.flush()
                if run:
                    run.log(metrics)
                if writer:
                    for key, value in metrics.items():
                        if isinstance(value, (int, float)):
                            writer.add_scalar(key, value, step)
                if videos:
                    videos.poll()
                print(f"[TRAINING_SIM] mjlab step={step} updates={updates} reward={metrics['reward_mean']:.5f}", flush=True)
            video_due = videos is not None and step % args.video_interval == 0
            recovery_due = env.history is not None and (step % args.recovery_every == 0 or interrupted)
            if step % args.save_every == 0 or video_due or recovery_due:
                recovery = None
                if recovery_due:
                    recovery = dict(num_envs=env.num_envs, updates=updates, budget=budget,
                                    torch=torch.get_rng_state(), numpy=np.random.get_state(),
                                    python=random.getstate(), cuda=torch.cuda.get_rng_state(env.device)
                                    if env.device.type == "cuda" else None)
                checkpoint, meta = save_checkpoint(env, agent, cfg, output, args.task, step, recovery=recovery)
                checkpoint_hash, last_saved = meta["actor_sha256"], step
                if video_due:
                    videos.submit(checkpoint, meta)
            if interrupted:
                break
        if last_saved != step:
            checkpoint, meta = save_checkpoint(env, agent, cfg, output, args.task, step)
            checkpoint_hash = meta["actor_sha256"]
        if pd500_task and not interrupted:
            expected = pd500.expected_updates(step, env.num_envs, args.min_buffer, args.n_step,
                                              int(args.updates_per_step))
            if updates != expected or agent._update_step != expected:
                raise RuntimeError(f"PD500 learner budget differs: expected {expected}, got {updates}")
        status = "PASS" if updates and not interrupted else "SUSPICIOUS"
        detail = f"Completed {step - start_step} vector steps and {updates} finite learner updates; locomotion quality not evaluated."
    except BaseException as error:
        status, detail = "FAIL", f"{type(error).__name__}: {error}"
        raise
    finally:
        try:
            if videos:
                videos.close()
                if videos.failures:
                    status, detail = "SUSPICIOUS", detail + f" Video failures: {videos.failures}."
            result = {"execution_domain": "TRAINING_SIM", "evidence_status": status, "detail": detail,
                      "step": step, "updates": updates, "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_hash,
                      "backend": "mjlab", "wandb_url": run.url if run else None}
            runtime.write_json(evidence / f"{run_id}_result.json", result)
            (evidence / f"{run_id}_summary.md").write_text(
                f"# TITA mjlab FlashSAC\n\nExecution Domain: TRAINING_SIM\n\nEvidence Status: {status}\n\n"
                f"Policy Checkpoint SHA256: {checkpoint_hash}\n\n{detail}\n\nCheckpoint: `{checkpoint}`\n")
            if run:
                run.summary.update(result)
            print(f"[TRAINING_SIM] {status}: {detail}\nCheckpoint: {checkpoint}", flush=True)
        finally:
            resources.close()


if __name__ == "__main__":
    main()
