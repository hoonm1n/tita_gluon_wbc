# TITA on GSAI

`TRAINING_SIM` and `VALIDATION_SIM`. Use the workstation for development, small runs, plots, ONNX export and ROS 2 Jazzy Sim2Sim. Use the cluster for independent condition/seed runs and Native GPU evaluation. Both use the existing FlashSAC and mjlab entry points.

Read `~/.codex/AGENTS.md` and `~/cluster/{README,CLUSTER_POLICY,CLUSTER_USAGE}.md` before each work session. Run the commands from the experiment worktree. The verified GSAI account is `junghoonk`, with project storage under `/home3/junghoonk/tita`. Update `cluster.sh` only after verifying the path and account for a different user.

## Connect and package

1. Run `ssh -MNf ars-cluster` in the workstation terminal and enter the OTP there. Run `server/cluster.sh preflight`. Verify identity, home, quota and `ulimit -v=unlimited`. Reconnect if the 16 GiB cap is present.
2. Run `server/cluster.sh pack /path/to/new-source.tar.gz`. The snapshot selects the two worktrees' source and assets, the named drivers, the clean mjlab checkout, B0, and the fixed nominal initial state. It records both revisions, source diffs, file hashes and installed package versions from the training interpreter. Include dependencies of new drivers in `pack.py`.
3. Verify locally in a fresh extracted snapshot. Set `PYTHONPATH` to the extracted training worktree and its `third_party/mjlab/src`. Use the existing training Python to run the extracted `server/pack.py verify SNAPSHOT` and then `server/run.py MANIFEST JOB WORK_DIR RESULT_DIR --backend local`. Give each concurrent local training job a separate snapshot.
4. Run `server/cluster.sh sync /path/to/new-source.tar.gz` and record its SHA as `SOURCE_SHA`.

## Build, train and evaluate

The native runtime uses Python 3.12.3, wheel versions from the local training interpreter, and Torch CUDA 12.8. Environment builds run on `cpu-max16` with `nogpu`. GPU jobs run on `A100-80GB` with `hpgpu`. Initial requests are 4 CPU and 16 GiB for all jobs and one GPU for each learning or Native evaluation job. GPU jobs get 30 minutes by default and reserve the final three minutes to preserve outputs.

```bash
server/cluster.sh build "$SOURCE_SHA"
# Read the runtime digest from logs/build_<job>.out as RUNTIME_SHA.
server/cluster.sh submit "$SOURCE_SHA" "$RUNTIME_SHA" posture smoke42
server/cluster.sh submit "$SOURCE_SHA" "$RUNTIME_SHA" posture b0-native - "$SMOKE_JOB"
server/cluster.sh submit "$SOURCE_SHA" "$RUNTIME_SHA" posture b142 - "$SMOKE_JOB"
server/cluster.sh submit "$SOURCE_SHA" "$RUNTIME_SHA" posture smoke42,smoke43 - "$SMOKE_JOB"
```

The runtime argument can also be `build-JOBID`. With an `afterok` dependency on that build, the compute job resolves the runtime digest from the completed build log. Inspect the smoke log and verified checkpoint before larger runs. The array maps job IDs in the supplied order and permits two concurrent jobs within that array. Start with one active GPU job. Consider queue delay, resource limits and FairShare before further submissions. Per-account FairShare and GPU limits require confirmation before scaling beyond validated pilot profiles because accounting commands have restricted access. The observed cluster FairShare half-life is seven days and its weighting is 1,000.

```bash
ITEM="posture/b142/$TRAIN_JOB/model_10000.tar.gz"
server/cluster.sh submit "$SOURCE_SHA" "$RUNTIME_SHA" posture candidate-native "$ITEM" "$TRAIN_JOB"
server/cluster.sh submit "$SOURCE_SHA" "$RUNTIME_SHA" posture candidate-dr "$ITEM" "$TRAIN_JOB"
server/cluster.sh fetch "$ITEM" "$LOCAL_CHECKPOINT_DIR"
server/cluster.sh fetch "posture/candidate-native/$EVAL_JOB/result.tar.gz" "$LOCAL_EVAL_DIR"
```

Use separate local directories for each job. `fetch` verifies SHA-256. Result archives contain a run descriptor and process log. Checkpoints have a separate archive and checksum. W&B runs offline. Its run ID is in the training output or offline run directory. Sync from the workstation when required.

Extract a candidate to a fresh working directory before export. Continue using the original local B0 to prepare Sim2Sim, and run the 27 existing tracking and braking cases with both solver settings.

```bash
~/venvs/tita_mjlab/bin/python test/evaluate_posture_phase1.py "$LOCAL_EVAL_DIR" "$CHECKPOINT" export
source /opt/ros/jazzy/setup.bash
~/venvs/tita_wbc_jazzy/bin/python test/evaluate_progressive_posture.py sim "$LOCAL_EVAL_DIR" "$CHECKPOINT"
```

For frozen B0 platform parity, pass the historical Native reference, a new local repeat, the cluster result's extracted `output` and a new JSON destination to `test/compare_tita_cluster_native.py`. Evaluate candidate policy adoption with the existing speed, posture, stop, transition and stability criteria.

## Monitor, recover and close

- For an active job, run `server/cluster.sh status JOB`. Check status or tail logs at most once per 15 minutes. Use `server/cluster.sh accounting JOB` on completion if permitted. Record queue delay separately from GPU-hours, which are elapsed allocation hours times GPU count. Before scaling, measure initialization, throughput, peak memory and total time. The local 10k B1 reference took 8.5–9.5 minutes.
- Published checkpoints have complete metadata and checksum sidecars. `partial-result.tar.gz` contains diagnostics available after interruption. Hard termination can leave only previously published checkpoint archives. Diagnose failures before manual resubmission.
- Continue supported base trainer runs with `server/cluster.sh resume SOURCE_SHA RUNTIME_SHA posture JOB INPUT_CHECKPOINT - MINUTES TOTAL_STEPS`. `JOB` names a training row. The total step must exceed the checkpoint step and the seed must match. The existing resume path starts a fresh replay buffer and resets the simulator. Optimizer and reward normalizer restoration follow the saved flags. Matched B1 experiments requiring the original wrapper rerun from their original start.
- Keep job IDs, requested resources, actual usage and results in [USAGE_LOG.md](USAGE_LOG.md). Run `server/cluster.sh disconnect` after the work batch.
