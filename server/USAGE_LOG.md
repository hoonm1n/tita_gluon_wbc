# GSAI TITA 사용 이력

- 2026-11-26 · junghoonk · 구축 계획용 읽기 전용 조회. gsai-login-3, /home3/junghoonk, ulimit unlimited, quota 500G, A100-80GB 및 cpu-max16 확인. sacctmgr 접근 거부. ControlMaster 종료. 제출 및 전송 없음.

- 2026-11-26T17:51:58+09:00 · junghoonk · read-only identity, quota, partitions and Slurm priority configuration

- 2026-11-26T17:52:28+09:00 · junghoonk · CPU nogpu and A100-80GB hpgpu profiles accepted by sbatch --test-only. No jobs created by this validation. FairShare weight 1000, decay 7 days, sshare inaccessible.

- 2026-11-26T17:52:28+09:00 · junghoonk · sync source ead984c4bf1700f73e46dcda68059e5930f1bd597db9036a97e6fbc1a0bfea7c

- 2026-11-26T17:53:32+09:00 · junghoonk · Aborted superseded source-v2 transfer after isolated local smoke exposed a missing FlashSAC config. No Slurm build was started for v2.

- 2026-11-26T17:53:32+09:00 · junghoonk · sync source 52f86b0acd345ff23c13b68798de96b03dea98b5ed60501d683954082ec8ef33

- 2026-11-26T17:55:10+09:00 · junghoonk · submitted build | 1611231 | --output=/home3/junghoonk/tita/logs/build_%j.out | /home3/junghoonk/tita 52f86b0acd345ff23c13b68798de96b03dea98b5ed60501d683954082ec8ef33

- 2026-11-26T17:56:32+09:00 · junghoonk · Read build_1611231.out and runtime archive inventory.

- 2026-11-26T17:57:23+09:00 · junghoonk · sync source 36e0f55f0685a9318d3c2716d01f40faaabd8aa96b58616217bb46eba437eabc

- 2026-11-26T17:59:09+09:00 · junghoonk · submitted submit posture | 1611343 | --output=/home3/junghoonk/tita/logs/run_%j.out --time=30 --dependency=afterok:1611231 --kill-on-invalid-dep=yes | /home3/junghoonk/tita 36e0f55f0685a9318d3c2716d01f40faaabd8aa96b58616217bb46eba437eabc build-1611231 posture smoke42 - -

- 2026-11-26T17:59:09+09:00 · junghoonk · submitted submit posture | 1611344 | --output=/home3/junghoonk/tita/logs/run_%j.out --time=30 --dependency=afterok:1611343 --kill-on-invalid-dep=yes | /home3/junghoonk/tita 36e0f55f0685a9318d3c2716d01f40faaabd8aa96b58616217bb46eba437eabc build-1611231 posture b0-native - -

- 2026-11-26T18:11:43+09:00 · junghoonk · Collected CPU build, GPU smoke and B0 Native job logs and accounting.

- 2026-11-26T18:12:31+09:00 · junghoonk · submitted build | 1611465 | --output=/home3/junghoonk/tita/logs/build_%j.out | /home3/junghoonk/tita 36e0f55f0685a9318d3c2716d01f40faaabd8aa96b58616217bb46eba437eabc

- 2026-11-26T18:12:31+09:00 · junghoonk · submitted submit posture | 1611466 | --output=/home3/junghoonk/tita/logs/run_%j.out --time=30 --dependency=afterok:1611465 --kill-on-invalid-dep=yes | /home3/junghoonk/tita 36e0f55f0685a9318d3c2716d01f40faaabd8aa96b58616217bb46eba437eabc build-1611465 posture smoke42 - -

- 2026-11-26T18:12:32+09:00 · junghoonk · submitted submit posture | 1611467 | --output=/home3/junghoonk/tita/logs/run_%j.out --time=30 --dependency=afterok:1611466 --kill-on-invalid-dep=yes | /home3/junghoonk/tita 36e0f55f0685a9318d3c2716d01f40faaabd8aa96b58616217bb46eba437eabc build-1611465 posture b0-native - -

- 2026-11-26T18:26:59+09:00 · junghoonk · Checked the corrected CPU build, GPU smoke and B0 Native logs.

- 2026-11-26T18:27:20+09:00 · junghoonk · submitted build | 1611734 | --output=/home3/junghoonk/tita/logs/build_%j.out | /home3/junghoonk/tita 36e0f55f0685a9318d3c2716d01f40faaabd8aa96b58616217bb46eba437eabc

- 2026-11-26T18:27:20+09:00 · junghoonk · submitted submit posture | 1611735 | --output=/home3/junghoonk/tita/logs/run_%j.out --time=30 --dependency=afterok:1611734 --kill-on-invalid-dep=yes | /home3/junghoonk/tita 36e0f55f0685a9318d3c2716d01f40faaabd8aa96b58616217bb46eba437eabc build-1611734 posture smoke42 - -

- 2026-11-26T18:27:20+09:00 · junghoonk · submitted submit posture | 1611736 | --output=/home3/junghoonk/tita/logs/run_%j.out --time=30 --dependency=afterok:1611735 --kill-on-invalid-dep=yes | /home3/junghoonk/tita 36e0f55f0685a9318d3c2716d01f40faaabd8aa96b58616217bb46eba437eabc build-1611734 posture b0-native - -

- 2026-11-26T18:27:41+09:00 · junghoonk · submitted submit posture | 1611739 | --output=/home3/junghoonk/tita/logs/run_%j.out --time=30 --dependency=afterok:1611736 --kill-on-invalid-dep=yes | /home3/junghoonk/tita 36e0f55f0685a9318d3c2716d01f40faaabd8aa96b58616217bb46eba437eabc build-1611734 posture b142 - -

- 2026-11-26T18:27:41+09:00 · junghoonk · submitted submit posture | 1611740 | --output=/home3/junghoonk/tita/logs/run_%j.out --time=30 --dependency=afterok:1611739 --kill-on-invalid-dep=yes | /home3/junghoonk/tita 36e0f55f0685a9318d3c2716d01f40faaabd8aa96b58616217bb46eba437eabc build-1611734 posture candidate-native posture/b142/1611739/model_10000.tar.gz -

- 2026-11-26T18:42:14+09:00 · junghoonk · Checked build 1611734 and downstream GPU logs and published archive sidecars.

- 2026-11-26T18:42:21+09:00 · junghoonk · status query 1611734

- 2026-11-26T18:42:28+09:00 · junghoonk · Inspected build archive staging after native import validation.

- 2026-11-26T18:56:59+09:00 · junghoonk · Inspected build 1611734, GPU rollout pipeline and final archive inventory.

- 2026-11-26T18:57:10+09:00 · junghoonk · fetch posture/smoke42/1611735/result.tar.gz

- 2026-11-26T18:57:10+09:00 · junghoonk · fetch posture/b0-native/1611736/result.tar.gz

- 2026-11-26T18:57:22+09:00 · junghoonk · submitted submit posture | 1612347 | --output=/home3/junghoonk/tita/logs/run_%j.out --time=30 --array=0-1%2 --dependency=afterok:1611740 --kill-on-invalid-dep=yes | /home3/junghoonk/tita 36e0f55f0685a9318d3c2716d01f40faaabd8aa96b58616217bb46eba437eabc build-1611734 posture smoke42,smoke43 - -

- 2026-11-26T19:05:47+09:00 · junghoonk · fetch posture/b142/1611739/model_10000.tar.gz

- 2026-11-26T19:05:56+09:00 · junghoonk · fetch posture/b142/1611739/result.tar.gz

- 2026-11-26T19:05:56+09:00 · junghoonk · fetch posture/candidate-native/1611740/result.tar.gz

- 2026-11-26T19:12:06+09:00 · junghoonk · Collected array archive inventory and work-batch log timestamps.

- 2026-11-26T19:12:11+09:00 · junghoonk · fetch posture/smoke42/1612508/result.tar.gz

- 2026-11-26T19:12:11+09:00 · junghoonk · fetch posture/smoke43/1612347/result.tar.gz

- 2026-11-26T19:12:28+09:00 · junghoonk · fetch posture/smoke42/1612508/result.tar.gz

- 2026-11-26T19:12:28+09:00 · junghoonk · closed ControlMaster

- 2026-11-26 · junghoonk · Third build 1611734 released runtime a30309da77b7ba2a22be79c0e7d5f0ce42e25b556443dcbaa694cbf960942843 after import and SHA-256 validation. CPU request 4 cores, 16 GiB, 60 minutes.
- 2026-11-26 · junghoonk · A100-SXM4-80GB jobs 1611735, 1611736, 1611739 and 1611740 completed. Requested one GPU, 4 CPU, 16 GiB, 30 minutes each. Recovered smoke, frozen Native, B1 10k and B1 Native results. B1 runner elapsed 756.2 s. Log-based elapsed including staging 814.2 s. sacct access denied.
- 2026-11-26 · junghoonk · Array 1612347 produced independent results for child 1612508 seed 42 and child 1612347 seed 43. Both passed smoke and checksum. Learner windows were sequential. Repeated fetch verified the existing archive.

- 2026-11-27T15:15:08+09:00 · junghoonk · read-only identity, quota, partitions and Slurm priority configuration

- 2026-11-27T15:22:38+09:00 · junghoonk · sync source 3045109e92b2c7c77b275dc9b936608cebc3960d5394463a99499b7e524d1dc3

- 2026-11-27T15:24:16+09:00 · junghoonk · submitted submit history | 1629155 | --output=/home3/junghoonk/tita/logs/run_%j.out --time=30 | /home3/junghoonk/tita 3045109e92b2c7c77b275dc9b936608cebc3960d5394463a99499b7e524d1dc3 a30309da77b7ba2a22be79c0e7d5f0ce42e25b556443dcbaa694cbf960942843 history smoke42 - -

- 2026-11-27T15:26:00+09:00 · junghoonk · status query 1629155

- 2026-11-27T15:29:44+09:00 · junghoonk · fetch history/smoke42/1629155/result.tar.gz

- 2026-11-27T15:30:07+09:00 · junghoonk · submitted submit history | 1629225 | --output=/home3/junghoonk/tita/logs/run_%j.out --time=480 | /home3/junghoonk/tita 3045109e92b2c7c77b275dc9b936608cebc3960d5394463a99499b7e524d1dc3 a30309da77b7ba2a22be79c0e7d5f0ce42e25b556443dcbaa694cbf960942843 history phase1-42 - -

- 2026-11-27T15:33:32+09:00 · junghoonk · status query 1629225

- 2026-11-27T15:40:44+09:00 · junghoonk · fetch history/phase1-42/1629225/model_5000.tar.gz

- 2026-11-27T15:44:16+09:00 · junghoonk · closed ControlMaster

- 2026-11-27T21:01:20+09:00 · junghoonk · accounting query 1629225

- 2026-11-27T21:01:20+09:00 · junghoonk · fetch history/phase1-42/1629225/model_200000.tar.gz

- 2026-11-27T21:02:00+09:00 · junghoonk · read-only final archive and checkpoint size verification for 1629225

- 2026-11-27T21:02:14+09:00 · junghoonk · fetch history/phase1-42/1629225/result.tar.gz

- 2026-11-27T21:02:29+09:00 · junghoonk · fetch history/phase1-42/1629225/model_195000.tar.gz

- 2026-11-27T21:05:18+09:00 · junghoonk · fetch history/phase1-42/1629225/model_180000.tar.gz

- 2026-11-27T21:08:06+09:00 · junghoonk · fetch history/phase1-42/1629225/model_155000.tar.gz

- 2026-11-27T21:18:22+09:00 · junghoonk · read-only identity, quota, partitions and Slurm priority configuration

- 2026-11-27T21:18:52+09:00 · junghoonk · sync source 0fe6b54f249d43171620de5de7608d3dbad3fe42d40ad35f3882a6f8114684c3

- 2026-11-27T21:22:37+09:00 · junghoonk · submitted submit history_estimator | 1634291 | --output=/home3/junghoonk/tita/logs/run_%j.out --time=30 | /home3/junghoonk/tita 0fe6b54f249d43171620de5de7608d3dbad3fe42d40ad35f3882a6f8114684c3 a30309da77b7ba2a22be79c0e7d5f0ce42e25b556443dcbaa694cbf960942843 history_estimator smoke42 - -

- 2026-11-27T21:23:59+09:00 · junghoonk · read-only Phase 2 smoke 1634291 result listing

- 2026-11-27T21:26:04+09:00 · junghoonk · fetch history_estimator/smoke42/1634291/result.tar.gz

- 2026-11-27T21:27:22+09:00 · junghoonk · Phase 2 smoke 1634291 publish check and active-job status if needed

- 2026-11-27T21:27:44+09:00 · junghoonk · fetch history_estimator/smoke42/1634291/result.tar.gz

- 2026-11-27T21:28:00+09:00 · junghoonk · recovered Phase 2 smoke 1634291 inference files by bounded archive prefix transfer; replay archive retained on cluster

- 2026-11-27T21:31:16+09:00 · junghoonk · submitted submit history_estimator | 1634320 | --output=/home3/junghoonk/tita/logs/run_%j.out --time=480 --dependency=afterok:1634291 --kill-on-invalid-dep=yes | /home3/junghoonk/tita 0fe6b54f249d43171620de5de7608d3dbad3fe42d40ad35f3882a6f8114684c3 a30309da77b7ba2a22be79c0e7d5f0ce42e25b556443dcbaa694cbf960942843 history_estimator phase2-42 - -

- 2026-11-27T21:33:10+09:00 · junghoonk · status query 1634320

- 2026-11-27T21:39:06+09:00 · junghoonk · fetch history/phase1-42/1629225/result.tar.gz

- 2026-11-27T21:39:54+09:00 · junghoonk · closed ControlMaster

- 2026-11-30T11:11:05+09:00 · junghoonk · TRAINING_SIM read-only completion artifact check for Phase 2 job 1634320

- 2026-11-30T11:11:13+09:00 · junghoonk · fetch history_estimator/phase2-42/1634320/partial-result.tar.gz

- 2026-11-30T11:11:25+09:00 · junghoonk · closed ControlMaster

- 2026-12-03T16:50:58+09:00 · junghoonk · read-only identity, quota, partitions and Slurm priority configuration

- 2026-12-03T16:57:56+09:00 · junghoonk · sync source 8e43c0ee328c2b4fc9d8f26ab04c7fb00a9fcaabf45d5d84893b8be746682d2c

- 2026-12-03T17:00:53+09:00 · junghoonk · submitted submit history_pd500_scratch | 1710643 | --output=/home3/junghoonk/tita/logs/run_%j.out --time=30 | /home3/junghoonk/tita 8e43c0ee328c2b4fc9d8f26ab04c7fb00a9fcaabf45d5d84893b8be746682d2c a30309da77b7ba2a22be79c0e7d5f0ce42e25b556443dcbaa694cbf960942843 history_pd500_scratch frozen-1000-representative - -

- 2026-12-03T17:01:12+09:00 · junghoonk · submitted submit history_pd500_scratch | 1710644 | --output=/home3/junghoonk/tita/logs/run_%j.out --time=30 --dependency=afterok:1710643 --kill-on-invalid-dep=yes | /home3/junghoonk/tita 8e43c0ee328c2b4fc9d8f26ab04c7fb00a9fcaabf45d5d84893b8be746682d2c a30309da77b7ba2a22be79c0e7d5f0ce42e25b556443dcbaa694cbf960942843 history_pd500_scratch frozen-2000-representative - -

- 2026-12-03T17:09:02+09:00 · junghoonk · sync source cf75b4aa6a1a8b530c388a78f6dbac9e926fb1b183f1494129f7dc4b1bbf0f9a

- 2026-12-03T17:07+09:00 · junghoonk · single combined status check for 1710643 and 1710644. A100-80GB ×1, 4 CPU, 16 GiB and 30 minutes each. 1710643 running on n80, 1710644 pending its successful completion.

- 2026-12-03T17:14:09+09:00 · junghoonk · submitted submit history_pd500_scratch | 1710708 | --output=/home3/junghoonk/tita/logs/run_%j.out --time=60 --dependency=afterok:1710644 --kill-on-invalid-dep=yes | /home3/junghoonk/tita cf75b4aa6a1a8b530c388a78f6dbac9e926fb1b183f1494129f7dc4b1bbf0f9a a30309da77b7ba2a22be79c0e7d5f0ce42e25b556443dcbaa694cbf960942843 history_pd500_scratch frozen-2000-bundle - -

- 2026-12-03T17:14:09+09:00 · junghoonk · submitted submit history_pd500_scratch | 1710709 | --output=/home3/junghoonk/tita/logs/run_%j.out --time=90 --dependency=afterok:1710708 --kill-on-invalid-dep=yes | /home3/junghoonk/tita cf75b4aa6a1a8b530c388a78f6dbac9e926fb1b183f1494129f7dc4b1bbf0f9a a30309da77b7ba2a22be79c0e7d5f0ce42e25b556443dcbaa694cbf960942843 history_pd500_scratch frozen-4000-bundle - -

- 2026-12-03T17:14+09:00 · junghoonk · 1710708 and 1710709 each request A100-80GB ×1, hpgpu, 4 CPU and 16 GiB. The 60- and 90-minute Native suite jobs depend on earlier successful jobs and run one GPU job at a time.

- 2026-12-03T17:22:29+09:00 · junghoonk · combined status check. 1710643 had been running for 21m35s. The Slurm log showed the source checksum only. 1710644, 1710708 and 1710709 were pending dependency completion.

- 2026-12-03T17:23+09:00 · junghoonk · verified the referenced runtime archive size, 4,536,787,371 bytes. Started equivalent Native validation pairs on the workstation while the cluster evaluation stages.

- 2026-12-03T17:38:25+09:00 · junghoonk · submitted runtime I/O probe 1710799. cpu-max16/nogpu, 1 CPU, 1 GiB RAM, 5 min, no GPU.

- 2026-12-03T17:52:54+09:00 · junghoonk · collected CPU job 1710799 stdout. n8 copied the two 64 MiB runtime samples at 2.3 and 2.2 MB/s. Copy alone projects to 33–34 minutes for the 4.54 GB archive. The next smoke will budget 75 minutes for staging and training.

- 2026-12-03T18:08:45+09:00 · junghoonk · sync source abe9dcfeab1445bf1e9db8ad4bc02e5774b1dd25e97c7cdccd635bc892fb46d7

- 2026-12-03T18:11:38+09:00 · junghoonk · submitted submit history_pd500_scratch | 1710932 | --output=/home3/junghoonk/tita/logs/run_%j.out --time=75 | /home3/junghoonk/tita abe9dcfeab1445bf1e9db8ad4bc02e5774b1dd25e97c7cdccd635bc892fb46d7 a30309da77b7ba2a22be79c0e7d5f0ce42e25b556443dcbaa694cbf960942843 history_pd500_scratch smoke-no_progress - -

- 2026-12-03T18:11:39+09:00 · junghoonk · submitted submit history_pd500_scratch | 1710933 | --output=/home3/junghoonk/tita/logs/run_%j.out --time=75 --dependency=afterok:1710932 --kill-on-invalid-dep=yes | /home3/junghoonk/tita abe9dcfeab1445bf1e9db8ad4bc02e5774b1dd25e97c7cdccd635bc892fb46d7 a30309da77b7ba2a22be79c0e7d5f0ce42e25b556443dcbaa694cbf960942843 history_pd500_scratch smoke-progress - -

- 2026-12-03T18:11+09:00 · junghoonk · smoke jobs 1710932 and 1710933 each request A100-80GB ×1, hpgpu, 4 CPU, 16 GiB and 75 minutes; 1710933 depends on 1710932.

- 2026-12-03T18:15:41+09:00 · junghoonk · 1710932 running on n80, runtime copied in 202 seconds and SHA-256 verified. 1710933 pending dependency.

- 2026-12-03T18:31:15+09:00 · junghoonk · 1710932 running on n80. Runtime unpack and verification completed after 261 seconds of runtime staging. 1710933 pending dependency.

- 2026-12-03T18:33:15+09:00 · junghoonk · sync source 14af4c196dc8666853ccee3ee64aeacb65d484e7510af0fb4b78b7c14adc11e0

- 2026-12-03T18:45:35+09:00 · junghoonk · 1710932 running on n80 at 33m56s. 1710933 remains dependent. The shared stdout gives staging details; the smoke process log is on job SSD until publication.

- 2026-12-03T19:01:30+09:00 · junghoonk · fetch history_pd500_scratch/smoke-no_progress/1710932/result.tar.gz

- 2026-12-03T19:03:18+09:00 · junghoonk · sync source 92e830c26177d426e2c499ece90cbe323549054cbc92625dfb67169485ab3c00

- 2026-12-03T21:54:04+09:00 · junghoonk · fetch history_pd500_scratch/smoke-progress/1710933/result.tar.gz

- 2026-12-03T21:54+09:00 · junghoonk · fetched and checksum-verified 1710933 result.tar.gz. Both A100 smoke results validated with 2,500 vector steps and 4,948 learner updates.

- 2026-12-03T22:04:48+09:00 · junghoonk · closed ControlMaster
