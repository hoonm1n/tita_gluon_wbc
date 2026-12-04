# TITA 500 Hz PD Scratch 실행 기록

- 실행 도메인 · `DESKTOP_DRY_RUN`, `TRAINING_SIM`, `VALIDATION_SIM`
- 동결 200K Actor SHA-256 · `7b7e9bdfbe75d48b98e08d2516e913f2d6a2d9df828a64c59af45c6f158d6de3`
- 로컬 smoke Actor SHA-256 · `a31f231ef6c86553608ed2ed29861dcc960c3922cb5db72d4ac0e26fb9c8a3bc`
- 로컬 검증 · Native 주기·부분 reset·보상·History 및 LR 검사 16개 `PASS`. 64환경 Scratch 100스텝·166 업데이트, 동계보 125스텝까지 복구 `PASS`. ONNX 297→8, 256개 입력의 출력 최대 절대차 6.56e−6.
- 클러스터 · Native 동결 정책의 1 ms와 0.5 ms 대표 평가 잡 `1710643`, `1710644`. 각 A100 80GB 1장, CPU 4개, RAM 16 GiB, 최대 30분. 후속 Native 경계·복합 외란 잡은 `1710708`과 `1710709`다. 60분과 90분의 실행 한도로 이전 잡 성공에 의존한다.
- 증거 상태 · 0.5 ms 채택, 4,096환경 smoke, 두 200K 본학습 `PASS`. 최종 Base-only 성능은 두 군 모두 `FAIL`. 실기 `NOT_TESTED`.

새 태스크 `flat_history_velocity_progress_pd500`은 정책 20 ms와 PD 2 ms를 유지하고 물리만 1·0.5·0.25 ms 중에서 선택한다. 두 본학습의 차이는 `progress`와 `no_progress`의 속도·Yaw 감소율 가중치다. seed 42, 4,096환경, 200,000스텝을 각 군에 적용한다.

## 평가 출력과 실행 순서

1. `test/evaluate_history_policy.py`에 동결 체크포인트, 고정 초기 상태, `--seed 84379 --physics-hz HZ`를 전달한다. Native 출력은 `ROOT/HZ/native/SUITE`, Sim2Sim 출력은 `ROOT/HZ/sim2sim/SUITE`에 모은다. 공통 suite는 `representative`, `edge`이며 Native `combined`는 manifest에 정의된 다섯 사례를 각 64회 실행한다. 개발용 상세 물리 로그에는 `--full-trace`를 사용한다.
2. 대표 Sim2Sim 시나리오에서 1 ms와 0.5 ms의 안전 판정은 모두 같았다. 포화율 차이 좌·우는 `impratio=1`에서 3.47·4.98%p, `impratio=100`에서 4.41·4.74%p로 2%p를 넘어 1 ms를 기각했다. [대표 비교 JSON](pd500_validation/strict/representative_1000_2000.json)
3. 프로젝트 실행기에서 `history_pd500_scratch`의 `frozen-HZ-SUITE`를 제출한다. 검증된 결과 아카이브의 `output` 내용을 해당 Native 디렉터리에 배치한다. `test/validate_pd500_timestep.py ROOT 1000 2000 REPORT`로 판정한다. 기각 이후에는 `2000 4000` 쌍을 이전 기각 보고서와 함께 `--prior-rejection REPORT`로 비교한다.
4. 채택 보고서를 `server/experiments/history_pd500_timestep.json`으로 포함해 스냅샷을 다시 패키징한다. 채택 증거가 있는 스냅샷에서 `smoke-no_progress`, `smoke-progress`, `main-no_progress`, `main-progress`를 순차적으로 실행한다. Smoke 자원 실측으로 본학습 실행 시간을 산정한다.
5. 본학습 완료 후 회수한 체크포인트를 ONNX로 내보낸다. `candidate-development`는 25K 간격 평가에 사용하며, 200K는 대표·경계·복합 외란과 Native 단일 요인 평가를 실행한다. 선택된 timestep을 고정하고 `test/report_pd500_policy.py CANDIDATE_ROOT FROZEN_RATE_ROOT TIMESTEP_REPORT OUTPUT`으로 안전·추종·포화·진동을 채점한다.

검증 로그는 [pd500_validation](pd500_validation)에 있다. 클러스터 제출 및 회수 기록은 [USAGE_LOG.md](../../../server/USAGE_LOG.md)에 남긴다.

## 0.5 ms 대 0.25 ms 진행 기록

Sim2Sim 대표 35개와 경계 56개를 두 접촉 설정에서 각각 완료했다. 모든 짝의 안전 판정이 일치했고, 대표·경계를 통틀어 최대 `vx` MAE 차이는 0.001683 m/s, Yaw MAE 차이는 0.000321 rad/s, 좌·우 바퀴 포화율 차이는 1.5694%p였다. [대표](pd500_validation/strict/representative_2000_4000.json) · [경계](pd500_validation/strict/edge_2000_4000.json)

0.5 ms에서 얻은 공칭 전진 Action 배열을 같은 500 Hz PD로 두 간격에 반복 적용했다. 0.5 ms는 두 접촉 설정에서 60초를 완주했고, 0.25 ms는 각각 1.986초와 2.056초에 차체 접촉으로 종료됐다. 겹치는 구간의 Action은 배열 단위로 일치했다. 이 진단은 폐루프 채택 판정의 입력과 구분한다. [고정 Action 접촉 진단](pd500_validation/strict/fixed_action_contact_comparison.json)

Slurm 대표 잡과 후속 의존 잡은 17:37 KST 조회 시 큐에 없었고 결과 아카이브가 없었다. 첫 잡은 소스 체크섬을 마지막으로 남겼으며 `sacct` 권한이 없어 Slurm 종료 코드와 스테이징 중단 지점은 확인하지 못했다. CPU 런타임 I/O 진단 잡 `1710799`를 별도 제출했다. 워크스테이션 RTX 5070의 같은 Native 런타임에서 0.5 ms의 대표 35/35, 경계 56/56, 복합 외란 319/320 안전 결과를 회수했다. 0.25 ms도 같은 장치와 설정으로 비교한다.

CPU I/O 진단 잡 1710799에서 64 MiB 구간 두 곳의 공유 저장소→잡 SSD 복사 속도는 2.3 MB/s와 2.2 MB/s였다. 4.54 GB 런타임 복사 예상은 약 33~34분이다. 다음 A100 smoke는 스테이징과 학습을 합쳐 75분을 요청하고, 복사·검증·압축 해제 시각을 따로 기록한다.

Native 복합 외란에서 0.5 ms와 0.25 ms는 둘 다 전진의 draw 36에서 안전 실패했고, 319/320 안전 판정이 일치했다. 포화율 최대 차이는 0.039%p였다. 경계 56건은 두 간격 모두 안전했고 포화율 최대 차이는 0.013%p였다. [Composite DR](pd500_validation/strict/native_combined_2000_4000.json) · [Native 경계](pd500_validation/strict/native_edge_2000_4000.json)

## Physics timestep 선정

**0.5 ms를 채택했다.** 워크스테이션 Native와 두 Sim2Sim 설정에서 기존 200K Actor를 50 Hz, PD를 500 Hz로 고정했다. 대표·경계·복합 외란의 593개 짝에서 안전 판정이 모두 일치했다. 집합별 최대 차이는 `vx` MAE 0.001683 m/s, Yaw MAE 0.000426 rad/s, 바퀴 포화율 1.5694%p였다. 같은 집계와 체크포인트를 두 보상군의 timestep 채택 근거로 사용한다. [전체 판정](pd500_validation/strict/full_2000_4000.json) · [Sim2Sim 48개 주기 검증](pd500_validation/strict/sim_clock_audit.log)

## 4,096환경 A100 smoke 제출

- 감소율 제거 `1710932`, 감소율 적용 `1710933`. 두 잡 모두 0.5 ms, 2,500 vector steps, seed 42, A100 80GB 1장, CPU 4개, RAM 16 GiB 및 75분이다. `1710933`은 `afterok:1710932`로 제출했다.
- 소스 SHA-256 `abe9dcfeab1445bf1e9db8ad4bc02e5774b1dd25e97c7cdccd635bc892fb46d7`. 채택 보고서는 이 패키지에 포함됐다. 기존 200K의 Actor 및 ONNX 해시를 평가 후 다시 확인해 기록값과 일치함을 확인했다.
- Smoke 목표는 군당 10,240,000 수집 전이와 4,948 learner 업데이트다. 체크포인트와 Replay wrap을 검증한 뒤 안정 구간 처리량·메모리로 200K 계획을 산정한다.

첫 smoke는 18:15 KST에 n80에서 실행 중이었다. 실제 A100 잡의 런타임 복사는 202초에 완료돼 아카이브 SHA-256 검증을 통과했다. 앞선 CPU 복사 속도는 실패 설명과 보수적인 잡 한도 설정에 사용했으며, 본학습 자원 예측은 A100 두 smoke에서 관측된 스테이징 및 학습 처리량을 사용한다. 두 결과 아카이브는 `test/check_pd500_smoke.py`로 실험 설정, 초기 warm-up, Replay 용량과 업데이트 수를 함께 검증할 수 있다.

## 로컬 본학습 타당성 검증

A100 두 smoke는 각각 2,500스텝과 4,948 업데이트를 완료했다. Replay warm-up과 wrap이 설정대로 동작했다. 확인된 처리량은 감소율 제거군 26,191 전이/초, 적용군 26,664 전이/초였다. [A100 smoke 대조](pd500_validation/slurm/smoke_comparison.json)

사용자 허용에 따라 RTX 5070에서도 4,096환경과 채택된 0.5 ms 설정을 검사했다. 감소율 제거 smoke는 2,500 vector steps와 4,948 업데이트를 완료했고 Actor·Replay·복구 메타데이터 해시가 일치했다. 안정 구간 처리량은 29,977전이/초, 최대 GPU 사용량은 7.59 GB였다. 200K 순수 학습 시간은 이 속도에서 군당 약 7.6시간으로 추정한다. 두 군의 기존 저장 간격에 따른 체크포인트 총량은 약 85.0 GB이며, 측정 시점 여유 공간은 133.9 GB였다. [로컬 제거군 smoke](pd500_validation/local_no_progress_smoke.json)

A100 제거군의 2.15 GB 복구 아카이브는 최종 파일 쓰기와 SHA-256 sidecar 게시 사이에 약 28분이 걸렸다. 다음 클러스터 실행기에서는 잡 SSD에서 아카이브를 생성하고 해시를 계산한 뒤 공용 경로로 한 번만 복사한다. 로컬에서는 동일한 보존 기준으로 봉인된 체크포인트를 링크해 Replay 복제를 피한다.

## 로컬 200K 본학습 시작

로컬 적용군 smoke도 2,500스텝과 4,948 업데이트를 완료하고 Actor·Replay·복구 해시 검증을 통과했다. 적용군은 30,085전이/초와 최대 GPU 7.36 GB, 제거군은 29,977전이/초와 7.59 GB였다. 사용자 허용에 따라 두 본학습을 동일한 RTX 5070과 런타임에서 순차 실행한다. GPU 학습량은 군당 200,000 vector steps와 819,200,000 transitions로 유지한다. [로컬 적용군 검증](pd500_validation/local_progress_smoke.json)

2026-12-03 22:04:10 KST에 독립 프로세스를 시작했다. 순서는 제거군 200K → 적용군 200K → Native와 Sim2Sim Base-only 평가다. 로컬 GPU를 공유하므로 25K 체크포인트 개발 평가는 두 본학습 종료 이후에 실행한다. 학습이 실패하면 다음 군이 실행되기 전에 파이프라인이 멈춘다. 소스 SHA-256은 `39327cb39256536798a68bbd1ddd59a6c1826d7712a6ef9fbfaed00d3152b0da`다. [로컬 실행 출력 위치](#로컬-원본) · [실행기](../../../server/run_pd500_local.sh)

A100에서는 두 smoke를 완료했다. 두 200K 본학습과 정책 평가는 워크스테이션에서 실행했다.

22:05:38 KST에 로컬 감소율 제거군 본학습의 500스텝, 2,048,000수집 전이, 948회 learner 업데이트와 100만 전이 Replay를 확인했다. 실제 본학습 인자는 seed 42, 4,096환경, 0.5 ms, 200K이며 초기 체크포인트 입력이 비어 있었다.


## 최종 Base-only 평가 완료

2026-12-04 14:33 KST에 두 군의 Base-only 평가를 마쳤다. 두 Scratch 학습은 각각 200,000스텝, 819,200,000전이, learner 업데이트 399,948회로 완료했다.

| 평가 지표 | 감소율 제거군 | 감소율 적용군 |
|---|---:|---:|
| Native 대표 / 경계 / 복합 외란 안전 | 35/35 · 56/56 · 320/320 | 35/35 · 56/56 · 320/320 |
| Native 대표 주행 최소 기준 | 24/27 | 21/27 |
| Native 복합 외란 주행 최소 기준 | 62/256 | 57/256 |
| Sim2Sim 대표 주행 최소 기준, impratio 1 / 100 | 24/27 · 24/27 | 24/27 · 23/27 |
| 최종 Base-only 판정 | FAIL | FAIL |

두 군 모두 정지, 300초 정지, 전진 후 정지, 후진 후 정지에서 최소 기준을 충족하지 못했다. Native의 주행 중 자세 변경 사례는 적용군도 최소 기준을 충족하지 못했다.

제거군 최종 Actor SHA-256은 `2ecc9161b53ec8f860dbb54b180badfa99b5fe4625e628dc4aec04c49134f492`다. [제거군 최종 보고서](pd500_local_main/evaluation/main-no_progress/report.json)

적용군 최종 Actor SHA-256은 `a6cb5e2f7a24819ae2223a173bcc51b8786759e086b26e167331a9bf6a7ab94b`다. [적용군 최종 보고서](pd500_local_main/evaluation/main-progress/report.json)

## 로컬 원본

Git의 실험 문서에는 채점 결과 JSON, timestep 비교 및 smoke 요약을 함께 보존한다. 원시 트레이스, 전체 실행 출력, 정책·Replay 체크포인트의 보존 위치는 아래와 같다. 경로는 실험을 실행한 `/home/kim/tita_ws/.pd500/tita_gluon_wbc_heading` 기준이다.

| 원본 | 상대 경로 |
| --- | --- |
| 본학습·평가 전체 출력 | `docs/exp/2026-12-03/pd500_local_main/pipeline.log` |
| 두 군의 평가 트레이스와 제어 입력 | `docs/exp/2026-12-03/pd500_local_main/evaluation/<group>/{native,sim2sim}/` |
| 두 군의 정책·Replay 체크포인트 | `docs/exp/2026-12-03/pd500_local_main/checkpoints/<group>/` |
| 동결 Actor의 timestep 비교 원본 | `docs/exp/2026-12-03/pd500_validation/strict/` |

새 체크아웃에서 소스 패키지를 재구성하려면 실험 manifest의 `local_reference`와 `local_initial`에 해당하는 동결 200K 체크포인트와 초기 상태를 실험 보존 위치에서 준비한다. 패키징 시 동결 Actor SHA-256을 검증한다. 기존 포장 입력은 `server/pack.py`에서 확인할 수 있다. [실험 manifest](../../../server/experiments/history_pd500_scratch.json) · [패키징 코드](../../../server/pack.py)
