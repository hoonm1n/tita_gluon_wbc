# TITA History 기반 상태 추정 실험

- 실행 도메인 · `DESKTOP_DRY_RUN`, `TRAINING_SIM`, `VALIDATION_SIM`
- 브랜치 · `agent/codex/posture-height-phase1`
- 증거 상태 · Phase 1 200k 본학습·ONNX `PASS`. 대표 운용 및 복합 강건성 절대 최소 기준 `FAIL`. Phase 2 로컬 학습·재개·ONNX smoke `PASS`. 실기 `NOT_TESTED`.
- 비교 Actor · B0 SHA-256 `011c043642752e3e4adc51f8d401d9dbbce8a9d2d98948f813358fde6eb893a5`

## Phase 1

`flat_history`는 이력 297개와 정지 누적값 2개를 받는 Actor와 309차원 Critic을 사용한다. 배포 인코더와 gyro에서 정지 기준을 획득하며, 환경 GT는 고정 월드 위치·heading 보상 및 Critic에 사용한다. ONNX에 포함된 액션 gain은 Python/C++ 관측에서 역변환한다. 기존 액션 매핑을 적용한다.

| 확인 항목 | 결과 |
|---|---|
| 로컬 4환경 | 100 vector steps·182 learner updates. |
| 로컬 64환경 | 1,000 vector steps·1,934 learner updates. |
| 관측과 리플레이 | Python/C++ 320틱 동일 입력 대조, GT anchor 교체 시 Actor 불변, partial reset, timeout terminal history, n-step 할인, encoder gradient 통과. |
| 중단 복구 | 35에서 replay·learner를 복원해 45까지 이어 갔다. 업데이트 수 60→80. 시뮬레이터 episode는 재초기화했다. |
| ONNX | 256개 입력에서 PyTorch와 CPU ONNX Runtime 출력의 최대 차이 5.48×10⁻⁶. 초기 1,000스텝 모델은 Native와 Sim2Sim 폐루프에서 차체 접촉이 발생해 채점기에 실패로 기록됐다. |
| 데스크톱 C++ 빌드 | ROS 2 Jazzy의 4개 패키지와 `tita_node` 빌드 완료. 기존 GitHub 릴리스 URL이 404를 반환해 체크섬을 확인한 conda-forge ONNX Runtime C++ 1.19.2를 사용했다. SBC 지연은 `NOT_TESTED`. |
| GSAI 4,096환경 smoke | 잡 `1629155`, A100-SXM4-80GB 1장. 100스텝, 업데이트 148회, 관측·행동을 포함한 1M GPU replay 4.91 GB. 마지막 누적 처리량 45.4k 전이/초. 복구본과 W&B offline 로그 `36gqmuq3` 보존. |

GSAI smoke Actor SHA-256은 `e749a33261f8051fc4f1a236c3ffcdaa62fec30a67c64a5662ef5dd1b18c5bbd`다. 64환경 로컬 smoke Actor SHA-256은 `7a3a8dc966ea5d2c11d8b373c959caebb30db7ae790d97425b912beaea17fa57`이다. [클러스터 실행 기록](cluster_smoke/run.json) · [실험 설정](../../../plan/history_based_state_estimation_plan.md)

## 본학습 및 평가 진행

Phase 1 본학습 잡 `1629225`는 15:33 KST에 `RUNNING`으로 확인했다. 4,096환경, seed 42, 200,000스텝, 새 Actor·Critic·optimizer·replay를 사용한다. A100 1장, 4 CPU, 16 GiB RAM, 최대 8시간이다. smoke 처리량으로 수집·업데이트 시간은 약 5시간이며 저장·보존 시간은 별도다. 5k마다 평가 체크포인트와 25k마다 replay 복구본을 보존한다. 제출 스냅샷 SHA-256은 `3045109e92b2c7c77b275dc9b936608cebc3960d5394463a99499b7e524d1dc3`다. [Slurm 사용 이력](../../../../server/USAGE_LOG.md)

새 절대 채점기로 B0 공칭 3종을 동일 초기 상태에서 실행했다. 0.8 m/s 전진 후 제동거리 자체는 Native 0.287 m, Sim2Sim 약 0.257–0.260 m였다. 제자리 좌회전 잔류 평면속도는 Native 0.0209 m/s, Sim2Sim `impratio=1`에서 0.0060 m/s, `100`에서 0.1009 m/s였다. 이 수치는 기준선과 평가 경로의 확인 자료다. Phase 1과 Phase 2의 채택 판정에는 동결한 절대 기준을 적용한다. [Native 원자료](b0_native) · [Sim2Sim 원자료](b0_sim2sim)

## Phase 1 최초 개발 평가 · 5k

잡 `1629225`의 `model_5000` archive를 회수해 SHA-256을 검증했다. Actor SHA-256은 `3fa8d6da485f46879edb23ee98593e60bdd79438df0c171834b3d5371594a5dc`다. 이 checkpoint의 ONNX 최대 출력 차이는 5.25×10⁻⁶였다. [평가 규약](evaluation_manifest.json) · [체크포인트 설정](phase1_5k/model_5000/ddt.json) · [ONNX 검증](phase1_5k/export.log)

| 검증 환경 | B0 절대 최소 통과 | Phase 1 5k 절대 최소 통과 | Phase 1 5k 제자리 좌회전 잔류 평면속도 | Phase 1 5k 60초 정지 최대 변위 |
|---|---:|---:|---:|---:|
| Native | 3/8 | 1/8 | 0.0326 m/s | 1.321 m |
| Sim2Sim impratio=1 | 4/8 | 1/8 | 0.0276 m/s | 1.184 m |
| Sim2Sim impratio=100 | 1/8 | 1/8 | 0.0409 m/s | 1.140 m |

제자리 좌회전은 Phase 1 5k에서 세 환경 모두 최소 기준을 충족했다. 0.8 m/s 전진 제동은 0.92–1.10초, 0.236–0.293 m로 최소 허용값 이내였지만 정착 후 20초 최대 변위는 0.515–0.573 m였다. Sim2Sim `impratio=100`의 공칭 직진에서 관절 한계 초과 0.00101 rad가 기록됐다. 다축 곡선은 Height MAE 0.25–2.12 mm에 도달했지만 yaw·Roll·Pitch 오차가 남았다. 양 Sim2Sim의 정지 이력 채널은 약 1.14–1.19 m의 전진 방향 누적값을 전달했으므로, 이 초기 drift에는 정지 관측 값이 계속 공급된다는 사실을 확인했다. 현재 결과는 200k 예산의 2.5% 시점이다. [Native 채점](phase1_5k/native/absolute_scores.json) · [Sim2Sim 원자료](phase1_5k/sim2sim)

실행 manifest는 공유 학습기의 기본 LR 스케줄을 적용했다. 저장 설정의 감쇠 길이는 두 optimizer에 400,000 업데이트로 기록돼 있다. 이전 계획에서 참조한 B0의 감쇠 길이는 200,000이고 Actor는 learner 두 번마다 갱신된다. 현재 실행은 저장된 스케줄로 계속 학습하며 이후 checkpoint에 실제 설정을 함께 보존한다.

## Phase 1 본학습과 평가 판정

잡 `1629225`는 200,000 벡터 스텝, 819.2M 전이, 399,948회 유한 업데이트를 완료했다. 실행기 기록은 약 5시간 22분, 반환값 0이다. GSAI가 KST 20:53까지 40개 체크포인트와 최종 결과를 보존했다. W&B offline ID는 `tw24ijo4`다. 최종 Actor SHA-256은 `d45296d24d7f6d797617f01847747c8927c11ef96547dbb887239caf00fc7411`이다. 256개 입력에서 ONNX CPU 최대 액션 차이는 5.01×10⁻⁶이었다. `sacct`는 로그인 노드에서 접근이 거부되어 소요 시간과 종료 상태는 검증된 실행기 로그에서 확인했다. [학습 결과](phase1_200k/training_result) · [ONNX 검증](phase1_200k/export.log) · [GSAI 이력](../../../../server/USAGE_LOG.md)

로컬 워크스테이션으로 2.1 GiB 최종 체크포인트와 학습 결과를 모두 회수했다. 두 아카이브의 SHA-256이 일치했고 최종 체크포인트 안의 Actor·Critic·Target Critic·optimizer·정규화기·replay·RNG 복구 파일을 확인했다. 평가에 사용한 Actor는 보존된 학습 결과의 SHA-256과 먼저 대조했다. [체크포인트](phase1_200k/model_200000.tar.gz) · [회수 검증](phase1_200k/final_archive_verification.txt)

학습 전에 동결한 시나리오·절대 기준·채점기의 SHA-256을 재확인했다. 대표 35개 조건은 같은 시나리오, 물리 초기 상태, 평가 seed 84379를 사용했다. 아래 수치는 조건당 모든 정착·추종·정지·안전 게이트를 통과한 수다. 200k 정책은 세 환경 모두 공칭 안전성 35/35를 충족했다. [공통 채점 및 정지 궤적](phase1_200k/assessment.json)

| 환경 | B0 최소 / 목표 통과 | 200k 최소 / 목표 통과 | 200k 60초 / 300초 공칭 정지 최대 변위 |
|---|---:|---:|---:|
| Native | 10 / 1 | 19 / 14 | 0.020 / 0.024 m |
| Sim2Sim `impratio=1` | 11 / 1 | 18 / 6 | 0.849 / 2.540 m |
| Sim2Sim `impratio=100` | 7 / 1 | 15 / 4 | 0.951 / 2.610 m |

200k의 0.8 m/s 전진 제동은 0.54–0.58초, 0.165–0.183 m였다. 제동 후 20초 drift는 Native 0.025 m 및 Sim2Sim 0.448–0.623 m였다. 200k의 다축 좌곡선 Height MAE는 세 환경에서 4.6–9.2 mm였다. Sim2Sim 같은 조건의 B0 Height MAE는 각각 약 71 mm였다. 155k·180k·195k·200k의 개발 점수는 Native 5·4·4·3/8, Sim2Sim 1에서 3·4·4·4/8, Sim2Sim 100에서 3·4·4·2/8이었다. 평가용 archive를 회수할 때 150k·175k에 가장 가까운 replay 미포함 시점인 155k·180k를 사용했다. 훈련 수익도 후반에 큰 증가가 없어, 장시간 정지 문제를 단순한 학습 연장으로 해결할 근거가 부족하다. 이후 두 Phase의 후보는 동일 절대 기준으로 비교한다. [정지 변위 그래프](phase1_200k/stop_drift.png) · [후반 개발 평가](phase1_200k/development)

복합 DR에서 대표 5개 조건마다 64회 시행했다. 320회 모두 안전 조건을 충족했고, 64/64일 때의 단측 95% 신뢰하한은 95.43%다. 절대 최소 운용 기준은 정지 0/64, 전진 11/64, 높은 자세 후진 13/64, 좌회전 후 정지 0/64, 복합 곡선 1/64였다. 센서·외란 단독 시험에서도 공칭 정지 기준은 각각 0/64와 3/64였다. 조건별 안전과 절대 최소 운용 성능은 별도로 판정한다. 경계 56개에서 200k는 세 환경 모두 안전 56/56, 최소 운용 기준 7/56(Native), 4/56·3/56(Sim2Sim)였다. [DR 원자료](phase1_200k/robustness) · [경계 시험](phase1_200k/sim2sim_edge)

### 정지 Sim2Sim 격차

Native의 armature는 0, Sim2Sim 원본 MJCF의 값은 0.010 kg·m²였다. 고정 Actor·초기 상태·명령으로 Sim2Sim의 관절 armature만 0으로 바꿨다. 60초 공칭 정지 최대 변위가 두 solver에서 각각 0.849→0.019 m 및 0.951→0.019 m였고 300초 정지는 각각 2.540→0.019 m 및 2.610→0.019 m였다. 전진 제동 후와 좌회전 정지 후의 20초 변위도 0.005–0.017 m였다. 600초 리모컨 시퀀스의 두 solver 모두 안전 조건은 충족했고 전체 절대 운용 조건에는 미달했다.

0.010 kg·m²를 다시 설정하고 `mj_setConst`를 동일하게 호출한 대조군은 원본 60초 정지 궤적을 재현했다. Solver·접촉 설정만 바꿨을 때 `impratio=1` 정지 변위는 약 0.85 m였다. 바퀴만 0으로 낮추면 공칭 정지는 0.086·0.019 m, 다리만 낮추면 0.784·0.906 m였다. 바퀴의 회전 관성이 가장 큰 민감 요인이었다. Native에서도 바퀴 armature만 0→0.010으로 올렸을 때 60초 정지 변위가 0.020→0.695 m로 늘었다. 공칭 Sim2Sim에서 정지 보정 입력으로 쓰인 엔코더 변위가 60초 끝에 0.872–1.079 m까지 누적돼, 보정값을 받는 상태에서도 drift가 지속된다는 점을 확인했다. 실제 모터와 전달계의 등가 armature는 미계측이다. 원본 Sim2Sim 결과가 채택 판정의 기준이며, 0으로 변경한 실험은 민감도 진단이다. [민감도 그래프](phase1_200k/armature_sensitivity.png) · [Sim2Sim 1](phase1_200k/armature_sweep_1) · [Sim2Sim 100](phase1_200k/armature_sweep_100) · [Native 확인](phase1_200k/native_armature)

### Latent와 Phase 2 설계 근거

고정 정책의 공칭 Sim2Sim에서 명령 유형 전체를 holdout하고 반대 solver로 교차검증했다. 추론 시각의 관측을 직전 물리 구간 끝 GT에 붙였다. 전환 구간 묶음에서 body `v_x` 복원 RMSE는 현재 관측 0.071–0.076 m/s, 9프레임 이력 0.024–0.027 m/s, 명령을 뺀 9프레임 IMU·엔코더·이전 액션 0.012–0.013 m/s, RL latent 단독 0.457–0.480 m/s였다. 이 묶음의 Height RMSE는 현재 1.1–1.7 mm, 이력 0.9–1.1 mm, latent 단독 16.2–16.4 mm였다. 선형 probe는 제한된 두 공칭 시뮬레이션에서만 얻은 결과다. 상태 추정기는 공유 latent와 별도의 proprioceptive history 입력을 함께 사용하도록 설계했다. [교차검증 원자료](phase1_200k/latent_probe.json)

## Phase 2 준비

Phase 2는 `flat_history_estimator` 태스크로 299/309 입력과 8개 액션을 유지한다. Actor에 4개 추정값을 내부에서 연결하고, 4개 GT 라벨은 현재 시점 Critic 입력에서만 읽는다. SAC와 Huber 보조 손실은 하나의 Actor optimizer에서 갱신한다. 보조 손실은 숫자로 추정기를 감독하고, SAC는 공유 인코더로 전달된다. 배포 추정기 출력은 학습 시 Actor의 SAC gradient에서 분리했다. 두 armature 그룹을 0–0.010 kg·m²로 환경별 독립 추첨한다. 이 범위는 두 시뮬레이터를 아우르는 검증 대상으로 설정했다. 보상과 명령 분포, 40초 episode는 Phase 1 설정을 유지한다. [Phase 2 확정 설계](../../../plan/history_based_state_estimation_plan.md) · [잡 manifest](../../../../server/experiments/history_estimator.json)

64환경에서 1,000스텝·1,982회 업데이트를 수행했다. Actor SHA-256은 `9e0a023fbfe766bd8a44c9b7302e2b8167aaa3f490b9db97be74170d874fd1ea`다. 로컬 같은 실행 복구는 1,010스텝·2,002회 업데이트까지 검증했다. ONNX 256개 입력에서 PyTorch–ONNX 최대 차이는 4.53×10⁻⁶였다. 두 Sim2Sim에서 smoke 정책은 정지 평가의 안전 기준을 통과하지 못했다. 조기 smoke는 학습 및 배포 인터페이스의 건전성을 확인하는 데 사용했다. [로컬 학습](phase2_smoke/train.log) · [ONNX](phase2_smoke/export.log) · [복구](phase2_smoke/resume.log)

제출 스냅샷 SHA-256은 `0fe6b54f249d43171620de5de7608d3dbad3fe42d40ad35f3882a6f8114684c3`이다. 새로 푼 로컬 스냅샷은 50스텝·82회 업데이트를 완료했다. GSAI smoke 잡 `1634291`은 A100-80GB에서 4,096환경, 100스텝, 148회 업데이트를 완료했다. GPU replay 1M의 크기는 4.91 GB였고 마지막 25스텝 구간은 벡터 스텝당 0.0963초였다. GSAI smoke Actor SHA-256은 `bf24f7a3fa73846868e1a255c193dd4e1b3e047f0aa197072d2b908d970245cd`다. 해시를 대조한 Actor의 ONNX 최대 차이는 6.44×10⁻⁶였다. W&B offline ID는 `riulg1ql`이다. 워크스테이션 단일 스레드 ONNX 추론 P95는 Phase 2 로컬 smoke에서 0.111 ms였다. SBC의 센서·스케줄러·구동을 포함한 타이밍은 별도다. [GSAI smoke](phase2_smoke/cluster/extracted/run.json) · [GSAI ONNX](phase2_smoke/cluster/export.log) · [추론 시간](phase2_smoke/inference_timing.json)

Phase 2 독립 scratch 본학습 잡 `1634320`은 KST 21:31에 제출했고 21:33에 `n80`에서 `RUNNING`을 확인했다. A100-80GB 1장, 4 CPU, 16 GiB, 최대 8시간을 요청했다. seed 42, 4,096환경, 200,000스텝이며 Phase 2 smoke의 정상 종료에 의존한다. [초기 상태](phase2_smoke/main_status_initial.txt) · [잡 사용 기록](../../../../server/USAGE_LOG.md)
