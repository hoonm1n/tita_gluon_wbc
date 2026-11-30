# TITA Height 후속 실험

- 실행 도메인 · `TRAINING_SIM`, `VALIDATION_SIM`, `DESKTOP_DRY_RUN`
- 기준 정책 · B0 `flat_roll_pitch_height/model_85000`, SHA-256 `011c043642752e3e4adc51f8d401d9dbbce8a9d2d98948f813358fde6eb893a5`
- 실험 브랜치 · `agent/codex/posture-height-phase1`
- 비교 및 승격 규칙 · [후속 실험 규약](protocol.md) · [Phase 1 결과](../posture_height_phase1/phase1_report.md)
- 실행·계측 `PASS` · 후보 승격 `FAIL` · 독립 보류 및 실기 성능 `NOT_TESTED`

**새로 학습한 두 L2 가중치와 Huber, 원래 보상의 두 대조군 모두 개발 평가에서 보호 기준을 위반했다.** `−25` L2는 가장 큰 주행 Height 개선을 보였지만 후진 속도와 전환 후 정지를 잃었다. Huber는 일부 곡선 Height를 더 개선했으나 곡선 다축과 정지에서 회귀가 커졌다. 채택 결과는 동결 B0 유지다. [10k Height 비교 그림](analysis/height_comparison.png) · [전체 S1 점수](analysis/screen.csv)

## 기존 5k 및 원래 보상 재현

D0는 기존 5k 네 개를 각 solver의 23조건 전체와 Native 23조건에서 평가했다. 기록돼 있던 5개 중간 조건도 동일 실행으로 재생했다. 모든 5k 후보에 속도·정지·자세·경로 보호 위반이 있었다. 5k에서 Height가 먼저 개선된 경우도 이득과 함께 속도 또는 정지 성능을 유지하지 못했다. 아래 Height는 공통 6조건의 동일가중 50–60초 MAE다. [S1 점수](analysis/screen.csv) · [조건별 위반](analysis/gate_failures.csv)

| 정책 | 기본 Sim2Sim, mm | 대체 Sim2Sim, mm | Native, mm |
|---|---:|---:|---:|
| 원본 B0 | 42.78 | 28.09 | 20.76 |
| B1 5k | 30.72 | 21.47 | 13.69 |
| H1 5k | 23.53 | 8.38 | 8.23 |
| H2 5k | 14.97 | 6.35 | 5.62 |
| H3 5k | 10.72 | 5.25 | 4.97 |

동일 관측 교차 추론은 B0와 8개 학습 체크포인트의 ONNX를 사용했다. 두 solver에서 5개 실패 관련 조건의 관측을 샘플링하고 각 actor의 출력과 바퀴 공통·차동 신호를 저장했다. 각 정책이 자신의 관측을 다시 입력받았을 때 저장된 action과 일치하는지도 확인했다. [교차 추론](analysis/cross_observation.csv)

C1 seed 43의 10k는 19,948 learner update까지 완료했다. 기본 solver에서 정지 선속도 MAE는 1k에 거의 0, 2.5k에 0.100 m/s였고, 같은 2.5k의 곡선 다축 `vx` MAE는 0.141 m/s였다. 10k의 핵심 주행 Height MAE는 기본/대체 solver 13.45/11.50 mm까지 낮아졌다. 반면 seed 42 B1 10k는 48.39/36.91 mm였다. **원래 보상으로도 seed와 checkpoint 시점에 따라 Height의 변화 방향이 크게 달랐다.** 우곡선 높이 조건의 `vx` 회귀와 대체 solver의 전환 후 정지 변위 악화는 두 seed에서 반복됐다. 10k의 지속 정지 drift는 seed 42에 집중됐다. [C1 학습 로그](train/C1_s43.log) · [초기 체크포인트 추종표](analysis/early_tracking.csv) · [학습 설정 및 해시 감사](analysis/audit.json)

## 동일 전이 보상과 명령 노출

고정 정책 5개에 개발 seed 2개를 사용했다. B0/B1/H2/H3는 원래 20초 학습 명령 분포와 DR, H1은 고정 후진 명령의 진단 조건이다. 매 실행은 256환경×1,000틱이고 모든 환경의 보상·종료·명령, 최초 16개 환경의 연속 관측·action·GT·정지 기준점·관절·접촉을 저장했다. 같은 초기 seed에서 시작했으며 정책에 따른 종료 이후의 재표본은 달라질 수 있다. [연속 전이](diagnostics/) · [운전조건별 노출](analysis/exposure.csv)

- B0와 B1 재생의 2개 seed에서 원래 보상 스트림으로 재계산한 분모는 `2.11–2.16`, 부모 분모는 `4.7011`이었다. 같은 2,048개 전이와 같은 다음 action·target critic·entropy에 두 분모를 대입했을 때 projected target 평균 차이는 `0.0455–0.0483`이었다. 이 비교는 분모의 영향을 격리한다. 학습 중 성능 차이는 C2 폐루프로 판단한다.
- B0·B1 재생의 동일 분모, 동일 `w=-25` Huber는 20 mm 미만의 Height 비용을 수치 오차 범위에서 보존했다. 50 mm 이상 평균 비용은 L2 대비 약 57–62% 감소했다. B0의 큰 오차 층에서 projected target 평균 변화는 약 `+0.0010–0.0014`였다. normalized L2의 제곱항은 모든 표본에서 기존 L2와 일치했다. L1 및 두 지수형은 동일 batch에서만 비춰 봤다. [2,048행 동일 batch 분석](analysis/real_batch_targets.csv)
- B0에서 0.37 m 이상의 자세 요청이 있는 전진 좌우 곡선 구간 중 세 자세가 모두 적용 목표에 도달한 뒤 3초를 채운 비율은 두 seed에서 약 63–68%였다. 높은 자세의 순수 직진·회전 구간은 seed별로 일부 1–9개에 불과했다. 대표 곡선 실패를 plateau 노출 부족만으로 설명하기 어렵고, 순수 직진·회전의 희소 층에는 추가 표본이 필요하다.

## 구현 및 검증

기존 85k와 Phase 1 코드·실험 파일을 보존하고 `test/`에 실험 래퍼를 추가했다. 원본 환경과 학습 설정을 불러오고 실험 인자로 지정한 항만 변경한다. Native 공칭 평가에는 물리 틱별 관절 effort와 접촉 계측을 추가했다. 재구성한 preclip PD를 clip한 값은 실제 MuJoCo 관절 effort와 대조한다. 기존 Sim2Sim 실행기는 그대로 사용했다.

- CPU/CUDA에서 normalized L2 동등성, Huber 값과 경계 기울기, 3-step의 실제 종료·timeout 처리를 확인했다. [수치 및 경계 검사](preflight/contracts.log)
- 기존 관측·learner 로깅 검사에서 동일 2,048행 batch와 CPU/CUDA RNG를 사용한 off/off/on 비교의 206개 tensor 차이는 모두 0이었다. 최초 실행에 CuBLAS 결정론 workspace 변수가 빠져 중단됐으며 해당 변수를 적용해 검사를 통과했다. 별도로 수행한 전체 GPU 학습과 동일 batch 검사의 결정론 범위는 다르다. [동일 batch 진단](preflight/logging_parity_deterministic/paired_update.json)

## W1 · Height 가중치 −25

| 체크포인트 | 기본 Sim2Sim, mm | 대체 Sim2Sim, mm | Native, mm |
|---|---:|---:|---:|
| W1 5k | 16.64 | 12.16 | 11.69 |
| W1 10k | 13.16 | 11.36 | 9.27 |

10k는 동결 B0보다 세 도메인에서 55–69%, 같은 seed·budget의 B1보다 각각 35.24/25.54/22.50 mm Height 오차가 줄었다. 기본 solver의 곡선 높이는 7.68 mm, 곡선 다축은 20.70 mm, 정지 0.37 m는 0.53 mm였다. 대표 높이 목표는 만족했다. 개별 Height 보호는 기본 solver 우회전과 대체 solver 전진에서 위반했다.

후진 높이 조건의 선속도 MAE는 B0 기본/대체 solver 및 Native에서 0.0087/0.0024/0.0025 m/s였고 W1에서 0.1096/0.1123/0.1121 m/s가 됐다. 양방향 전환 중 mirror의 마지막 정지 최종 변위는 기본 solver에서 0.015→2.059 m였다. W1은 개발 선별에서 탈락했다. 규약대로 높이 가중치 `−15` 한 점을 추가해 약한 가중치에서의 보호 회복 여부를 확인한다. [W1 학습 로그](train/W1_s42.log) · [최악 속도 오차](analysis/worst_speed.csv) · [전환 지표](analysis/transitions.csv)

## C2 · 부모 return 전역 통계 계승

C1과 C2는 seed 43, 원래 보상 `(-10,-5)`, 동일 budget이다. C2는 부모의 전역 mean/variance/count/max를 사용하고 환경별 누적 return은 0에서 시작했다. 100번째 step의 분모는 C1 3.818, C2 4.701이었다. 이후 두 실험 모두 새 전이에 적응했다. [C1 scale 로그](train/C1_s43/support.jsonl) · [C2 scale 로그](train/C2_s43/support.jsonl)

| 10k 비교 | C1 새 통계 | C2 부모 전역 통계 |
|---|---:|---:|
| 핵심 Height MAE, 기본 solver | 13.45 mm | 29.80 mm |
| 핵심 Height MAE, 대체 solver | 11.50 mm | 20.67 mm |
| 핵심 Height MAE, Native | 10.09 mm | 13.15 mm |
| B1 두 seed에서 공통 위반한 `vx` 셀의 평균 MAE | 0.0593 m/s | 0.0844 m/s |
| 같은 방식으로 선택한 `wz` 평균 MAE | 0.0935 rad/s | 0.0418 rad/s |
| B1 두 seed의 공통 정지 위반 셀 평균 변위 | 0.0558 m | 1.4920 m |

`vx` 평균은 운전조건·도메인 7개, `wz`는 7개, 정지는 최대·최종 변위를 포함한 7개 비교 셀의 평균이다. 대체 solver에서 높이 명령을 준 후진의 yaw MAE는 0.1130→0.0503 rad/s로 개선됐다. 반면 대체 solver의 mirror 전환 후 최종 변위는 0.0453→1.6377 m로 늘었다. 부모 통계 계승이 이 seed에서 일부 오차에 영향을 줬지만 속도·정지 보호를 동시에 회복하지 못했다. 기준 초기화는 새 통계로 유지하고 C2 seed 42 확대를 생략했다. 이 대조는 normalizer 초기화의 영향을 시험했으며 warm-start 전체 퇴화의 원인을 하나로 확정할 수 없다. [C2 학습 로그](train/C2_s43.log) · [동일 seed S1 결과](analysis/screen.csv)

## W2 · Height 가중치 −15

| 체크포인트 | 기본 Sim2Sim, mm | 대체 Sim2Sim, mm | Native, mm |
|---|---:|---:|---:|
| W2 5k | 14.73 | 9.67 | 8.63 |
| W2 10k | 26.33 | 14.87 | 10.67 |

W2에서는 두 budget 사이에 세 도메인 모두 Height 오차가 증가했다. 5k 정지 높이 MAE는 기본 solver 17.43 mm였고 정지 `vx` MAE도 약 0.065 m/s였다. 10k 기본 solver의 곡선·곡선 다축 Height가 각각 61.17/58.46 mm로 50 mm를 넘었다. 높이 명령이 있는 곡선의 `vx` MAE는 0.033→0.117 m/s였다. 두 budget 모두 보호 기준을 위반해 사전 분기에 따른 가중치 추가 탐색을 종료했다. [W2 학습 로그](train/W2_s42.log) · [조건별 지표](analysis/tracking.csv)

## 관측 복원 진단

B0의 두 개발 seed를 번갈아 학습과 검사로 사용했다. 38차원 actor 입력에 ridge 선형 회귀를 적용해 보상 계산 시점의 GT Height·선속도를 복원했다. 명령만 사용한 회귀도 같은 분할에서 계산했다. 곡선 Height RMSE는 명령만 사용했을 때 26–27 mm, 전체 관측 선형 모델은 11–15 mm였다. 전체 관측 선형 모델의 곡선 `vx` RMSE는 0.164–0.186 m/s였다. 이차 항을 추가하면 한 분할의 곡선 높이는 개선됐지만 곡선 속도와 정지는 두 분할에서 모두 악화됐다. Actor가 사용할 수 있는 순간 관측에 높이 정보가 일부 있으며 간단한 복원 모델에서 속도 추정 오차가 남았다. 관측과 보상 시점 사이에 한 제어 틱 내 차이가 있으며, 이 결과의 단순 회귀 성능으로 관측 한계나 Oracle 폐루프 효과를 확정할 수 없다. [관측 복원 CSV](analysis/observation_probe.csv)

## P2-H · 동일 계수의 L2와 Huber

W1과 P2-H는 `H=-25`, `O=-5`, seed 42, 같은 85k 초기화, 새 normalizer, 같은 5k/10k 저장 지점을 사용했다. Huber 기준 오차 20 mm를 두고 환경 Height 항의 함수만 변경했다. [실효 설정 차이와 정책 해시](analysis/audit.json) · [Huber 실행 로그](train/P2H_s42.log)

| 체크포인트 | 기본 Sim2Sim, mm | 대체 Sim2Sim, mm | Native, mm |
|---|---:|---:|---:|
| P2-H 5k | 24.56 | 15.21 | 13.24 |
| P2-H 10k | 24.83 | 14.69 | 14.51 |
| W1 L2 10k | 13.16 | 11.36 | 9.27 |

- **Height** · Huber 10k의 평균 MAE는 B0보다 30–48% 낮았고 같은 seed와 budget의 B1보다 17.26–23.56 mm 낮았다. W1과 비교하면 세 도메인 모두 악화됐다. 기본 solver의 곡선 높이 단독은 W1 7.68→Huber 3.93 mm였지만, 곡선 다축은 20.70→64.46 mm가 됐다.
- **속도와 정지** · 기본 solver 곡선 다축의 B0→Huber `vx` MAE는 0.024→0.142 m/s, `wz`는 0.032→0.106 rad/s였다. 정지 최대 변위는 B0 0.717→Huber 4.268 m였다. Huber의 기본 solver 곡선 다축에서 최대 관절 포화율은 약 0.0083%였고, 정지 포화율은 0이었다. Native에서도 정지 선속도 MAE 약 0.075 m/s가 관측됐다. [속도·정지 및 구동 검증](analysis/gate_failures.csv) · [물리 틱 계측](analysis/actuation.csv)
- **자세와 learner** · 기본 solver의 Roll 명령축 평균 MAE는 0.60°로 개선됐으나 Pitch는 3.95°로 B0와 비슷했고, 일부 개별 조건 보호 기준도 위반했다. 10k learner 분모는 L2 4.96, Huber 10.20이었다. 같은 초기화에도 실제 수집 궤적과 return 통계가 달라질 수 있음을 관측했다. 이번 신규 5개 군에서 기록한 support 밖 확률질량의 최대는 약 `2.26×10⁻⁹`였다. [학습 신호](train/P2H_s42/support.jsonl) · [자세 축별 점수](analysis/screen.csv)

## 종료 판단과 남은 가설

속도·정지 보호를 통과한 조건부 승격 정책은 0개다. 추가 자세 가중치, 다중 seed 승격, 보류 S2–S4는 통과 정책을 전제로 둔 분기였다. 결과 범위는 85k warm start와 등록한 5k/10k 예산, `−15`·`−25` L2 및 `−25` Huber의 seed 42 비교와 원래 보상의 seed 43 대조다.

다음 연구의 우선순위는 **정지의 상태 추정과 제어가 실제로 어떤 속도·변위를 구별하는지 검증하는 것**이다. 정지 drift는 원래 보상에서도 나왔고, Huber에서 재현됐으며, 토크가 포화되기 전에 발생했다. 명령 노출 자료에서는 대표 곡선이 세 자세 목표에 도달한 후 충분히 유지되는 표본이 있었고, 짧은 선형 복원에서 곡선 선속도 오차가 남았다. 이 두 결과를 근거로 우선 GT `vx` 한 채널과 같은 차원의 0 채널을 비교하는 좁은 Phase 3 실험을 제안한다. 조건별 센서 시각을 먼저 정렬하고, 정지 중 바퀴 기반 추정과 고정 월드 기준점의 차이도 계측한다. 유효한 Oracle 대조에서 이득이 나타날 때 IMU·encoder 기반 추정을 평가한다. 높은 자세의 순수 직진·회전 노출은 표본이 적어 D1 판단을 보류한다. 물리 제약이나 목적별 gradient 충돌의 설명에는 별도의 증거가 필요하다.

신규 10k 학습 5회의 실측 합계는 약 45분, 환경 전이는 204.8M, learner update는 99,740회였다. 각 학습의 원래 checkpoint 및 설정은 기존 학습 경로에 저장했다. 해시와 경로는 감사 manifest에서 확인할 수 있다. 실행 설정, W&B offline ID, 진단 로그와 평가 원자료는 로컬에 보관한다. [학습 로그](train/) · [W&B offline](../wandb/) · [최종 설정·평가 감사](analysis/audit.json) · [평가 로그와 궤적](eval/)
