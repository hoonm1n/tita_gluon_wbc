# TITA 초기 물리·관측 검증

- 실행 도메인 · `DESKTOP_DRY_RUN`, `VALIDATION_SIM`
- 기준 · B0 `model_85000`, Actor SHA-256 `011c043642752e3e4adc51f8d401d9dbbce8a9d2d98948f813358fde6eb893a5`
- 증거 상태 · B0 재현 계약 `PASS`, 강건 운용 지도 및 속도 추정 `SUSPICIOUS`, 통합 학습·실기 `NOT_TESTED`
- 브랜치 · `agent/codex/posture-height-phase1`

## Phase 0 · 기준선

`baseline_manifest.json`에 양쪽 작업 트리 revision, 역사적 학습 코드와 체크포인트 SHA-256, 기존 Sim2Sim 21조건 재채점, 대표 물리 로그 세 건을 기록했다. 속도 상대 기준과 잠정 절대 기준을 통과한 조건 수는 B0 21/19, H2 8/20, H3 6/11, V25 19/21이었다. V25의 제동 후 drift 실패와 같은 별도 채점은 그대로 적용한다.

| B0 원자료 | 관측 |
|---|---|
| 고자세 −0.8 m/s 후진 | 마지막 10초 속도 MAE 0.0087 m/s, 높이 3.0 mm, 양륜 접촉 100% |
| +0.8 m/s·+0.8 rad/s, Roll 10°·Pitch 5°·0.37 m | 같은 창 속도 MAE 0.0240 m/s, 높이 71.3 mm, 양륜 접촉 96.45% |
| 마찰 0.2에서 +1.2 m/s 요청 | 0.66초에 종료. 마지막 100 ms 양륜 접촉 0% |

## Phase 1 · 정적 평형·정상상태·전환

기존 36점 정적 평가의 30개 PD 평형 해를 재현했다. 교정 MJCF의 floating-base 관성·중력·코리올리 항, 바퀴 접점 Jacobian, 정규화된 PD 목표와 토크·속도 한계를 사용했다. 미해결점은 다중 시작 탐색의 결과다. 좁은 여유가 있는 지점과 B0의 동작 실패는 별도로 남겼다. [정적 원자료](static_equilibria.json) · [8개 기준점의 상태와 PD 목표](trim_pilot.json)

| 유효 마찰 | 검증 탐색점 | 이상적 정상상태 해 | 마찰 필요조건 위반 | 미해결 |
|---:|---:|---:|---:|---:|
| 0.2 | 64 | 35 | 13 | 16 |
| 0.4 | 64 | 48 | 1 | 15 |
| 0.8 | 64 | 50 | 0 | 14 |
| 1.6 | 64 | 52 | 0 | 12 |

같은 64개 Sobol 5축 표본을 마찰별로 평가했다. 고자세 후진, 다축 좌곡선, 마찰 0.2의 1.2 m/s **지속 직진**에서 정상상태 해를 찾았다. 저마찰 고속 곡선의 평면 가속도 하한은 4.5 m/s²로, 약 1.96 m/s²의 마찰 한계를 초과한다. 표는 유한 표본의 탐색 수율이다. [결합 명령 원자료](steady_region_screen.json) · [명령 투영 그래프](steady_region_screen.png)

기준 피드백은 CPU MuJoCo의 공칭 구형 접촉·`impratio=1`에서 선형화한 50 Hz LQR이다. 5 ms 적분과 8관절 PD·clip으로 별도 폐루프를 재생했다. 아래 수치는 시작 Pitch를 0.1° 바꾼 단일 rollout의 결과다.

| 전환과 조건 | 관측 |
|---|---|
| 고자세 후진 제동, 구형 `impratio=1` | 목표의 단순 보간은 1.86초·0.944 m. 가속에서 역산한 다리 목표와 jerk 제한을 사용하면 1.08초·0.443 m. 원통 조건의 두 번째 방법은 1.08초·0.444 m. |
| 같은 고자세 제동, 구형 `impratio=100` | 제동 확인 실패. 바퀴 토크 12 N·m clip에 도달했다. |
| 좌곡선을 유지하며 Roll·Pitch·Height 전환 | 구·원통의 `impratio=1`에서 4초 경로와 이후 10초 유지를 완료했다. 구형 `impratio=1`의 말기 높이 MAE는 약 1.2 mm. 구형 `impratio=100`은 3.335초의 base 또는 무릎 접촉으로 종료했다. |
| 마찰 0.2, +1.2 m/s에서 jerk 제한 제동 | 세 접촉 조건에서 약 1.46초·0.893–0.923 m. 저마찰 slip 최고치는 구형 조건에서 약 0.34–0.46 m/s였다. |

가속도별 정적 자세를 잇기만 하면 접촉·운동량 잔차가 생겼다. 전체 역동역학 재계산에서 고자세 제동은 58점 중 15점, 저마찰 제동은 78점 중 35점이 엄격한 모델 잔차를 만족했다. 다리 spline 재최적화는 고자세 제동의 최대 미보상 base 모멘트를 약 10.6→5.8 N·m로 줄였으나, 전체 잔차 통과점 수와 실제 제동거리는 개선하지 못했다. 따라서 이 경로를 배포 가능 지도에 넣지 않았다. [독립 피드백 원자료](feedback_braking.json) · [다리 궤적 최적화](feedback_refined_final.json) · [제동 곡선](braking_pilots.png)

기존 Sim2Sim 장면을 실제 설정 로더로 열어 같은 피드백을 적용했다. 구형 `impratio=1/100`의 고자세 후진 제동은 모두 1.08초·0.443–0.444 m였고, 곡선 자세 변경도 두 설정에서 14초를 완료했다. 간이 CPU 장면에서 바깥 Newton 반복 수 20→100만 바꿨을 때는 실패가 유지됐다. Line-search 반복 상한 10→50만 바꾸면 1.08초·0.444 m가 재현됐다. 즉, 이 제동 실패를 마찰비 설정 하나나 물리적 불가능성의 근거로 사용할 수 없다. 기존 Sim2Sim의 정상 로더·물리 모델을 비교의 기준으로 기록한다. [실제 Sim2Sim 장면 재생](feedback_sim2sim_scene.json)

실제 Native mjlab Warp에서도 동일한 피드백과 50 Hz 적용 명령을 사용했다. 공칭 세 전환이 모두 끝까지 유지됐으며, 고자세 후진의 제동은 **1.08초·0.45079 m**로 0.45 m 최소 요건을 약 0.8 mm 초과했다. 곡선의 말기 Height MAE는 1.17 mm였다. 기존 DR의 질량·관성·COM·모터 gain·지연을 켜고 마찰을 운전점 주변에서 다시 뽑으면 Hold 말기 5축 허용폭에 들어온 경우가 고자세 후진 **19/32**, 곡선 **13/32**, 저마찰 제동 **12/32**로 감소했다. 저마찰 5개 rollout에서 접촉·구동·지지 시간 중 적어도 한 기준이 위반됐다. 고자세 후진에서 0.45 m 이내 제동과 Hold 허용폭을 함께 충족한 경우는 11/32였다. 이 시험은 다중 물리 draw를 사용했으며 초기 상태 분포까지 탐색한 것은 아니다. [공칭 Native](feedback_native.json) · [Native DR 및 센서 계측](feedback_native_sensor_dr.json)

## Phase 2 · 센서 기반 추정과 이력 계약

Torch로 좌우 FK·rolling Jacobian, 센서 age/결측 처리, 21슬롯 환경별 ring, 9시점·312차원 Actor 입력을 구현했다. reset 행만 채우고 같은 tick의 중복 읽기는 이력 길이를 늘리지 않는다. 파일럿 추정은 해당 틱의 배포 가능 Actor 관측을 역스케일해 사용했다. GT 및 Critic의 무잡음 채널은 채점과 원인 대조에 사용했다.

| 보관 로그에서 양륜 접촉 구간 | 속도 RMSE | 높이 RMSE |
|---|---:|---:|
| Sim2Sim B0 고자세 후진 및 곡선 다축 | 0.0031–0.0033 m/s | 0.1–0.34 mm |
| Sim2Sim H3 곡선 다축 양 solver | 0.0054–0.0072 m/s | 0.48–0.59 mm |
| Native B0 두 seed, 기본 신뢰도 융합 | 0.339–0.348 m/s | 11.7–12.5 mm |
| Native B0, 과거 5틱의 관절각 기울기와 속도 평균을 추가 | 0.256–0.258 m/s | 10.3–11.0 mm |

같은 Native 틱의 좌우 속도 후보 평균은 원래 관측에서 0.279–0.283 m/s, 무잡음 입력 대조에서 **0.124–0.129 m/s** RMSE였다. 잡음 감소만으로는 0.08 m/s 진입 기준을 충족하기 어렵다. 양륜 접촉 플래그가 두 바퀴의 무미끄럼을 보장하지 않으므로 gyro·관절 속도의 시각 정합뿐 아니라 접촉 속도 잔차와 IMU specific force를 확인해야 한다. 저마찰 B0의 양륜 8표본은 오차 크기의 진단에만 사용한다. [기본 추정기](estimator_pilot.json) · [5틱 필터](estimator_filtered.json) · [무잡음 대조](estimator_noise_audit.json)

새 Native DR 재생에서 `robot/trunk_accel`을 정책 호출 직전에 저장해 rolling 추정에 결합했다. 세 전환의 유효 전체 구간에서 rolling 단독 RMSE는 0.111–0.123 m/s, 첫 인과 IMU 융합은 0.181–0.255 m/s였다. 현재 융합식은 관측 기준을 만족하지 못해 개별 파일럿으로 남겼다. 이어서 policy tick과 물리 틱 사이의 specific-force 적분, 자세 bias와 wheel-slip 혁신값을 분해해 비교해야 한다. 이 시험에서 가속도는 시뮬레이터 센서 값이며 실기 잡음과 지연은 계측하지 않았다. [Native 가속도 융합 재생](estimator_inertial.json)

## 진입 판정

- Phase 0 증거 동결을 완료했다. Phase 1은 정상상태 해와 일부 전환의 독립 재생까지 완료했다. 두 접촉 설정에 공통으로 검증된 5차원 지도, 시작상태별 제동 경로 및 불확실성 검증은 남아 있다.
- Phase 2는 차원과 시간표·초기화·결측 관련 단위 계약을 구현했다. Native 속도 추정이 사전 진입 기준을 충족해야 통합 governor의 상태 입력으로 사용할 수 있다. 가속도는 SDK 접근자가 있으나 정책 로그의 동기화된 계측값이 아직 없다.
- Phase 3–7에는 검증된 지도, 추정 신뢰도, C++·replay·ONNX 사전 시험이 필요하다. 이 실행은 통합 scratch 학습이나 실제 로봇 명령을 시작하지 않았다. 로컬에서 GSAI 설정을 확인했으며, 활성 SSH 제어 소켓은 없었다. 원격 실행·잡은 발생하지 않았다.

## 실행 검증

- 드라이버는 `test/dynamics_command_baseline.py`, `test/dynamics_command_physics.py`, `test/dynamics_command_rollout.py`, `test/dynamics_command_native.py`, `test/replay_dynamics_history_estimator.py`와 `test/replay_dynamics_inertial_fusion.py`에 있다. 기준선 script는 기존 파일 해시를 검증한다. 정상상태 screen은 `--boundary-samples 6`, 기존 장면 비교는 `--sim2sim-scene`, Native 복합 DR은 `--dr-draws 32`를 사용했다. 각 드라이버의 출력은 신규 경로에 저장한다.
- 회귀 검사에서 제동 jerk/가속도, 힘 평형·마찰, FK, 결측과 tick 정렬, 이력 wrap·부분 reset, 기존 정지 상태를 확인했다. **pytest 13개와 저장소 `agent-check.sh`가 통과했다.** [pytest 로그](pytest.log) · [저장소 검사](agent-check.log)

[통합 실행 계획](../../../plan/dynamics_aware_command_history_plan.md)
