# 정지 진단과 상태 계약 검증

도메인 · DESKTOP_DRY_RUN, TRAINING_SIM, VALIDATION_SIM  
브랜치 · agent/codex/posture-height-phase1  
기준 · B0 model_85000, Actor SHA-256 011c043642752e3e4adc51f8d401d9dbbce8a9d2d98948f813358fde6eb893a5

## ST0 · PASS

Phase 1~3의 보관 자료와 새 B0 제동 시나리오에서 총 92개 정지 요청 구간을 채점했다. 기본·대체 Sim2Sim 각각 34개, Native 24개다. B0의 전진·후진 및 좌우 곡선에서 10초 주행 후 정지하는 시나리오를 세 도메인에 추가했다. 기존 후보는 이 네 시나리오의 과거 원자료가 없어 공칭 정지와 기존 sequence를 비교했다. 새 시나리오의 기존 후보 결과를 보간하지 않았다. [채점 CSV](st0_stop_windows.csv) · [입력 해시](st0_manifest.json)

| 기본 Sim2Sim | 독립 제동 완료 | 완료까지 거리 | 완료 이후 최대 drift |
|---|---:|---:|---:|
| B0 공칭 시작 정지 | 0.20 s | 15 mm | 702 mm |
| B0 전진 → 정지 | 0.96 s | 256 mm | 20 mm |
| B0 후진 → 정지 | 1.44 s | 377 mm | 157 mm |
| B0 좌곡선 → 정지 | 1.34 s | 349 mm | 20 mm |
| B0 우곡선 → 정지 | 1.00 s | 270 mm | 15 mm |
| B0 mirror 마지막 정지 | 0.24 s | 6 mm | 29 mm |
| W1 mirror 마지막 정지 | 미완료 | — | — |
| V25 mirror 마지막 정지 | 0.24 s | 3 mm | 312 mm |

- W1 mirror에서는 20초 정지 요청 내내 기존 latch가 활성화되지 않았다. 마지막 2초 vx MAE는 0.1027 m/s였다. V25 mirror는 독립 제동 완료를 0.24초에 충족했고 마지막 2초 vx MAE는 0.0276 m/s였다. 바퀴 변위 관측은 0.30 m에 닿았다. 세 도메인 모두 W1 제동 미완료와 V25 제동 후 이동을 구분했다.
- B0 후진 제동거리와 시간은 기본 solver 377 mm/1.44초, 대체 solver 384 mm/1.44초로 비슷했다. 이후 최대 drift는 157 mm와 24 mm로 달랐다. 제동만 채점하거나 solver 평균만 내면 이 차이가 가려진다.
- 공칭 시작 정지는 제동 시간의 해석을 위해 별도 표시했다. 제동 확인은 처음 문턱을 통과한 뒤 연속 0.20초가 지난 시점이다. 이후 재이탈 시 기존 기준점을 보존하고 이벤트를 기록한다.

## ST1 · 상태 계약 및 통합 실험

- 50 Hz에서 Moving/Braking/Standstill을 갱신한다. 명시적 정지 요청 후 추정 평면속도·yaw rate가 0.20초 연속 정지 대역에 있으면 기준을 한 번 기록한다. 내부 누적과 출력 제한을 분리하고, 기존 종변위·heading 스케일에 정지 상태와 초과 변위 채널을 추가한다.
- 평지의 양륜 무슬립 가정으로 encoder 및 IMU 기반 몸체 속도를 계산한다. 두 바퀴의 추정 일치도와 상대 높이 차이를 신뢰도 대용으로 쓴다. 양륜 공통 슬립이나 실제 횡방향 위치 오차는 이 센서 조합으로 직접 측정되지 않는다. GT 위치는 고정 위치 보상과 독립 판정에 사용한다.
- NumPy/Torch 동일 상태 시계열, 속도 추정 방향, 부분 reset, dt=0, 0.30 m 초과 후 복귀, 신뢰도 저하 및 출발 테스트를 통과했다. 100-step warm 및 scratch 런이 체크포인트를 저장했다. warm 연기 체크포인트의 PyTorch–ONNX 최대 action 차이는 3.58×10⁻⁶이었다. Sim2Sim 체크포인트 배선 시험은 수정 입력을 실제 폐루프에 적용했다. 짧은 학습의 두 solver 후진 정지 2건은 base 접촉으로 중단됐다. 해당 시험은 학습 후보 채택용이 아니다. [상태 테스트](st1_unit.log) · [Native B0 기준선](st1_native_baseline.log) · [Sim2Sim B0 기준선](st1_sim_baseline.log) · [체크포인트 배선](preflight/)
- 저장된 S1의 Sim2Sim B0 23조건을 다시 사용하고 새 제동 조건 4개를 도메인별 추가했다. Native B0는 같은 27조건을 재생했다. ST2는 같은 입력 폭을 갖는 네 조합에서 원래 자세 가중치와 동일 warm-start 규칙을 사용한다. [학습 로그와 체크포인트](train/) · [평가 원자료](eval/)

B0 Native의 두 평가 배치(기존 23환경, 신규 27환경)는 초깃값과 첫 관측을 비교했다. 첫 Actor 관측은 정확히 같았으나 공칭 정지의 완료 이후 drift는 배치 간 차이가 있었다. 따라서 ST2의 Native 주 비교는 모든 군을 27조건으로 맞춘 새 B0를 사용한다. 기존 23조건의 역사적 결과는 원자료로 보존한다. 정지 관측의 속도 추정 검증은 준비된 짧은 warm-start 정책에서 두 solver의 독립 GT와 비교했다. 추정 일치 조건의 vx RMSE는 2.72–4.18 mm/s였다. 후진 종료 직전을 포함한 전 표본에서는 최대 14.81 mm/s였다. [속도 추정 검산](preflight/estimator_against_gt.log)

## ST2 · 네 군 완료, 정책 승격 FAIL

RTX 5070에서 seed 42 10k로 기존 기준, 고정 기준점 보상, 고정 기준점 관측, 두 처리 결합을 각각 학습했다. 각 군 40.96M 전이와 19,948 update다. 네 군 모두 54개 Sim2Sim 및 27개 Native 시나리오를 채점했다. 세 도메인에 걸친 통과 후보는 0개다. 기존 B0의 Actor 해시와 실효 200,000 update LR decay 설정을 확인했다. [채점표](analysis/st2_summary.csv) · [실효 설정과 checkpoint](analysis/st2_audit.json) · [중간 5k 정지 진단](diagnostics/st2_midpoint_stop.csv)

- 결합군에서 기본 solver 공칭 정지의 제동 후 최대 drift는 B0 702 mm에서 238 mm로 줄었다. 높은 자세 후진의 정상상태 yaw rate MAE는 0.0064→0.1069 rad/s로 증가했다. 대체 solver와 Native에서도 같은 조건의 yaw rate MAE가 약 0.103 rad/s였다. 결합군의 주행 Height 평균 개선은 관측됐으며 속도 보호선을 통과하지 못했다.
- 보상 단독군의 기본 solver 후진 제동은 B0와 같이 1.44초였고, 이후 최대 drift는 157 mm→3.92 m였다. 관측 단독군은 같은 조건에서 1.02초에 제동 완료로 분류됐으나 이후 1.32 m 이동했다. 제동 문턱 충족과 위치 유지의 분리 판정이 필요함을 재확인했다.
- 기존 보상·관측 대조군도 3도메인 모두 승격 실패했다. 두 새 채널의 초기 가중치는 0이며 24,957개 기존 관측에 대한 초기 정규화 action 최대 차이는 5.35×10⁻⁷이었다. 이 점검은 동일 입력 추론 계약이다. GPU 학습 전체를 38채널 과거 실행과 bitwise 재현한다는 근거로 사용하지 않는다. [초기화 검산](preflight/initial_embedding_parity.log)

ST1 통합 검증 후 네 warm-start 군이 모두 보호에서 탈락해 사전 등록한 scratch 조건이 성립했다. 동일 seed·입력 폭·학습량에서 원래 정지 계약과 결합 계약을 각각 무작위 초기화하고 85k 기준으로 평가한다. [Scratch 분기 로그](scratch_decision.log) · [학습 경과 및 결과표](stop_experiment_report.md)
