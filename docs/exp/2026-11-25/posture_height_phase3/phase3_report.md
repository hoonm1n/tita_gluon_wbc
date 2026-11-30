# TITA Phase 3 · 몸체 전후속도 관측 실험

- 실행 도메인 · `TRAINING_SIM`, `VALIDATION_SIM`, `DESKTOP_DRY_RUN`
- 기준 Actor · B0 `flat_roll_pitch_height/model_85000`, SHA-256 `011c043642752e3e4adc51f8d401d9dbbce8a9d2d98948f813358fde6eb893a5`
- 브랜치 · `agent/codex/posture-height-phase1`
- [사전 실험 규약](protocol.md) · [공통 평가 규약](../../2026-11-24/posture_height_improvement_plan.md) · [Phase 2 보고서](../../2026-11-24/posture_height_followup/followup_report.md)

## 정지 기준점과 후진 재분석

높은 자세의 후진에서 기존 W1의 평균 바퀴 목표·실제 회전은 각각 −9.834·−9.833 rad/s였다. B0 바퀴 목표는 −8.555 rad/s였다. W1의 평균 몸체 속도는 −0.910 m/s로 명령 −0.8 m/s를 넘어섰고, 저장된 평지 궤적에서 longitudinal slip은 거의 0이었다. mirror 전환 마지막 정지에서도 W1은 바퀴 목표와 실측 약 −1.107 rad/s, 몸체 속도 −0.102 m/s를 마지막 10초에 유지하며 2.059 m 이동했다. 해당 구간 내내 정지 latch가 활성화되지 않았다. [D0 수치](analysis/d0_sim.csv) · [전환 궤적](analysis/sim100_sequence_mirror.png)

Native 학습 분포의 저장 전이에서는 고정점에서 0.10 m 이상 이동하는 동안 보상 기준점 오차가 0.02 m 미만이고 그 기준점이 0.08 m 이상 이동한 예가 두 B0 seed에 각각 3·4 구간 있었다. B1·H2·H3에서도 관측됐다. 이는 현재 정지 기준점이 실제 고정 월드 위치와 벌어질 수 있음을 보여 준다. 학습 중 보상 기준점 이동이 W1의 S1 전환 실패를 유발했는지는 이 자료에서 판별할 수 없다. [Native 기준점 자료](analysis/d0_native_anchor.csv) · [시각별 비교](analysis/d0_timing.csv)

## 실험과 비교 계약

- Z25는 Actor 39번째 채널에 0을, V25는 현재 `base_link` 몸체 x축의 실제 선속도(m/s)를 받는다. 두 군은 seed 42의 같은 85k 부모에서 시작했으며 높이 L2 −25, 자세 −5, 4,096환경, 10k vector step, replay 1M, batch 2,048, 3-step, LR decay 200k update를 적용했다. Critic 관측 42개와 action 출력 8개를 사용했다.
- Actor 새 입력 열을 0으로 초기화하고 기존 가중치와 BatchNorm 통계를 복사했다. 부모 Critic·target·temperature를 복원하고 optimizer·replay·return 정규화 통계는 새로 시작했다. Native는 관측 계산 시점에서, Sim2Sim은 정책 호출 직전에서 속도를 읽었다. Sim2Sim은 두 군 모두 B0로 기동한 뒤 해당 후보로 전환했다. 39채널 번들은 실험 어댑터와 함께 사용하도록 기록했다.
- B0는 기본 solver 정지와 대체 solver 높은 자세 후진에서 관측·action·물리 궤적을 정확히 재현했다. Native는 저장된 물리 draw와 기존 38개 초기 Actor 채널을 대조했다. 초기 1,617개 입력에서 38→39 PyTorch 동등성이 2×10⁻⁶ 범위였고 ONNX 최대 차이는 3.25×10⁻⁶으로 기존 export 허용치 이내였다. 최초 ONNX 검사에서는 PyTorch와 같은 더 엄격한 허용치를 사용해 실패했고 저장소 공식 export 허용치로 원인과 결과를 확인했다. [B0 재현](preflight/b0_replay.log) · [초기 출력 검사](preflight/initial_parity.json)
- 4환경 선택적 timeout 검사에서 terminal과 reset의 실제 vx는 각각 0.1490·0.1834 m/s였고 선택하지 않은 3행은 일치했다. 실제 Oracle 관측이 들어간 동일 2,048행 학습 batch의 로깅 off/off/on 검사에서는 206개 tensor와 CPU/CUDA RNG가 일치했다. 전체 GPU 학습의 bitwise 반복 검증과는 범위가 다르다. [Replay 경계 검사](preflight/replay_boundary.json) · [동일 batch 로깅 검사](preflight/minibatch_oracle/paired_update.json)

## S1 평가 결과

**채택 가능한 후보는 0개다. 현재 기준 정책은 동결 B0다.** 각 5k·10k 후보를 Native와 두 Sim2Sim solver에서 기존 23조건으로 평가했다. 1k와 2.5k의 Sim2Sim 대표 7조건은 퇴화 시점 진단에 사용했다. 아래는 적용 명령 대비 50–60초 핵심 6개 주행조건 Height MAE와 S1 보호 위반 건수다. 위반 건수는 여러 지표와 시간창에서 중복 집계될 수 있다. [전체 S1](analysis/screen.csv) · [위반 기준과 값](analysis/gate_failures.csv) · [초기 체크포인트](analysis/early_tracking.csv)

| 정책 | Sim2Sim impratio=100 | Sim2Sim impratio=1 | Native |
|---|---:|---:|---:|
| B0 | 42.78 mm | 28.09 mm | 20.76 mm |
| Z25 5k | 12.72 mm · 96건 | 11.69 mm · 84건 | 8.81 mm · 74건 |
| V25 5k | 18.74 mm · 152건 | 12.09 mm · 140건 | 11.10 mm · 139건 |
| Z25 10k | 14.52 mm · 93건 | 5.54 mm · 80건 | 4.75 mm · 81건 |
| V25 10k | 23.82 mm · 84건 | 21.57 mm · 81건 | 14.39 mm · 77건 |

### 높은 자세의 후진은 개선됐다

V25 5k는 세 도메인에서 `reverse_high`의 정상상태 `vx` 보호 기준을 통과했다. 같은 조건의 `wz` MAE는 0.062 rad/s 부근으로 커졌다. V25 10k에서는 세 도메인 모두 두 축의 보호 기준을 통과했다. 10k에서 기본 solver는 Z25도 이미 후진 `vx`를 잘 따라 Oracle의 추가 이득이 관측되지 않았다. 대체 solver와 Native에서는 Z25의 회귀가 V25에서 줄었다. [조건별 속도](analysis/tracking.csv) · [후진 궤적](analysis/oracle_sim1_reverse_high.png)

| 10k 정상상태 `reverse_high` | B0 | Z25 | V25 |
|---|---:|---:|---:|
| Sim2Sim impratio=100 `vx` MAE, m/s | 0.00868 | 0.00258 | 0.00398 |
| Sim2Sim impratio=1 `vx` MAE, m/s | 0.00238 | 0.05616 | 0.00341 |
| Native `vx` MAE, m/s | 0.00251 | 0.05678 | 0.00343 |

### 정지와 전환 회귀가 남았다

V25 10k의 공칭 정지 마지막 10초 `vx` MAE는 세 도메인에서 0.0284–0.0291 m/s였다. B0와 Z25 10k는 해당 시간창에서 거의 0이었다. V25의 공칭 정지 최종 변위는 1.521/1.555/1.738 m였고 B0는 0.694/0.145/0.566 m였다. mirror의 마지막 정지 최종 변위도 B0 약 0.015 m에서 V25 0.315–0.317 m로 늘었다. Native의 한 회전 전환에서 `wz` 정착시간은 0.56→6.24초였다. [정지와 전환](analysis/transitions.csv) · [mirror 궤적](analysis/oracle_sim100_sequence_mirror.png)

기본 Sim2Sim의 공칭 정지 마지막 10초에서 V25의 바퀴 공통 목표와 실제 회전은 −0.306과 −0.307 rad/s였다. 같은 시간창의 latch는 계속 활성화됐고 Actor 바퀴 변위가 0.30 m 제한에 닿았다. longitudinal slip은 수치상 거의 0이었다. V25 정지에서는 바퀴 회전 자체가 정책의 목표와 일치했다. 앞선 W1의 빠른 정지 주행은 latch가 켜지지 않았고, V25의 느린 잔류 주행에서는 latch가 켜진 채 변위 관측이 제한에 도달했다. 두 사례 모두 바퀴 목표, 실제 회전, 월드 변위를 보며 분석해야 한다. [정지 원자료](eval/V25_s42_10000/sim100/stop/) · [구동 계측](analysis/actuation.csv)

### Height와 Roll/Pitch도 채택 조건을 충족하지 못했다

V25 10k의 B0 대비 주행 Height 개선율은 44.3%/23.2%/30.7%다. 대체 solver가 25% 목표에 미달했고 세 도메인의 주행 Height MAE 모두 Z25보다 컸다. 0.37 m 정지 높이 MAE는 16.3–19.5 mm로 10 mm 보호 기준을 넘었다. V25 10k의 명령축 Pitch 평균 MAE는 27.3–35.7% 감소했으나 Roll은 39.3–93.9% 증가했다. [높이 비교 그림](analysis/height_comparison.png) · [Oracle과 0 채널 짝비교](analysis/oracle_pairs.csv)

### 입력 마스킹에서 관측 의존을 확인했다

동일 V25 10k 정책에서 `vx`만 0으로 가렸을 때 Sim2Sim 14건과 Native 23건이 모두 base 접촉으로 조기 종료됐다. `reverse_high`의 종료 시각은 1.74–1.76초, 공칭 정지는 6.54–6.60초였다. 정상 폐루프의 동일 Actor 입력을 고정한 교차 추론에서도 기본 solver `reverse_high`의 바퀴 공통 action 차이는 RMS 2.140이었다. 이는 학습된 정책이 이 관측을 크게 이용한다는 근거다. 0 강제 입력은 관측 의존 진단이며 실기 센서 고장 확률 또는 추정기 오차 허용량을 측정한 실험과는 다르다. [마스킹 종료](analysis/masked_completion.csv) · [동일 관측 교차 추론](analysis/same_observation_mask.csv)

환경 보상식은 두 군이 같았지만 실제 궤적에 적응한 10k return 정규화 분모는 Z25 6.91, V25 3.03이었다. raw N-step 중앙값은 0.142/0.170, 정규화 후 0.0205/0.0561이었다. 관측 개입 이후 점유 상태·replay 분포·학습 스케일이 함께 달라진 결과다. 표본에서 critic support 밖 최대 확률질량은 약 2.40×10⁻⁹였다. [Z25 학습 신호](train/Z25_s42/support.jsonl) · [V25 학습 신호](train/V25_s42/support.jsonl)

## 분기 판정과 실행 범위

- **증거 상태** · 실행·계약 확인 `PASS`, 후보 승격 `FAIL`, S2–S4·실기 `NOT_TESTED`.
- **해석** · 정확한 몸체 `vx`는 높은 자세 후진을 회복하는 데 기여할 수 있다. 이 효과는 단일 seed의 해당 보상·budget에서 관측됐다. 관측 추가만으로 정지·회전 전환이나 Height 손실을 해결한다는 근거는 확보하지 못했다. V25는 감속·정지 후 위치만 실패한 상태가 아니므로 정지 보상 변경 학습의 진입 조건도 충족하지 않았다.
- **후속 분기** · 도메인별 보호 통과가 0개여서 seed 43·44, IMU·encoder 추정기 학습, GT Height, 자세 가중치 변경 및 보류 평가의 진입 조건이 열리지 않았다. 실행 범위 안에서 확인한 바퀴 목표·정지 latch 진단을 다음 분석의 근거로 남긴다. 속도·Yaw·높이·자세가 동시에 통과한 후보가 없으므로 B0를 기준으로 사용한다.
- **자원과 보관** · 신규 주 실험 10k 학습 2회, 총 81.92M 환경 전이·39,896 learner update, RTX 5070에서 약 19분이었다. S1 276 조합, 초기 56 Sim2Sim 진단, 37 마스킹 조합을 평가했다. 별도 검증에는 100-step 동일 batch 확인과 500-step 저장 체크포인트의 평가 계측 확인을 사용했다. [실효 설정·체크포인트 검증](analysis/audit.json) · [로컬 W&B 기록](../wandb/) · [학습 기록](train/) · [원래 평가 궤적](eval/) · [입력 마스킹 궤적](masked/)

## 재현

```bash
phase3=docs/exp/2026-11-25/posture_height_phase3
~/venvs/tita_mjlab/bin/python test/analyze_posture_phase3.py diagnose "$phase3"
~/venvs/tita_mjlab/bin/python test/analyze_posture_phase3.py score "$phase3"
~/venvs/tita_mjlab/bin/python test/analyze_posture_phase3.py mask "$phase3"
~/venvs/tita_mjlab/bin/python test/analyze_posture_phase3.py audit "$phase3"
```
