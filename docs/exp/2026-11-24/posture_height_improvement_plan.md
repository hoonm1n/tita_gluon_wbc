# TITA 속도 성능 보존과 Height 우선 자세 추종 개선 계획

- 문서 범위 · 직전 Plan Mode에서 확정한 6단계 연구·구현·검증 계획
- 조사 도메인 · `DESKTOP_DRY_RUN`. 아래 성능 수치는 계획 수립 당시의 기존 산출물에서 읽거나 재집계했다.
- 계획 실행 도메인 · `TRAINING_SIM`, `VALIDATION_SIM`, 이후 별도 승인에 따른 실기 검증
- 기준 정책 · `flat_roll_pitch_height/model_85000`. Actor SHA-256 `011c043642752e3e4adc51f8d401d9dbbce8a9d2d98948f813358fde6eb893a5`
- 검증 상태 · 본문에서 인용한 기존 측정과 앞으로 시행할 비교를 구분한다. Phase 1 실행 자료는 별도 실험 폴더에서 관리한다. [Phase 1 사전 규약](posture_height_phase1/protocol.md)

**첫 실험은 `model_85000`에서 시작하는 Height 가중치 단독 비교다.** 동결한 원본 정책과 원래 보상으로 같은 시간 추가 학습한 정책을 모두 대조군으로 둔다. 주 판정 지표는 주행 중 실제 적용된 높이 명령의 추종 오차다. 전진·후진·곡선·제자리 회전에서 한 조건이라도 속도가 허용 범위 이상 악화되면, 평균 높이 오차가 개선돼도 채택하지 않는다.

순서는 **기존 결과 재사용 및 기준선 확정 → Height 가중치 → Roll/Pitch 가중치와 조합 → 다중 seed 및 독립 검증**이다. Phase 1에서 공칭·랜덤화, 속도 보존, Height 및 자세 개선, 정지·전환·안정성 조건을 모두 만족하면 시뮬레이션 학습 연구를 종료한다. 이후 Phase는 각 진입 조건을 충족하는 경우에만 수행한다.

## 1. 현재 시스템과 원인별 근거

### 1.1 체크포인트와 제어 계약

| 항목 | 저장 파일과 코드에서 확인한 사실 |
|---|---|
| 기준 정책 | 원본은 `tita_mjlab_105342_003783/model_85000`이다. Actor SHA-256은 `011c043642752e3e4adc51f8d401d9dbbce8a9d2d98948f813358fde6eb893a5`, 평가용 ONNX는 `fe9364a1b7f3b70f60037ba17b76892afdf55ea4561c6d8250c16e9903fd2b68`이다. 100k까지 학습한 실행의 85k 시점이며 learner update는 169,948회다. 기존 속도 중심 평가로 선택한 정책이다. |
| Actor 38차원 | 몸체 각속도 3, 투영 중력 3, 속도 명령 3, 상대 관절 위치 8, 관절 속도 8, 직전 gain 적용 action 8, 정지 바퀴 변위 1, 정지 적분 heading 1, 적용 Roll/Pitch/Height 명령 3이다. 바퀴 위치 두 채널은 0이다. Actor는 기울기를 중력에서 간접 관측하고 높이·속도 정보를 관절·중력·바퀴 운동으로부터 유추할 수 있다. |
| Critic 42차원 | GT 몸체 선속도 3과 정지 기준 GT yaw 편차 1을 추가한다. 실제 `base_link` 높이는 원본 actor와 critic 양쪽 모두에 직접 입력되지 않는다. |
| 속도 명령 | 6–8초마다 다시 샘플링한다. 10%는 정지다. 나머지의 `vx∈[−1.5,1.5] m/s`와 `wz∈[−3,3] rad/s`는 독립 균일 추출한다. `vy=0`이다. |
| 자세 명령 | 10–12초마다 다시 샘플링한다. 20% 공칭 `(0°,0°,0.335 m)`, 나머지는 Roll ±30°, Pitch ±15°, Height 0.27–0.42 m에서 축별 독립 추출한다. 학습 episode는 20초다. 높이 최저점과 최고점 사이의 한 방향 이동에만 7.5초가 걸리므로 샘플링 확률과 적용 목표 도달 후의 학습 노출 비중은 다르다. |
| Action mapping | 50 Hz actor의 좌우 각 4개 정규화 action은 다리 목표 `0+0.70a`, `0.8+0.50a`, `−1.5+0.70a` rad와 바퀴 목표 `clip(120a,±100)` rad/s로 변환한다. ONNX에 gain이 포함된다. |
| PD 및 한계 | 200 Hz 공칭 PD의 `Kp/Kd`는 다리 1·2번 `60/1.5`, 3번 `92/2.3`, 바퀴 `0/0.5`다. 토크 한도는 다리 60, 바퀴 12 N·m다. 다리 1–3번 모델 hard range는 각각 약 `±0.785`, `[−1.920,3.491]`, `[−2.670,−0.698]` rad다. 목표값 범위와 부하를 받는 실제 관절각 범위를 따로 평가한다. |
| 런타임 차이 | Native와 기본 Sim2Sim은 자세 명령 제한 `0.15 rad/s, 0.15 rad/s, 0.02 m/s`를 쓴다. 실기 C++ 조이스틱은 높이 스위치를 **0.05 m/s**로 적분하고 중립에서 유지한다. 저장된 학습 제한의 2.5배다. 실기는 50 Hz 정책과 목표 500 Hz 모터 루프를 사용한다. 저장소 기본 실기 번들은 별도 Teacher80k다. |

관절 상태 관측은 `L1 R1 L2 R2 L3 R3 L4 R4`, action은 `L1 L2 L3 L4 R1 R2 R3 R4` 순서다. 속도·각속도는 몸체 좌표계, 높이는 평지 기준 `base_link` 원점, 경로와 정지 변위는 월드 좌표계로 평가한다. 실기 높이 명령은 `PoseCommand::update`의 실제 구현으로 재현한다. 사용자에게서 보고된 실기 Height 부족은 연구 동기로 기록한다. 실기에서 활성화된 정책 해시, residual 상태, 적용 명령, 외부 높이 기준이 서로 연결된 로그를 확보한 뒤 해당 결과를 85000의 정량 근거로 반영한다. [시스템 기술 자료](tita_control_system_reference.md) · [85k 저장 환경](../../../../tita_gluon_wbc/mj_lab/logs/flash_sac/tita_mjlab_105342_003783/model_85000/mjlab_env.yaml) · [실기 자세 명령 코드](../../../sim2real/tita_ws/src/tita_controller/include/tita_controller/pose_command.hpp#L39) · [실기 정책 선택 설정](../../../sim2real/config/policies.json)

### 1.2 보상과 FlashSAC 학습 신호

`u=clamp(−g_body,z,0,0.7)/0.7`로 둔다. 추종 오차는 해당 시점에 적용된 명령을 기준으로 계산한다.

| 보상군 | dt 적용 전 가중 식 |
|---|---|
| 평면 속도 | `u Σ w exp(−‖e_xy‖²/σ²)`에서 `(w,σ)=(2,0.5),(0.5,0.25),(0.5,0.1768)`이다. |
| Yaw rate | `u exp(−e_wz²/0.5²)`이다. |
| Height | `−10u e_h²`다. |
| Roll·Pitch | `−5u ‖g_xy−[sin(pitch_cmd),−sin(roll_cmd)cos(pitch_cmd)]‖²`다. 두 축이 하나의 보상 항을 공유한다. |
| 움직임과 접촉 | `−2u vz²`, `−0.05u‖ω_xy‖²`, `−10⁻⁵Στ²`, `−2.5×10⁻⁷Σq̈²`, `−0.01u‖Δa‖²`, `−u×무릎 접촉 수`. 1·2번 관절의 기본각 절대 편차 합에 각각 `−1, −0.5`를 곱한다. 좌우 대칭 항은 가중치 0이다. |
| 정지 유지 | 위치 기준 활성 시 `+exp(−8d)`, heading 기준 활성 시 `+exp(−5｜wrap(Δψ)｜)`. 정확한 정지 명령에서 바퀴 action 4제곱 누적 적분의 제곱근에 `−0.05`를 곱한다. 위치 latch가 이동할 수 있으므로 월드 정지 변위를 독립 지표로 유지한다. |

원본 학습 JSONL에서 `80,000 < step ≤ 85,000` 구간의 50개 기록을 같은 가중치로 평균했다. `Episode_Reward/*`는 기록 시 리셋된 환경의 가중·dt 적용 에피소드 합을 최대 시간 20초로 나눈 값이다. 전체 전이 평균, 목적별 정책 gradient, 개별 에피소드 분포는 이 로그로 복원할 수 없다. [학습 JSONL](../../../../tita_gluon_wbc/docs/exp/2026-11-20/tita_mjlab_105342_003783_metrics.jsonl) · [RewardManager 집계](../../../../tita_gluon_wbc/third_party/mjlab/src/mjlab/managers/reward_manager.py#L100)

| 평면 속도 3항 합 | Yaw | 중력 XY 자세 | 높이 | 관절 1·2 기본각 편차 합 | 관절 가속도 | 높이 절대오차 |
|---:|---:|---:|---:|---:|---:|---:|
| +2.1782 | +0.7216 | −0.1110 | −0.01793 | −0.3173 | −0.1629 | 36.29 mm |

- 환경은 `0.02 Σwᵢrᵢ`를 반환한다. 실제 높이 오차 50 mm이고 `u=1`이면 현재 높이 항은 전이당 `−0.0005`다. 자세를 조정할 유인을 분석하려면 보상 평균과 함께 같은 상태에서 자세를 바꿀 때 각 항이 얼마나 달라지는지 봐야 한다. Phase 1에서 오차 구간별 기울기와 관절 기본각 편차 항의 공변화를 기록한다.
- FlashSAC은 비대칭 관측, critic 두 개, 각 101개 categorical atom과 support `[−5,+5]`, `γ=0.99`, 3-step, batch 2,048을 쓴다. 실제 종료에서 bootstrap을 끈다. Timeout에서는 episode 경계를 넘는 보상 합산을 중단하고 마지막 상태에서 bootstrap한다. 다음 기대 Q가 작은 critic의 분포에 엔트로피와 n-step reward를 반영해 target을 투영한다. Actor는 두 Q의 최솟값과 엔트로피로 갱신된다. 원본 critic은 단일 scalar reward의 반환 분포를 학습한다.
- Learner는 수집 중 discounted return 통계를 갱신한다. 샘플 보상을 `D=max(√(Var(G)+ε), max|G|/5)`로 나눈다. 85k 저장값은 `Var(G)=3.2334`, `max|G|=23.5056`, **D=4.7011**이다. 가중치 10배의 효과는 learner 입력, 정규화 분모, critic 분포를 함께 계측해 해석한다. [저장 learner 설정](../../../../tita_gluon_wbc/mj_lab/logs/flash_sac/tita_mjlab_105342_003783/model_85000/agent.json) · [보상 정규화](../../../../tita_gluon_wbc/isaac_lab/ddt_lab/scripts/flash_sac/vendor/flash_rl/agents/utils/reward_normalization.py) · [Critic·actor 업데이트](../../../../tita_gluon_wbc/isaac_lab/ddt_lab/scripts/flash_sac/vendor/flash_rl/agents/flashSAC/update.py) · [FlashSAC 논문](https://arxiv.org/abs/2604.04539) · [공식 구현](https://github.com/Holiday-Robot/FlashSAC)

### 1.3 이미 검증한 현상과 검증할 가설

| 기존 측정·검사 결과 | 검증할 가설과 대조 |
|---|---|
| 높이 `0.370 m`의 마지막 10초 MAE는 정지 **4.61 mm**, 곡선 `(+0.8 m/s,+0.8 rad/s)` **70.89 mm**였다. 같은 곡선에서 Roll +10°, Pitch +5°까지 명령하면 높이 **71.27 mm**, Roll/Pitch 각각 약 **1.49°**, `vx/wz` MAE **0.0240 m/s / 0.0324 rad/s**였다. | 보상 불균형은 동일 조건 가중치 비교, 관측 부족은 GT oracle, 접촉·자세·구동 제약은 같은 틱의 관절·접촉 여유로 검증한다. |
| 기존 속도 미세학습 12개 중 2개는 속도 목표를 달성했으나 높이 MAE가 최악 조건에서 **34.7/18.7 mm** 악화됐다. 원래 설정의 추가 학습군에서도 성능 변화가 컸다. 에피소드 60초 및 회전 유지시간 비교 후보 6개도 전체 채택 기준에 미달했다. 과거 `height=−50`은 정지 샘플 50%, 다른 curriculum·높이 범위·rate를 함께 사용했다. | 동결 85k와 동일 seed로 추가 학습한 대조군에 각각 비교해 업데이트 자체의 효과와 가중치의 효과를 추정한다. 과거 `−50` 자료는 여러 조건이 한꺼번에 바뀐 사례로 참고한다. |
| 확대 자세 격자 36점 중 hard limit만 적용하면 36/36 정적 해가 있었다. 현재 PD 목표 범위 `q_target=q+τ/Kp`까지 적용하면 **30/36**에서 해를 찾았다. 미해결 6점은 Roll ±30°와 `(Pitch,Height)=(−15°,0.27),(−15°,0.42),(+15°,0.42)` 조합이다. | 유한한 정적 탐색 실패, 동적 균형 한계, 학습 실패를 별도 표기한다. 곡선의 `vx·wz` 요구 횡가속, 하중 이동, 마찰, 피치 균형과 액추에이터 여유를 계측한다. 정적으로 가능한 자세에서도 주행 중 제약이 생길 수 있다. |
| 공칭 좌회전에서 Sim2Sim `impratio=100→1`만 바꾸면 마지막 차체 높이는 **0.2807→0.3196 m**였다. `+1.2 m/s`, 유효 마찰 0.2에서는 기존 정책이 초기 조건 4개 모두 base 접촉으로 종료됐다. | 정책 효과, solver 효과, 물리 파라미터 효과를 각각 평가한다. 안정성 비교에는 원본이 실패한 조건도 포함한다. |
| 두 바퀴 접촉 중 Jacobian 기반 `vx` 추정은 고속 전진 로그에서 단순 바퀴 평균식보다 RMSE가 `0.0996→0.00305 m/s`로 작았다. | Phase 3의 후보를 좁히는 시뮬레이션 근거다. 실제 접촉 판정, IMU 정렬, encoder 영점, 미끄럼에 따른 추정 오차를 검증한다. 목적별 gradient 충돌은 Phase 5에서 별도로 측정한다. |

[고정 정책 다축·접촉·운동학 실험](control_characteristics_summary.md) · [속도 미세학습 결과](../2026-11-23/speed_tracking_improvement_report.md) · [정적 가능 영역](../../../../tita_gluon_wbc/docs/exp/2026-10-28/rph_expanded_summary.md) · [과거 정지 50%·높이 −50 실험](../2026-10-29/pose_standing50_summary.md)

## 2. 모든 단계가 공유할 평가와 채택 기준

### 2.1 비교 단위와 평가 세트

비교 단위는 **정책 × 운전조건 × 평가 도메인 × 초기상태·물리조건의 짝**이다. 학습 seed, 평가 초기상태 seed, 물리 DR seed를 따로 관리한다. Native 공칭과 Sim2Sim `impratio=100`, `impratio=1`로 비교한다. 기준선만 본 시점에 평가 manifest, 분석용 수치, 핵심 실현 가능 조건의 분모를 확정한다. 새 수치는 실기 요구사항이 확인되기 전 **연구용 잠정 기준**으로 적용한다.

| 세트 | 조건과 실행 방법 |
|---|---|
| **S0 재현** | 85000 보관 결과를 재사용하고 `stop`, `height_up`, `curve_height`, `combined`, `forward_12`, `turn_left`, 양방향 전환을 선택 재현한다. 동일 관측 PyTorch–ONNX 출력, 관절 순서, 자세 명령이 입력된 틱, 토크 제한, solver를 대조한다. 도메인 내 과거 응답 재현 이후 후보를 평가한다. |
| **S1 탐색** | 각 60초. 공칭 정지, 정지 Roll +10° 및 Pitch +5° 단독, 정지 Height 0.30/0.37 m, 정지 세 자세 동시, 전·후진 `±0.8`, 좌·우회전 `±1`, 좌·우곡선 `(0.8,±0.8)`, 전진·후진·회전·곡선에 0.37 m를 추가한 조건, 기존 `combined`를 사용한다. `+1.2/+1.4 m/s`와 양방향 정지 전환도 보존한다. 부호 반전·저자세의 추가 조합과 별도 초기상태는 최종 검증에 남긴다. |
| **S2 최종 공칭** | Sim2Sim 두 solver의 기존 58개 속도 조건과 Native 회귀 세트를 재사용한다. 정지·전진·후진·좌우 회전·전후진 좌우 곡선 각각에 공칭 자세, Height `0.30/0.37`, Roll `±10°`, Pitch `±5°`, 세 축 동시 `(+10,+5,.370)`와 부호·높이 반전 `(−10,−5,.300)`을 교차한다. 기존 `sequence`와 mirror에 자세 유지·반전, 주행→정지 후 20초 유지를 추가한다. 중복 조건은 manifest에서 한 번만 실행한다. |
| **S3 전체 범위·가능 영역** | 정지에서 기존 36점 격자와 단일축 양끝을 재사용한다. 주행은 `vx=±1.5`, `wz=±3`, Height `0.27/0.42`, Roll `±30°`, Pitch `±15°`를 단일축부터 평가한다. 경계 조합은 각 축의 양끝이 양쪽 이동 방향과 한 번 이상 만나도록 pairwise 표를 만든다. 정적 해 확인·미해결, 동적 해 또는 실증 있음·미확인, 제약 여유를 조건별로 기록한다. 미해결점도 전체 결과에 남긴다. |
| **S4 강건성·실기 계약** | 핵심 8조건은 공칭 정지, 정지 높이, 전·후진 높이, 좌·우회전 높이, 양 방향 곡선 다축이다. Native에서 조건당 동일한 보류 DR draw 32개를 원본·후보에 적용한다. 저장 분포의 마찰 0.2–1.6, 질량 증분 −0.5~+2 kg, COM 축별 ±15 mm, 관성 0.85–1.15배, gain·무릎 gain·0–4 물리 틱 지연·센서 잡음을 기록한다. Sim2Sim에는 대표 draw 8개를 재생하고 구현이 지원하는 범위를 명시한다. 공칭, 결합 DR, 같은 초기상태의 외란 on/off, `μ=0.2`를 따로 집계한다. 높이 rate `0.02/0.05 m/s`, PD 200/500 Hz도 가능한 한 하나씩 변경해 비교한다. |

최종 시험에는 접촉 종료를 활성화하고 첫 실패 시각·원인을 기록한다. 접촉 종료를 끈 과거 Native 평가는 속도 비교에 활용하고, 생존율은 종료 계약이 맞는 자료만 비교한다. 60초 평가에서 timeout만 연장하며 원래 20초 학습 조건을 보존한다. DR 외란은 reset 뒤 다시 추출된 시각에 의존하지 않도록 시간표로 지정한다. [원래 속도 프로토콜](../2026-11-22/speed_finetune/protocol.md) · [다축 실행기](../../../test/evaluate_control_characteristics.py)

### 2.2 물리 지표와 시간창

- **오차 참조** · `실제−적용 명령`과 `실제−원본 요청`을 모두 저장한다. 운전조건·방향별 `vx,vy,wz,roll,pitch,height`의 MAE, RMSE, signed mean, 최대 절대오차를 산출한다. 각도는 wrap을 적용한다. 원본 스위치 또는 목표, 범위 제한값, rate-limited 명령, 실제 actor 입력을 시간으로 연결한다. 조이스틱 높이는 스위치와 그로부터 재구성한 목표 궤적을 함께 남긴다.
- **과도응답** · 명령 전환부터 적용 목표 도달까지와 그 후 2초를 별도 평가한다. 10–90% rise time, overshoot, 정착시간, 재이탈, 목표 도달 전 낙상을 기록한다. 연구용 정착 대역은 높이 `max(5 mm, step의 5%)`, 각도 `max(0.5°, step의 5%)`, 속도 `max(0.02 해당 단위, step의 5%)`이며 1초 유지 여부를 표시한다. 목표 미도달 또는 조기 종료는 미정착·실패로 표기한다.
- **정상상태·전환** · 정상상태는 **50–60초**를 주 판정 창으로 한다. 0.5–60초는 기존 연구와 비교한다. 짧은 전환은 세그먼트 끝 2초와 구간 변위를 별도 집계한다.
- **안정성과 기구 지표** · 정지 이후 누적 이동거리·최대 및 최종 위치 편차, 직선 heading drift와 cross-track, 전환 영점 통과와 정착시간, 축별 torque RMS·peak·rate, 포화율·최장 연속 시간, 관절 위치·속도 여유, 양륜 접촉·slip·하중 불균형, base/knee 접촉, 낙상·조기 종료율을 포함한다. 확인된 모델·드라이브 속도 제한과 정책 목표 clip을 별도 필드로 기록한다.
- **통계** · 조건을 동일 가중하고 학습 seed별 짝차, 평균·표준편차·최악값 및 물리 draw별 paired interval을 보고한다. 최종판은 학습 seed와 물리 draw를 계층적으로 재표집하고 운전조건별 비열등성의 동시 95% 상한을 본다. 탐색은 1개 학습 seed, 독립 반복은 3개로 시작한다. 경계에 걸리면 2개를 추가하고 그래도 구간이 경계를 가르면 `불확정`으로 표기한다. 통계 단위는 독립 학습 seed와 초기상태·물리 draw이며, 시계열 틱과 결정론적 동일 정책 반복은 해당 표본수를 늘리지 않는다.

### 2.3 채택 게이트

| 항목 | 사전 등록할 규칙 |
|---|---|
| **Height 우선 개선** | 실현 가능한 핵심 주행조건의 동일가중 정상상태 MAE를 원본 대비 **25% 이상** 줄이고 짝차 95% 상한이 0보다 작아야 한다. 공칭 `curve_height`와 `combined`는 각각 **50 mm 이하**를 요구한다. 50 mm는 기존 주행 선별 기준이며 해당 두 사례에서 약 30% 개선이다. 원본이 우수한 정지 0.37 m는 **10 mm 이하**, 그 외 핵심 개별 높이 악화는 **5 mm 이내**로 둔다. 25%, 10 mm, 5 mm는 잠정 연구 기준이다. |
| **속도 보존** | 각 도메인에서 원본이 통과한 기존 조건을 모두 유지한다. 기존 선별선은 `vx/vy/wz` MAE `<0.10 m/s / <0.08 m/s / <0.10 rad/s`다. 원본이 넘는 조건도 포함하여 전진·후진·좌우 곡선·좌우 회전 개별 MAE 증가의 잠정 상한은 `+0.01 m/s`(`vx,vy`), `+0.02 rad/s`(`wz`)다. 기본 Sim2Sim `+1.2`는 `0.0783→≤0.0883 m/s`, 좌회전 잔류 `vx`는 `0.10075→≤0.11075 m/s`가 예다. 과거 속도 개선용 문턱은 참고 열에 보존한다. |
| **Roll/Pitch** | 명령한 축의 정상상태 MAE를 각각 원본 대비 평균 **10% 이상** 줄이고 핵심 개별 조건 악화는 **1° 이하**로 둔다. 10%는 잠정 목표, 1°는 기존 회귀 허용치다. Height 단독 탐색에서는 1° 보호를 요구하며 전체 종료에는 양축 개선이 필요하다. |
| **정지·전환·안정성** | 공칭 신규 낙상·base 접촉·hard limit 위반 0회, 기존 무접촉 조건의 새 무릎 접촉 0회. 원본 대비 정지 최대·최종 변위 `+0.02 m`, 전환 정착시간 `+0.2 s`, 축별 torque RMS `+10%`, 포화율 `+0.5%p`, 직선 최대 heading·cross-track 추가 허용 `max(원본 절대값의 5%, 1° 또는 0.05 m)`를 잠정 상한으로 둔다. 공칭 원본의 약 0.694 m 정지 최종 변위는 회귀 비교의 출발점이다. |
| **강건성** | S4 결합 DR에서 핵심 Height 평균 짝차 95% 상한이 0 미만이며 개별 운전별 속도 비열등성을 만족해야 한다. 원본이 생존한 짝에서 새 실패가 나면 원인을 조사하고 해당 스트레스 층을 128 draw로 확대한다. 낙상·종료 위험차 95% 상한이 잠정 `+2%p`를 넘으면 채택을 유보한다. 드문 사건의 표본 부족은 명시한다. |
| **선정** | 보호 조건을 통과한 후보를 주행 Height, Roll/Pitch 중 낮은 개선율, 낮은 torque RMS 순으로 비교한다. |

공칭과 DR 각각의 Pareto 평가는 `주행 높이 MAE, Roll MAE, Pitch MAE, 최악 운전조건 vx/wz 회귀, 정지 변위`로 관측된 비지배 후보를 표시한다. Episode return은 같은 보상 설정에서 학습 진척을 진단하는 데 사용한다. [원본 조건별 60초 지표](../2026-11-20/sim2sim_speed_tracking_60s_summary.md) · [기존 자세·주행 선별 기준](../../../../tita_gluon_wbc/docs/exp/2026-10-29/pose_policy_selection_summary.md)

## 3. Phase 1 — Reward Weight 실험

**실험 인자는 `H=base_height_l2.weight`, `O=flat_orientation_l2.weight`다.** 보상 함수와 upright factor, 속도 보상, 관절 편차 패널티, 명령 분포, 관측, DR, PD, action 범위, episode 길이를 고정한다. 기존 중력 XY의 결합 보상에 공통 `O`를 적용하고 Roll·Pitch 성능은 각 축에서 판정한다.

| 실험 ID | 학습 조건 `(H,O)` | 비교와 진행 규칙 |
|---|---|---|
| **P1-B0** | 동결 원본 `(−10,−5)` | S0–S4 기준선을 먼저 확정한다. 해시·초기상태·명령·시간창·종료 처리가 같은 과거 결과를 재사용한다. |
| **P1-B1** | 85k warm start, `(−10,−5)` | 추가 학습 대조. 42는 새 진단 로거로 학습한다. 과거 A42/43/44 10k 정책은 초기화와 실효 설정이 맞으면 재평가에 재사용하고 조건이 다른 짝만 새로 만든다. |
| **P1-H1/H2/H3** | `(−50,−5)`, `(−100,−5)`, `(−250,−5)` | seed 42, 모두 10k. 50 mm 오차에서 높이 비용은 dt 전 `0.125/0.25/0.625`이며 원본은 `0.025`다. `−250`은 속도·토크·support에 미치는 효과를 검출할 상단이다. 속도·안정 보호를 통과한 군 중 S1 주행 높이 MAE가 최소인 `H*`를 고른다. 동률이면 절댓값이 작은 계수다. |
| **P1-O1/O2** | `(−10,−10)`, `(−10,−20)` | Height 결과를 확인한 뒤 같은 seed·budget에서 자세 보상의 단독 효과를 측정한다. H 후보가 이미 전체 종료 기준을 만족하면 생략한다. |
| **P1-HO1/HO2** | `(H*,−10)`, `(H*,−20)` | `B1, H*, O, H*+O`의 네 셀을 짝지어 결합 효과와 상호작용을 계산한다. Height 상호작용은 `[MAE(H*,O)−MAE(H*,−5)]−[MAE(−10,O)−MAE(−10,−5)]`다. 보호 조건을 통과한 H가 없으면 실패 원인으로 분기한다. |
| **P1-V** | 우수 후보 최대 2개에 seed 43·44. 경계에서만 45·46. | B0 대비 실용적 개선, B1 대비 가중치 효과를 각각 보고한다. 동결 원본보다 개선되고 B1 대비 차이가 불분명한 경우 두 판정을 별도로 기재한다. |
| **P1-S** | 조건부 scratch. 원래 보상과 `H*`를 동일 무작위 초기화 및 각각 85k budget으로 비교. | seed에 따라 효과가 반전되거나 warm-start critic 초기 편향이 지속될 때 시행한다. 초기화 효과 해석은 10k warm-start 대 10k scratch 간 단순 비교에 의존하지 않는다. |

### 3.1 학습 통제와 체크포인트 선택

1. 원본 학습 worktree의 85k 저장 메타데이터와 평가 worktree 사본을 대조한다. 원본의 학습 소스 해시, actor·critic·target·temperature, `env.pkl`, YAML·JSON을 검증한다. 실효 설정에서 두 보상 가중치, seed, 실행 식별자, 로깅만 다르게 허용한다. 기존 `--warm_start`는 현재 task 생성자를 사용하므로 저장 환경과 의미상 diff를 확인한다.
2. Warm start는 actor·critic·target critic·entropy temperature 가중치를 읽는다. Optimizer, scheduler, update counter, reward normalizer, replay, pending n-step은 새로 시작한다. 첫 전이부터 해당 군의 보상으로 계산한다. B1도 같은 초기화 경로를 사용한다. 과거 scalar reward·n-step transition 재사용과 `--resume`은 이 초기화 설계에서 제외한다.
3. 환경 4,096, replay 1,000,000, 학습 시작 100,000 전이, batch 2,048, vector step당 2 update, actor 매 2 update, target EMA 0.01, `γ=.99`, `n_step=3`, 원본 LR 및 탐색 설정, AMP/compile off를 사용한다. 군당 10,000 vector step은 **40.96M 전이**, 기존 동조건 기준 약 **19,948 learner update**다. 5k는 중간 안전·학습 진단, 10k는 최초 후보 순위다. 10k 이후에도 개선이 진행된다면 연장 검증은 B1과 후보에 동일 20k 연속 budget을 준다.
4. 100 vector step마다 reward manager가 이미 계산한 항을 읽는다. 정지 바퀴 적분처럼 stateful한 보상은 이미 계산된 값을 사용해 재호출의 부작용을 피한다. 원시·가중 항, dt 적용 합, 운전조건별 signed/absolute share, `u`, 높이 오차별 기울기, 요청·적용 목표 점유율, ramp 및 plateau 체류시간, 종료 원인을 기록한다. 같은 replay batch에서 raw/normalized 3-step reward, 할인율, `D`와 그 두 후보 분모, Q·엔트로피·TD target 분위수, **clamp 전 support 밖의 확률질량**, 투영 후 양 끝 atom 질량을 저장한다. 꼬리 atom의 영향은 개수 대신 확률질량으로 평가한다.
5. seed 42의 10k 정책을 S1에서 선별하고 최대 2개를 3개 학습 seed로 확장한다. S2/S4 검증 지표는 가중치 선정에 재사용하지 않는다. 후속 튜닝에는 새 개발 draw와 새로 동결한 최종 보류 draw를 쓴다. 최종 배포 검토 후보는 통과 군에서 **개발용 Height 점수가 해당 군 중앙값에 가장 가까운 통과 seed**를 잠근 다음 독립 평가한다.

### 3.2 Plan Mode에서 제안한 실행 인터페이스

기존 trainer에 opt-in `--height-reward-weight`, `--orientation-reward-weight`를 도입하는 사양이다. 인자를 생략하면 기존 설정을 읽는다. 아래 명령은 **제안된 CLI 구현 후** 사용할 P1-H2 실행 예다. Phase 1 실제 실행 명령은 실험 폴더의 provenance와 구현 계약을 참조한다.

```bash
~/venvs/tita_mjlab/bin/python -m mj_lab.scripts.train \
  --task flat_roll_pitch_height --headless \
  --warm_start mj_lab/logs/flash_sac/heading_baseline/model_85000 \
  --height-reward-weight -100 --orientation-reward-weight -5 \
  --num_envs 4096 --steps 10000 --seed 42 \
  --buffer_size 1000000 --min_buffer 100000 --batch_size 2048 \
  --updates_per_step 2 --n_step 3 --save_every 5000 --log_every 100 \
  --video_interval 0 --logger wandb --wandb_mode offline \
  --run_name posture_P1_H2_s42
```

### 3.3 종료와 분기 조건

- 공통 채택 기준을 모두 충족하면 연구를 종료한다. Height는 충족하고 자세만 남은 경우 O/HO를 실행한다.
- 정상상태 기울기가 지나치게 약하거나 큰 오차에서만 학습 반응이 생기고 작은 오차가 남으면 Phase 2를 연다.
- B1보다 support 밖 확률질량이 5%p 이상 높은 관측이 3회 연속이면 잠정 진단 경보다. 같은 구간의 Q 오차·정규화 분모·학습곡선을 확인한다. Support 변경은 원래 가중치와 후보를 같은 새 support와 새 critic 조건에서 대조하는 경우에만 효과를 해석한다.
- 실현 가능한 중간 범위에서 H를 올려도 policy action이 상태를 구별하지 못하면 Phase 3으로 간다. 관절·접촉 여유가 소진되는 곳에서 주로 실패하면 물리 가능성부터 진단한다.

[원래 학습 진입점](../../../mj_lab/scripts/train.py) · [이전 fine-tune 대조군과 budget](../2026-11-22/speed_finetune/protocol.md)

## 4. Phase 2–6 조건부 연구 로드맵

### Phase 2 · Reward normalization과 reshaping

- **P2-N** · `x=e/δ`로 무차원화한다. 잠정 허용 오차 `δ_h=0.02 m`, `δ_roll=δ_pitch=3°`, 속도 `0.10 m/s`, yaw `0.10 rad/s`를 기록한다. `w e²=(wδ²)x²`가 성립하는 동등성 대조를 먼저 실행한다.
- **P2-H** · Height만 `x²`, `|x|`, Huber(전환 `|x|=1`), `1−exp(−x²)`, 폭 1과 3의 지수 비용 1:1 혼합으로 바꾼다. 모두 0에서 0, `|x|=1`에서 P1 대조와 같은 비용, 동일 upright factor를 사용한다. `|x|=0.25,1,3` 근방의 기울기와 반환 분포, 작은 오차 및 큰 오차 구간에서의 효과를 비교한다.
- **P2-O** · 최선 형태만 자세에 확장한다. 기존 gravity-XY 오차 위에서 먼저 비교하고 Euler 축 분리는 별도 군으로 둔다.
- **성공·실패 판정** · 무차원 L2 동등성 실패는 구현을 바로잡은 뒤 다시 검증한다. Support 포화가 주요 원인이면 bin 수를 고정한 범위 변경과 해상도 손실을 기록하고, critic·target을 동일하게 재초기화한 대조군을 둔다. P1 최선 대비 다중 seed로 물리 지표까지 개선하고 공통 기준을 충족하면 종료한다. 형태별 효과가 작고 oracle의 개선 여지가 있으면 P3로 간다.

### Phase 3 · Observation과 상태 추정

- **P3-A** · `{원래 reward, P1/P2 최선 reward} × {기존 obs, GT h, GT body v, GT h+v}`의 2×4 설계다. 기존 셀을 재사용하고 관측 증가 효과와 reward·observation 상호작용을 구한다. Critic 관측을 동일하게 유지해서 actor에 정보가 추가되는 효과를 먼저 측정한다.
- **P3-E** · 효과가 확인된 oracle 채널을 FK 높이, FK/Jacobian 속도 또는 둘의 조합으로 대체한다. 같은 추정값으로 상태 자체, `명령−추정`, 상태와 오차를 함께 제공하는 대조군을 비교한다. IMU 중력 방향·자이로, encoder q/dq와 바퀴 반경으로 좌우 접점 FK 높이를 얻고, `v_contact≈0`의 rolling Jacobian을 푼다. 몸체 자세, 다리 운동, 바퀴 부호를 반영한다. 양륜 추정 불일치·slip·접촉 소실이 생기면 신뢰도 저하, hold/prediction, 신뢰도 채널을 시험한다.
- **P3-T** · 단일 frame과 50 Hz의 5/10 frame history, 작은 causal encoder 또는 GT 감독 추정기를 비교한다. 관측 확대 시 기존 출력 동일성을 확인할 수 있는 초기화를 적용하고, 어려우면 전 군을 같은 학습 방식으로 비교한다.
- **성공·실패 판정** · Oracle만 개선되면 정보 부족을 지지한다. 배포 후보의 GT 접촉·GT 자세 의존을 제거한 뒤 bias·delay·dropout·반경 오차·경사 영향과 폐루프 이득을 검증한다. 추정 정확도와 폐루프 공통 기준을 통과하면 종료한다. Oracle만 통과하면 추정기 연구를 계속하며, oracle 효과도 없으면 관측 추가를 중단한다. [접촉 운동학 상태 추정 원문](https://roboticsproceedings.org/rss08/p03.pdf) · [Proprioceptive history 연구](https://leggedrobotics.github.io/rl-blindloco/)

### Phase 4 · Constrained RL과 Multi-Objective RL

- 같은 실현 가능 조건에서 고정 가중치 Pareto 후보가 반복해 속도 보호선을 벗어날 때 시작한다. **P4-F**는 최선 고정 가중치, **P4-A**는 최근 독립 rollout의 제약 초과에 기반한 adaptive weighting, **P4-L**은 Lagrangian SAC다.
- 자세 오차를 목적에 두고, 운전조건별 `vx/wz`, 정지 변위, 접촉·포화를 비용으로 넣는다. Replay에 가중 전 항 벡터·운전조건·종료를 저장한다. 비용별 critic·target·단위별 스케일·λ를 추가한다. 현재 정책 평가로 `λ←[λ+η(J_cost−budget)]₊`를 느리게 갱신한다. Adaptive weight가 바뀌면 저장 비용 벡터로 scalar를 다시 계산한다.
- **P4-X**는 안전과 속도 예산을 앞세우는 thresholded lexicographic 선택, **P4-P**는 다양한 허용 예산·선호의 Pareto 정책군이다. 조건 평균에서 일부 운전점만 악화되면 조건별 cost를 유지한다. λ 진동은 갱신 속도와 제약 추정 분산을 확인한 뒤 PID형을 비교한다. 기대 비용 제약과 스텝의 물리 한도를 각각 관리한다.
- **성공·실패 판정** · 같은 속도·안정 한도에서 고정 가중치보다 Height 개선이 재현될 때 채택한다. 여러 선호가 운용에 필요한 경우에만 conditioned actor를 구현한다. [제약 최적화 원문](https://proceedings.mlr.press/v70/achiam17a/achiam17a.pdf) · [PID-Lagrangian](https://proceedings.mlr.press/v119/stooke20a.html) · [SAC-Lag 공식 구현](https://github.com/PKU-Alignment/omnisafe/blob/main/omnisafe/algorithms/off_policy/sac_lag.py) · [Lexicographic RL](https://www.ijcai.org/proceedings/2022/0476.pdf) · [MORL 구현](https://github.com/LucasAlegre/morl-baselines)

### Phase 5 · 학습 간섭과 정책 구조

- TITA의 기본 단위는 같은 순간에 다섯 목표를 만족시키는 다목적 제어다. 정지·직진·곡선은 목적 gradient를 비교할 운전조건으로 유지한다.
- **P5-G** · 정책을 동결하고 동일 전이에서 속도, Height, Roll/Pitch, 안정 비용용 value head를 학습한다. 보류 Monte Carlo return과 TD 오차로 head를 확인한다. 동일 상태 batch와 동일 action noise에서 공유 actor 층의 `gᵢ=∇θ[−E Qᵢ(s,πθ)]`를 구한다. 엔트로피 gradient는 한 번 따로 계산한다. 운전조건·층별 norm, cosine, 음수 비율, seed별 분포, 작은 단일목적 갱신 후 타 목적의 held-out 변화를 측정한다.
- **P5-U** · 같은 head와 계산량에서 weighted sum, PCGrad, 필요 시 CAGrad를 비교한다. GradNorm은 gradient 크기 불균형 가설을 검증하는 데 사용한다.
- **P5-M** · 동등 파라미터 수로 shared backbone, task-conditioned heads, gating 기반 modular policy를 순서대로 평가한다. 정지·주행 head는 혼합 명령과 연속 전환에서도 동일 8개 물리 action 계약을 사용한다.
- **성공·실패 판정** · Critic 추정 오차가 크거나 음의 cosine이 seed·운전점에 따라 사라지면 간섭 판정을 보류한다. 반복된 음의 내적, 단일 목적 갱신의 타 목적 손실, 개입 후 폐루프 성능 회복이 모두 관측돼야 간섭 완화로 결론낸다. 단순 공유 정책이 동등하거나 우수하면 복잡한 구조 탐색을 종료한다. [PCGrad 원문](https://arxiv.org/abs/2001.06782) · [저자 구현](https://github.com/tianheyu927/PCGrad) · [CAGrad 원문](https://arxiv.org/abs/2110.14048) · [저자 구현](https://github.com/Cranial-XIX/CAGrad) · [GradNorm 원문](https://proceedings.mlr.press/v80/chen18a.html)

### Phase 6 · 모델 기반 제어와 RL

- **P6-K** · 자세·높이 IK 및 nominal wheel target의 모델 단독군을 만든다. 바퀴 목표에 몸체 속도·yaw 명령, 좌우 접점 위치, 다리 Jacobian, 몸체 회전을 포함한다.
- **P6-F/P6-R** · 같은 공칭 제어기에 제한된 feedforward 또는 target residual을 추가한다. 0 residual, 학습 residual, 최선 순수 RL을 비교한다. 기존 Teacher80k 정지 residual은 별도의 선행 사례로 사용한다. 새 ON/OFF 비교에서는 teacher·공칭 제어기·주파수를 동일하게 둔다.
- **P6-Q** · 결합 제약이 계속 실패를 일으키면 부유기저 동역학, rolling·마찰 제약, 정상력, 관절·토크 한도, pitch 균형을 포함하는 WBC/QP를 평가한다. 접촉과 구동 한도를 상위 제약으로 두고 높이·자세에 slack을 할당한다. 계층형은 상위 50 Hz 명령과 하위 200/500 Hz 사이의 시간 계약을 둔다.
- **성공·실패 판정** · 정적으로 도달 가능한 IK에서도 가속·회전 중 정상력·마찰·토크 여유가 부족하면 해당 slack과 실패를 기록한다. 저신뢰 접촉 시 제약 완화·보수적 목표·fallback, QP infeasibility, p99·최악 계산 시간을 검증한다. 모델이 맡는 기하·중력보상과 RL이 보완하는 잔류 동역학·모델 오차를 ON/OFF로 분해한다. 공통 시험과 하드웨어 시간 budget을 만족하는 가장 단순한 구조에서 종료한다. [휠 이족 WBC 원문](https://doi.org/10.1109/lra.2020.2979625) · [Residual RL 원문](https://arxiv.org/abs/1812.03201)

### 명령 노출이 원인일 때 · D1

P1에서 높이 상·하단 추출과 실제 주행 중 적용 목표 plateau 노출을 먼저 비교한다. 노출이 부족하면 보상·관측을 고정하고 기존 분포와 **자세 목표 도달 후 최소 3초 유지** 샘플러를 비교한다. 속도·자세·방향별 적용 명령 점유율을 기록한다. 이후 동일 총 plateau 노출에서 전환 횟수를 맞춘 대조를 둔다. D1은 reward sweep과 별도 실험이다. 과거 순수 회전 노출 실험은 재사용한다.

## 5. 구현, 자동화, 산출물과 자원

| 대상 | 계획한 변경 및 검증 |
|---|---|
| **학습 설정과 계측** | 학습 진입점에 두 weight override와 실효 설정 기록을 추가한다. 기존 `flat_env_roll_pitch_height_cfg.py`의 함수와 weight 객체를 재사용한다. 보상 합의 일치, dt 단위, stateful 보상 재호출 방지, 인자 생략 시 원래 설정 재현, 잘못된 부호·비유한 값 거부를 검사한다. FlashSAC `agent.py`, `update.py`의 선택적 관측 전용 계측은 같은 batch에서 로깅 on/off의 업데이트·BN 상태·난수열을 비교한다. Phase 1 replay 학습 스키마는 기존 계약을 따른다. |
| **평가 실행기** | `test/evaluate_control_characteristics.py`의 CKPT와 Native 사례를 `--checkpoint`, `--scenario-manifest`, `--source-root`로 매개변수화하는 것이 계획 사양이다. `test/analyze_control_characteristics.py`와 기존 속도 평가기의 ONNX 검증·병렬 worker를 재사용한다. 실제 로드된 해시, training-source manifest, requested·limited·applied 명령과 pre/post 물리 틱을 확인한다. 기존 실행기의 기본 행동도 회귀 검사한다. |
| **실험 큐** | Manifest에 실험 ID, 부모 actor/critic 해시, 코드와 환경 diff, 3종 seed, 보상·배율, 학습·평가 budget, solver, 장치와 버전, 종료 상태를 기록한다. 큐는 학습 완료와 해시 확인 → ONNX parity → S1 → 승격 후보 S2/S4 → paired report 순이다. 중단 후 재개 시 완료 manifest가 현 설정과 일치하는 조건만 건너뛴다. |
| **W&B와 지역 저장** | `group=posture_height`, `job_type=train/eval`, 동일 vector step 축을 사용한다. 기본 모드는 offline이며 로컬 JSONL을 원장으로 둔다. 계획 산출물 루트는 `docs/exp/YYYY-MM-DD/posture_height/`다. `protocol`, `run_index`, `manifests`, `train_metrics.jsonl`, `reward_terms`, `support`, `command_occupancy`, `episodes`, `paired_metrics`, `pareto`, `decisions`를 보존한다. |
| **산출물 형식과 그림** | 표는 CSV/Parquet, 상세 사례는 타임스탬프·좌표계·단위를 포함한 NPZ, 그림은 PNG/PDF를 사용한다. 운전조건×높이 MAE, 원본 요청·적용·실제 시간 응답, 속도 비열등 forest plot, Pareto 전선, replay 정규화와 support 점유, 관절·토크·접촉 여유를 그린다. 전체 DR은 요약값을 저장하고 대표·최악·실패 짝의 상세 물리 틱을 보존한다. |
| **Phase 3 인터페이스** | 관측 필드 버전, estimator/history 초기화·reset·timestamp를 학습, ONNX export, Python Sim2Sim adapter, 실기 C++ adapter에 함께 정의한다. Oracle manifest에 `simulation_only`를 넣는다. 38→8 기존 번들은 독립적으로 재생 가능하게 보존한다. |
| **Phase 4–5 인터페이스** | Vector reward/cost, n-step 경계, 목적별 target·critic과 checkpoint migration을 별도 버전으로 관리한다. |
| **Phase 6 인터페이스** | 공칭 제어기, residual, 최종 saturation과 fallback을 각각 검증한다. |

[기존 학습 진입점](../../../mj_lab/scripts/train.py) · [기존 폐루프 평가](../../../test/evaluate_control_characteristics.py) · [기존 분석기](../../../test/analyze_control_characteristics.py) · [Phase 1 사전 규약](posture_height_phase1/protocol.md)

### 계산 자원과 실행 횟수

계획 당시 장치는 RTX 5070 12 GB 한 장이었다. 4,096 환경에서 원본 약 74.8k 전이/s, 동등 fine-tune 약 78–80k 전이/s를 관측했다. 10k vector step 순수 학습은 약 **8.5–9.2분**, 진단·저장 포함 추정치는 **10–15 GPU분/회**다. 새로운 로깅과 복수 critic의 처리량은 첫 실행에서 추정치를 갱신한다.

| 범위 | 횟수와 비용 |
|---|---|
| P1 필수 탐색 | B1 1회 + H 3회 = **4회**, 약 40–60 GPU분. 자세 단독·조합까지 모두 포함하면 **8회**, 약 80–120 GPU분이다. B0 학습 비용은 0이다. |
| P1 최종 반복 | 후보 1–2개 × 추가 seed 2개 = **2–4회**. 통상 총 **6–12회, 약 1–3 GPU시간**이다. 대조 재학습, 경계 seed, 20k 연장, scratch는 별도다. Scratch 85k 한 쌍은 약 **2.4–3 GPU시간**을 추가한다. |
| P1 평가 | 5k 대표 조건, 10k 탐색의 후보별 수십 건, 최종 정책·seed별 공칭 수백 건 및 Native `8×32=256` DR episode다. 보관한 60초 Sim2Sim 완료 사례는 통상 4–5초/건이었다. CPU 4–8 worker와 Native 벡터화를 기준으로 export·평가·집계 약 **1–4시간**을 배정하고 첫 S1 실측으로 갱신한다. |
| 조건부 이후 단계 | 1-seed 탐색에서 P2 4–6개, P3 기존 2셀을 제외한 최대 6개 oracle 군과 유망 추정기 2–4개, P4 2–4개, P5 진단 후 2–3개, P6 모델 단독 후 1–3개 학습군을 예상한다. 각 단계에서 최선과 대조군만 다중 seed로 확대한다. 새 critic·history·QP의 비용은 첫 파일럿에서 측정한다. |

## 6. Sim2Real 검증 및 연구 종료

1. **데스크톱 계약 검증** · 선정 actor·ONNX·config 해시를 고정하고 Python과 C++에 동일 IMU·encoder·joystick 시계열을 입력한다. 요청 높이, 500 Hz 스위치 적분, 50 Hz actor 입력, 관절별 목표와 토크를 비교한다. `0.335→0.370 m` 요청은 학습 rate에서 **1.75초**, 실기 스위치 최대 rate에서 **0.70초**가 걸린다. 두 궤적을 각각 재생해 정상상태 성능과 조작 속도에 따른 과도오차를 평가한다.
2. **읽기 전용 하드웨어 계측** · 정책 번들과 residual 상태, IMU·encoder·CAN의 시각, motor current/torque report와 계산 토크를 기록한다. 모션캡처 또는 보정한 외부 높이·자세·속도 기준계를 `base_link`에 정렬한다. IMU+encoder 추정과 외부 기준 간 offset, 지연, 접촉 의존 오차를 먼저 측정한다. 제어 입력과 성능 정답에 독립성을 확보한다.
3. **별도 승인 후 단계적 실기 시험** · 소프트웨어 출력 차단 dry-run → 지지 상태 부호·범위 확인 → 공칭 정지 → 작은 상·하 높이 변화 → 저속 전·후진 높이 → 낮은 yaw 곡선 순이다. 동일 바닥·배터리·하중에서 원본과 후보의 시험 순서를 교차한다. 전도 방지·비상정지·watchdog 및 온도·전류·관절 한계는 실제 드라이브 사양과 시험 책임자가 확인한 값으로 고정한다. 실제 운용 허가 범위는 그 검증에서 정한다.
4. **종료 판정** · 독립 공칭·랜덤화 조건에서 **각 주행모드 속도 보존, 주행 Height 개선, Roll/Pitch 양축 개선, 정지·전환·안정성 보존**이 충족되면 현재 구조의 시뮬레이션 최종 후보를 고정한다. 실기 연구의 종료 조건은 같은 해시와 독립 계측으로 효과를 재현하는 것이다.

Phase 1의 첫 판정은 **Height 보상 `−10→−50/−100/−250`만 변경했을 때, 약 71 mm였던 주행 높이 오차를 50 mm 이하로 줄이면서 속도와 정지 성능을 보존하는 후보가 있는지**다.
