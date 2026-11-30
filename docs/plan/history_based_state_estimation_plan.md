# TITA History 기반 강화학습과 상태 추정

Phase 1은 배포 가능한 IMU·엔코더·직전 액션·적용 명령으로 암묵적 상태를 학습한다. Phase 2는 Phase 1의 충분한 학습과 폐루프 진단을 바탕으로 명시적 `v_x, v_y, v_z, h` 추정 손실을 추가한다. 두 Phase는 독립 scratch 학습으로 진행한다. B0 `model_85000`은 공통 조건에서 평가할 고정 비교 정책이다. 물리 추정기 개선과 Feasible Command Generation 연구는 보류한다.

## Phase 1

- 50 Hz의 33개 센서·액션·명령 항을 `[400,280,180,120,80,60,40,20,0]` ms 순서로 저장한다. 현재 전용 엔코더 전진 변위와 IMU heading 누적값 2개를 붙여 Actor 입력 299개를 만든다. Critic에는 GT 선속도 3개, base 높이, 정지 기준 상대 오차 3개, 제동 모드와 시간 정보 3개를 붙여 309개를 만든다.
- 반대 seed로 평가한 두 B0 Native 로그에서 동일한 33개 현재 관측의 `v_x` 복원 RMSE는 0.1483·0.1596 m/s였다. 400 ms 이력에서는 0.0916·0.0921 m/s였다. Height 복원은 11.46·13.78 mm에서 10.66·13.55 mm로 바뀌었다. 이 수치는 오프라인 선형 probe다. [보관 로그](/home/kim/tita_ws/tita_gluon_wbc_heading/docs/exp/2026-11-24/posture_height_followup/diagnostics)
- Actor는 `297→256→128` encoder와 현재 35개를 연결한 FlashSAC 폭 256·2블록이다. 8개 정규화 액션, gain·PD·clip은 기존 계약을 사용한다. 더블 Critic은 폭 384·2블록·101 atom이며 encoder를 공유하지 않는다.
- 기존 속도·자세 표본 분포를 70%의 episode에서 사용한다. 30%는 대표 RC 시퀀스를 균등 배정하고 40초 episode 끝에 20초의 중립을 제공한다. 중립 이후에는 구름각 변화와 gyro로 정착을 판정하고 고정 기준점에서의 관측을 제공한다. 학습 보상은 별도로 보관한 고정 월드 기준과 GT 상태를 사용한다.
- seed 42, 4,096환경, 200k 벡터 스텝, replay 1M, warm-up 100k 전이, batch 2,048, learner 2회/step, actor 주기 2, γ=.99, n-step 3, target τ=.01, actor LR 3e−4→1.5e−4, 기존 return normalization `G_max=5`를 적용한다. 5k마다 평가본, 25k마다 replay 포함 복구본을 저장한다. 본학습의 조기 체크포인트는 개발 평가에 사용하고 150k·175k·200k에서 수렴을 확인한다. 미수렴 상태에서 개선 추세를 확인하면 최대 300k까지 같은 실행을 연장한다.

## 공통 평가

공칭 대표 RC는 기존 전후진·회전·복합 평가, 후진 곡선, 제동, 정지 후 재출발, 5분 정지와 10분 리모컨 시퀀스를 포함한다. 최대 속도·자세 조합은 한계 시험으로 평가한다. Native와 Sim2Sim 두 solver에서 동일 적용 명령과 초기 물리 상태를 사용하고, 안전·추종·과도응답을 각각 기록한다.

| 절대 지표 | 공칭 최소 | 목표 |
|---|---:|---:|
| `v_x` MAE/RMSE | 0.10/0.15 m/s | 0.05/0.08 m/s |
| `v_y` MAE/RMSE | 0.08/0.12 m/s | 0.04/0.06 m/s |
| yaw rate MAE/RMSE | 0.12/0.18 rad/s | 0.06/0.09 rad/s |
| Roll·Pitch 각 축 MAE/RMSE | 3°/4.5° | 1.5°/2.25° |
| Height MAE/RMSE | 20/30 mm | 10/15 mm |
| 제자리 회전 잔류 평면속도·10초 중심 이동 | 0.05 m/s·0.15 m | 0.025 m/s·0.075 m |
| ±0.8 m/s 제동 시간·거리 | 1.5초·0.45 m | 1.0초·0.30 m |
| 제동 후 20초 위치·heading drift | 50 mm·3° | 20 mm·1.5° |
| 5분 공칭 정지 | 0.15 m·6° | 0.075 m·3° |

공칭 시험에서 낙상, 비의도 차체·무릎 접촉, 관절 hard limit·최종 토크 한계 초과와 비유한 출력은 0건을 요구한다. DR에서는 최소 성공률의 단측 95% 신뢰하한 95%와 목표 98%를 보고한다. 채택은 B0 대비 보존율이나 개선율과 독립적이다. 지표는 잠정 시뮬레이션 요구사항이다. [TITA 실제 제동 자료](/home/kim/tita_ws/tita_gluon_wbc_heading/docs/exp/2026-11-27/dynamics_aware_command_history/report.md) · [이륜이족 외란 평가](https://pmc.ncbi.nlm.nih.gov/articles/PMC12431389/) · [차륜형 사족 MAE·RMSE](https://www.mdpi.com/2075-1702/14/5/568)

## Phase 2와 검증 순서

Phase 1 수렴 후 latent probe를 episode·seed·도메인으로 분할하고 제동·회전·자세 ramp·slip 오차를 분석한다. 명령 노출, 접촉, PD 포화와 관측 오류를 대조한다. 같은 이력에서 `v, h`의 동시각 GT를 복원하도록 작은 회귀 head를 추가하고 normalized Huber 보조 손실을 Actor 갱신에 합치는 설계를 기본 후보로 둔다. 추정값의 Actor 입력은 detach하고 SAC의 encoder gradient는 latent 경로로 흐른다. 정확한 head·손실 scale은 Phase 1 결과를 바탕으로 Phase 2 시작 전에 동결한다. 최종 정책은 추정 오차, 폐루프 제동·정지·추종, 실패율과 추론시간을 측정한 뒤 절대 요구사항으로 선정한다. [HIMLoco](https://junfeng-long.github.io/HIMLoco/static/pdfs/HIMLocomotion.pdf) · [이륜이족 concurrent estimator](https://www.sciencedirect.com/science/article/abs/pii/S1474034626003514)

실행 순서는 로컬 4·64환경 smoke, GT 차단·replay/timeout·ONNX/C++ 검증, GSAI 4,096환경 smoke, 본학습, 체크포인트 평가, Phase 2 설계·학습, 최종 평가다. GSAI 작업은 노드 로컬 SSD와 W&B offline을 사용한다. 현장 단계는 command-free 타이밍과 독립 센서 검증을 거쳐 별도 승인 하에 저속부터 진행한다. [클러스터 운영 정책](/home/kim/cluster/CLUSTER_POLICY.md) · [프로젝트 운영서](/home/kim/tita_ws/tita_gluon_wbc_heading/server/README_SERVER.md)

### Phase 1 평가를 반영한 Phase 2 실행 설정

200k 이력 정책은 대표 시나리오의 공칭 안전성을 충족했고 높이 추종을 개선했다. Native 5분 정지는 24 mm 이내였으며, 두 Sim2Sim 원본 모델에서는 2.54–2.61 m까지 이동했다. 시뮬레이터의 armature 차이를 통제하면 두 Sim2Sim에서 5분 변위가 약 19 mm까지 줄었다. 명령 유형·solver를 홀드아웃한 선형 probe에서는 전환 중 `v_x`의 복원 정보가 센서·액션 이력에 남아 있었고 Phase 1 latent의 선형 복원 정확도는 낮았다. 이 두 관측을 Phase 2의 모델과 학습 분포 설계에 사용한다. [Phase 1 평가](../exp/2026-11-27/history_based_state_estimation/report.md)

- Actor 외부 입력은 299개, Critic은 309개다. 공유 인코더의 128개 latent에 프레임당 IMU·엔코더·이전 액션 28개를 9개 시점에서 취한 252개의 skip 경로를 붙인다. Skip 경로는 `252→64` Linear–LayerNorm–SiLU다. 공유 latent와 skip 출력을 입력으로 쓰는 `192→64→4` 추정기에서 body-frame `v_x,v_y,v_z`와 바닥 기준 몸체 높이를 출력한다. 기존 Actor는 128개 latent, 현재 35개, 추정값 4개를 연결한 167개 내부 특징을 사용한다.
- 라벨은 같은 tick의 Critic 입력 299–302번에서 읽고 SI 단위로 복원한다. 높이 라벨의 원점은 0.335 m다. 오차를 `[0.10,0.08,0.12,0.020]`의 SI 스케일로 나눈 뒤 평균 Huber 손실을 적용한다. Actor Adam 갱신에 계수 0.10으로 합산한다. Actor의 SAC gradient는 latent로 전달하고, 추정값 연결부는 detach한다. Huber gradient는 추정기, skip 경로, 공유 인코더에 전달한다. Replay가 이미 저장하는 시각 동기화된 Critic 라벨을 재사용한다. 추론 그래프는 299개 입력에서 8개 액션을 반환한다.
- 훈련 DR은 바퀴 그룹과 다리 그룹의 armature를 각각 `U(0,0.010)` kg·m²로 환경마다 독립 추첨한다. 동일 그룹 안의 관절에는 동일한 값을 적용한다. 이 범위는 Native와 Sim2Sim의 모델 값에 근거한 시뮬레이션 범위다. 실기 등가 관성은 독립적으로 확인해야 한다. 보상, 자세율 제한, 명령 분포 및 episode 길이는 Phase 1의 검증 구성을 적용한다.
- seed 42의 독립 scratch 4,096환경·200k 벡터 스텝으로 시작한다. 학습률과 replay 설정은 Phase 1의 실제 실행 규약을 재사용한다. 5k마다 평가용 체크포인트, 25k마다 replay와 RNG를 보존한다. 로컬과 GSAI 4,096환경 smoke의 학습률·업데이트 수·복구본·ONNX를 확인하고 A100-80GB 1장/4 CPU/16 GiB, 최대 8시간으로 본학습한다.
- 기존 대표 35개와 경계 56개를 공통 절대 기준으로 평가한다. 기존 원본 Sim2Sim 두 solver와 Native를 판정에 사용한다. 별도 시험에서 armature 단일·복합 분포와 5분 정지, 10분 RC, 센서·외란을 사용한다. 추정기의 SI RMSE, bias, 95분위 오차를 동일 tick GT로 상태·조건별로 측정한다. 최종 정책 선정은 절대 폐루프 안전·운용 요건의 충족 여부에 따른다.
