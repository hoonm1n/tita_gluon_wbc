# TITA Dynamics-aware Command Generation과 Multi-frame History

동역학으로 검증한 주행·자세 목표와 전환 궤적을 생성하고, 50 Hz 고유감각 이력과 상태 추정값을 사용하는 단일 FlashSAC 정책을 scratch로 학습한다. 전후진·회전·제동·정지와 자세 추종을 함께 평가한다. `model_85000`(B0)은 동결 기준 정책이다. [초기 실행 및 진입 판정](../exp/2026-11-27/dynamics_aware_command_history/report.md)

## 근거와 우선순위

- B0 Native는 50 Hz 정책과 200 Hz PD·물리, Actor 38차원, Critic 42차원이다. 속도와 자세의 독립 샘플링 및 즉시 속도 변경은 물리적으로 어려운 다축 조합도 생성한다. 실기 C++은 50 Hz 정책, 목표 500 Hz 모터 루프, 0.5초 joystick timeout을 사용한다. 높이 스위치는 0.05 m/s로 요청을 적분하고 기존 Native 자세 참조는 0.02 m/s에서 제한된다. [제어 시스템 기술 자료](../exp/2026-11-24/tita_control_system_reference.md)
- H3의 곡선 다축 높이 편향은 −71.3→−2.6 mm, 속도 MAE는 0.024→0.176 m/s였다. 제동에 진입하지 못한 W1과 제동 후 고정 기준에서 멀어진 V25의 실패를 각각 다룬다. B0와 같은 보상의 warm-start도 회귀했으며 85k 정지 구조 scratch에서는 전체 승격 후보가 없었다. [Phase 1](../exp/2026-11-24/posture_height_phase1/phase1_report.md) · [후속 실험](../exp/2026-11-24/posture_height_followup/followup_report.md) · [Phase 3](../exp/2026-11-25/posture_height_phase3/phase3_report.md) · [원인 분석](../exp/2026-11-25/posture_tracking_root_cause/root_cause_report.md) · [정지 실험](../exp/2026-11-25/velocity_prioritized_posture/stop_experiment_report.md)
- 물리 제약을 만족하는 정상상태 해, 독립 피드백의 폐루프 유지, 정책 추종과 불확실성 검증을 각기 측정한다. 높은 자세 후진→제동, 전진 좌곡선→복합 자세, 저마찰 직진→정지부터 계산한다. 기존 궤적의 교차 seed 선형 `vx` 복원은 단일 프레임 0.150–0.161 m/s, 선택한 400 ms 이력 0.092–0.094 m/s였다. 높이에는 FK의 직접 추정 근거를 추가한다.

## 물리 영역과 명령 처리

요청 $c=(v_x,\omega_z,\phi,\theta,h)$의 초기 외곽은 기존 ±1.5 m/s, ±3 rad/s, ±30°, ±15°, 0.27–0.42 m다. 교정 MJCF의 공칭 질량은 25.691 kg, 바퀴 반경 0.0925 m, 초기 관절 자세의 track 0.567 m다. 전체 COM은 base 원점에 대한 FK로 계산한다. 바퀴 구름·미끄럼, 양륜 법선력, 마찰 원뿔, 6개 다리 hard limit, 구동 토크 60/12 N·m와 실제 속도 15/50 rad/s, 기존 PD 목표 범위를 검사한다. 구동기 온도·전압별 지속 한계는 별도 실기 검증 대상이다.

1. **Static.** $v_x=\omega_z=0$에서 IK·PD 정적 평형을 구한다.
2. **Steady state.** 직선·회전의 지속 상대평형 또는 유계 주기 해를 다중 초기값으로 구한다. $v_x\dot\psi$가 요구하는 횡력과 COM의 하중 이동, 자세·높이에 따른 다리 여유를 계산한다.
3. **Transient.** 현재 상태 $x$, 물리 파라미터 $p$, 도달 기한 $T$에서 모든 중간 틱의 $M\dot\nu+b=S^\top\tau_{PD}+J_c^\top\lambda$와 접촉·구동 제약을 만족하고, $T$ 이내 목표 유지 영역에 드는 입력 궤적의 목표 집합을 $\mathcal C_{\mathrm{feasible}}(x,p,T)$로 둔다. 궤적 최적화와 다른 적분기로 검증하고, 강건 운용에는 동일 피드백을 마찰·질량·COM·관성·구동·지연·센서 교란 및 양 solver에 적용한다.

경계의 수치 탐색 실패는 미결정이다. 저마찰에서 마찰 필요조건을 위반한 결합은 배제한다. 검증된 5축 셀과 시작 상태별 전환 간선·제동 경로를 버전 있는 희소 지도로 저장한다. 2축 그림은 다른 좌표를 고정한 단면이며, 새 조합은 5축에서 재검증한다. 곡률과 높이·자세에 따라 범위 여유를 바꾼다. [Ascento의 구름 제약·동역학](https://arxiv.org/abs/2005.11431) · [Generalized reference governor](https://www.et.byu.edu/~beard/papers/library/gilbertKolmanovsky02.pdf)

50 Hz에서 훈련과 RC가 같은 governor를 쓴다. 요청→조정 목표→적용 참조→실제 상태를 동일 timestamp 규약으로 남긴다. 검증된 내부 요청은 보존한다. 충돌할 때는 물리·제동 여유를 먼저 적용하고, 축별 범위로 정규화한 목표 수정 비용의 가중치 (4, 4, 1, 1, 2)를 사용한다. 상태별 경로에서 연속 5축 참조를 재생한다. 초기 물리 시험값은 전후 가속도 1.0 m/s², yaw 가속도 2.0 rad/s², Roll/Pitch/Height rate (0.15,0.15,0.02) SI, 속도축 jerk 3 m/s³다. 경로는 목표 도달과 제동을 모두 검증한다. 신뢰도 저하 시 감속·회복 간선을 조회하며, 그마저 없는 경우 watchdog으로 인계하고 요청 미도달을 기록한다.

새 정지 계약은 명시적 중립에서 `Moving → Braking → Hold`다. 독립 제동 기준은 평면속도 <0.10 m/s, |yaw rate| <0.15 rad/s가 0.20초 연속인 시점이다. 추정/GT 기준점을 각각 한 번 잡고, 외란이나 관측 신뢰도 하락 때에도 기준점을 유지한다. 새 이동 요청과 episode reset이 anchor를 해제한다. 반전 중 순간 영점은 제동 명령으로 해석하지 않는다.

최종 요청 비중은 공칭 정지 10%, 정지 자세 10%, 직선 15%, 제자리 회전 10%, 전후진 곡선 15%, 주행 중 자세·높이 15%, 제동·반전·재출발 15%, 연속 RC 10%다. 검증 여유가 큰 셀에서 전체 내부, 그다음 경계의 순으로 승격한다. 최종 경계 노출 10%, 이전 단계 참여율 ≥30%, 목표에 도달한 적용 참조의 기본 체류 3–6초, 20%는 10–20초다. 5k 간격 두 평가에서 도달 ≥95%, 생존 ≥99%, 모드별 최소 운용 통과 ≥80%를 충족하면 승격한다. 원 요청의 크기·방향·모드, Coverage, 조정과 지연, 도달 실패와 종료 이유를 기록한다.

## 관측, 보상과 학습 계약

33차원 프레임은 gyro 3, 투영중력 3, 상대 다리각 6, 다리·바퀴 속도 8, 직전 발행 정규화 action 8, 적용 명령 5다. `[400,280,180,120,80,60,40,20,0]` ms 순으로 이어 붙인다. 현재 전용 15차원은 참조 미분 5, 추정 $v_x,h$와 좌우 신뢰도 4, 제동·정지 플래그 2, anchor 상대 $x,y,\Delta\psi$ 3, 유효 이력 길이 1이다. **Actor 312, Critic 333**이다. Critic의 추가 항은 GT 속도·높이 4, 법선력 2, 양륜 종·횡 slip 4, GT anchor 상대 위치·heading 3, 적용 토크 8이다. Actor에는 배포 센서·추정량만 사용한다.

좌우 wheel-center FK와 rolling Jacobian을 공통으로 구현한다. 한쪽이 지면에서 뜨거나 시각이 오래되면 가중치를 줄인다. 두 바퀴가 같이 미끄러질 경우 동기화된 IMU specific force 또는 외부 계측으로 추정 오차를 검증한다. 고정 SI scale을 manifest에 저장한다. 현재 센서·참조·직전 action으로 프레임을 완성해 ring에 한 번 기록하고 그 뒤 추론한다. Reset은 선택 행만 첫 프레임으로 채운다. Terminal 관측을 먼저 저장하고, timeout은 terminal bootstrap을 사용한다. 21슬롯 환경별 ring, temporal encoder `297→256→128`과 최신 프레임/현재 특징 직접 연결, 256폭 Actor 2블록, 384폭 이중 Critic 각 2블록을 사용한다. [이륜이족 고유감각 이력](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2026.1788395/full) · [접촉 불확실성 상태 추정](https://arxiv.org/abs/2608.05975)

기존 8-action/PD·FlashSAC의 비대칭 분포 Critic·3-step·DR을 기반으로 한다. 추종 보상은 $b(e,s)=1/(1+(e/s)^2)$, $(v_x,v_y,\omega_z,h,\phi,\theta)$ 가중치 (2, .5, 1, 1, .5, .5), 폭 (.10, .08, .12, .020, 3°, 3°)다. 균형·동작 안정성·토크·부드러움과 구동·접촉 여유 비용, Hold의 고정 위치·heading 목표를 유지한다. command $c_k$로 action을 선택한 transition의 보상도 $c_k$에 맞춘다. raw, dt, n-step, return-정규화 후의 학습 신호 및 Critic support 경계 질량을 기록한다. [FlashSAC](https://arxiv.org/abs/2604.04539)

4,096환경×40초, seed 42, 200k vector step, batch 2,048, GPU FP32 replay 1M/워밍업 100k, `gamma=.99`, update/step 2, actor update period 2, `tau=.01`, 101 atom `[-5,5]`, temperature .01, 목표 entropy −3.82545, LR 3e−4→1.5e−4, 새 return normalizer $G_{max}=5$. 기본 replay는 약 5.21 GB다. B0의 모델·optimizer·replay·통계를 계승하지 않는다. 5k마다 checkpoint와 개발 평가, 25k마다 확장 평가한다. 최종 지도에서 3회 연속 개발 최소요건을 판정한다. 200k에도 개선 중일 때만 같은 실행을 최대 300k로 연장한다. 원인 기반 구조 변경 후에는 새 scratch를 시작한다. 최종 승격 판단이 표본에 민감하면 seed 43·44를 사용한다.

## 평가 및 실행 순서

평지 공칭 최소 기준은 조건별 $v_x/v_y/\omega_z$ MAE ≤0.10/0.08/0.12, Height ≤20 mm, Roll/Pitch 각각 ≤3°, 제자리 회전 잔류 `vx` ≤0.05 m/s다. 목표는 0.05/0.04/0.06, 10 mm, 1.5°, 잔류 0.025 m/s다. ±0.8 m/s 제동 최소 1.5초·0.45 m, 목표 1.0초·0.30 m다. 제동 후 20초 drift 최소 50 mm·3°, 목표 20 mm·1.5°다. 공칭 낙상·비의도 base/무릎 접촉·hard limit 위반은 0을 요구한다. 극단·DR 단면의 토크, slip, 최악 오차, 실패율을 공개한다. 정량값은 잠정 시뮬레이션 운용 기준이며 실기 독립 측정으로 확인한다.

| 단계 | 산출물과 진입 기준 |
|---|---|
| 0 기준선 | 체크포인트·소스·원자료 해시, 21개 정상상태 재채점, 대표 실패 추적. B0 상대 기준도 경보로 보존. |
| 1 물리 | 5축 정상상태 및 상태 의존의 전환·제동 지도. 5 ms 이하 독립 재생, 양 solver/접촉 모델 및 불확실성, 목표 유지·제동 검증. 대규모 탐색 예상 100–500 CPU·h와 2–12 GPU·h. |
| 2 관측 | 보류 로그의 관측 정렬, 정상 양륜 RMSE 0.08 m/s와 12 mm 이하, 신뢰도에 따른 오류, partial reset과 이력 경계 검증. |
| 3 통합 | 새 mjlab task·reference/stop/reward, 입력·부호·시간표 manifest. 동일 명령으로 Python/C++ 참조 재생. |
| 4 사전 검증 | `mj_lab/flash_sac.py`, `mj_lab/scripts/train.py`, Sim2Sim adapter, 실기 노드 경로에 bundle 연결. 4환경 100틱, 64환경 1k, 4,096환경 A100 smoke. Replay/timeout/ONNX/C++ 테스트 및 20 ms 주기 검사. |
| 5 본학습 | 200k 통합 scratch 한 실행. A100-80GB 한 장, 예상 6–16 GPU·h와 평가 별도. |
| 6 평가·반복 | S0 계약, S1 기존 23+4조건, S2 58개 속도/복합/장시간, S3 내부·경계·영역 밖 요청, S4 8층×32 draw 후 최종 8층×300. 동일 적용 명령의 정책과 동일 사용자 요청의 시스템을 각각 채점. |
| 7 배포 준비 | 잠금 bundle, Native/Sim2Sim, ONNX·C++ p99 전체 ≤10 ms, deadline miss 0. 실기 read-only→command-free→별도 승인 후 전도방지·E-stop·독립 계측 하에 저속부터 단계 검증. |

서버 작업은 `server/README_SERVER.md`와 GSAI 정책을 따른다. 워크스테이션의 짧은 SSH 명령으로 preflight, 잡 제출·조회·결과 회수만 수행한다. CPU는 `cpu-max16/nogpu`, GPU는 `A100-80GB/hpgpu` 1장, 초기 4 CPU·16 GiB, `--propagate=NONE`. Slurm job env와 노드 로컬 SSD를 사용하고 계산 잡 종료 전 checksummed archive를 회수한다. 중단 후 learner·replay·curriculum·RNG 복구를 동결 checkpoint의 warm start와 구별한다. 실행 로그와 자원은 `server/USAGE_LOG.md`, 실험 기록은 날짜별 `docs/exp/`에 남긴다.
