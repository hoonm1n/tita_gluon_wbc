# TITA Height 우선 Reward Tuning 결과 · Phase 1

- 실행 도메인 · `TRAINING_SIM`, `VALIDATION_SIM`, `DESKTOP_DRY_RUN`
- 판정 · 기준선 재현과 실험 산출물 무결성 **PASS**. 속도·자세·정지 성능을 함께 만족하는 후보 선별 **FAIL**. 최종 후보 검증과 실기 적용 **NOT_TESTED**.
- 기준 정책 · `flat_roll_pitch_height/model_85000`. Actor SHA-256 `011c043642752e3e4adc51f8d401d9dbbce8a9d2d98948f813358fde6eb893a5`. 실험 브랜치 `agent/codex/posture-height-phase1`, 생산 코드 기준 `0de5f16`.

Height 가중치만 −10에서 −50, −100, −250으로 바꾼 세 학습군은 공칭 MuJoCo에서 주행 Height 평균 MAE를 원본 대비 **53~84%** 줄였다. Native에서도 동일한 개선 방향이 나타났다. 세 학습군 모두 적어도 한 운전 조건에서 속도 허용폭을 초과했다. H1은 후진 추종, H2는 곡선과 정지 유지, H3는 곡선 다축 추종과 정지 유지에서 크게 악화됐다. Phase 1의 사전 종료 분기를 적용했으며 기존 85k 정책을 평가 기준으로 유지한다. [6단계 연구 계획](../posture_height_improvement_plan.md) · [Phase 1 사전 규약](protocol.md)

## 1. 재개 근거와 실행 통제

중단 뒤 4개 10k 학습과 8개 Sim2Sim 체크포인트 평가의 완료 기록을 확인했다. 원본 학습 worktree와 평가용 85k 사본의 공통 파일 11개는 SHA-256이 모두 일치했다. 네 학습군이 기록한 원본 파일들의 해시, 원본 학습 소스 36개 해시, 실험 래퍼 해시와 5k·10k 환경·learner 설정을 다시 검사했다. 이전 계산은 이 검사와 평가 짝 검증을 통과해 재사용했다. Native B0는 기존 85개 배치와 후보의 23개 배치 사이에서 초기 월드 위치를 환경 원점 기준으로 환산한 값에 최대 약 0.48 μm 차이가 있었다. 후보와 같은 23개 배치 순서로 B0만 다시 평가했다. 해당 Native 기준선과 후보 4개의 기록된 초기 상태·물리 파라미터·초기 관측·요청 시계열은 배열 단위로 일치했다. [평가 재검증](final_analysis/evaluation_audit.json) · [Native B0 실행 로그](eval/B0_native_screen.log)

| 실험 ID | Height, 자세 가중치 | 10k Actor SHA-256 | 증거 |
|---|---:|---|---|
| B0 | −10, −5 | `011c043642752e3e4adc51f8d401d9dbbce8a9d2d98948f813358fde6eb893a5` | 동결 원본 |
| B1 | −10, −5 | `d72260464bb575988d4d4f1306cfca3b08678661c7e0440ad75fa5e062e4b84b` | [설정·학습·체크포인트](train/B1_s42/) |
| H1 | −50, −5 | `7abb8bcef82323faef2ca0c9fda72dfe1e7e7616390681007966868392473a76` | [설정·학습·체크포인트](train/H1_s42/) |
| H2 | −100, −5 | `e09ecf096bbd82f0324c793d407e28e81dfbef2c5a0e3d0288a61e7038cc4d16` | [설정·학습·체크포인트](train/H2_s42/) |
| H3 | −250, −5 | `52c658842b2c051876f7011917aa9a66cd51df58eea486203a20a0545c243a87` | [설정·학습·체크포인트](train/H3_s42/) |

- B1 및 H1–H3는 모두 85k actor·critic·target critic·temperature에서 seed 42로 시작했다. Optimizer, LR 진행 상태, reward normalizer, replay 및 pending n-step은 초기화했다. 각 군은 4,096 환경에서 10,000 vector step, 40.96M 환경 전이, 19,948 finite learner update까지 실행했다. Replay 용량 1M, 시작 100k 전이, batch 2,048, vector step당 2회 update, 3-step 및 원래 `[−5,+5]` critic support를 공통 적용했다. 환경·학습 설정 검사는 사전 규약에 지정된 가중치와 warm start 초기화 항목만 허용했다. [실효 학습 및 체크포인트 검사](final_analysis/training_audit.csv)
- 처음에는 trainer의 현재 CLI 기본값으로 10k를 지정했을 때 LR decay가 원본 200k update에서 20k update로 자동 변경됐다. 설정 검사에서 첫 update 전에 중단했다. 저장된 85k learner 설정을 래퍼에서 명시적으로 읽도록 한 뒤, 4개 군에서 decay 200k와 저장된 나머지 원본 설정을 확인했다. 실험 인자는 생산 trainer의 새 CLI 플래그 대신 `test/train_posture_phase1.py`를 통해 전달했다. [중단 기록](attempts/B1_config_guard.log) · [B1 실효 설정 차이](train/B1_s42/learner_diff.json)
- 진단 로깅의 첫 200-step 교차 실행은 최종 상태가 일치하지 않았다. 최초 동일 배치 진단에서도 FlashSAC 내부 파라미터 참조를 복제한 검사 방식에 문제가 있었다. 동일 모듈과 optimizer를 제자리 복원하고 2,048개 실측 replay 표본과 RNG를 동일하게 고정한 검사에서는, 진단을 끈 두 반복과 켠 반복의 206개 tensor, 업데이트 반환값, CPU/CUDA RNG가 일치했다. 이 결과는 한 learner update의 로깅 경계를 검증한다. 독립 GPU 학습 전체에 대한 bitwise 재현성은 확보하지 못했다. [독립 실행 비교](parity/comparison.json) · [수정한 동일 배치 검사](parity/paired_restored/paired_update.json)

## 2. 평가 체계와 기준선

- B0 Sim2Sim의 보관 궤적 8개를 재현했다. Actor 입력·출력, 몸체 GT, 적용 명령, clip 전후 토크, 접촉 배열을 보관 결과와 원소 단위로 대조했다. 모든 Sim2Sim 후보 비교에서 정책 파일의 위치·해시 이외의 실행 설정, 관절 순서, 초기 상태와 마지막 action, 요청·적용 명령이 각각의 B0 짝과 일치했다. 50 Hz actor, 200 Hz PD·물리, residual off, MuJoCo 3.10.0에서 `impratio=100`과 `1`을 따로 판정했다. 원본과 각 내보내기 체크포인트의 PyTorch–ONNX 비교는 256개 표본을 사용했다. 10k 정책 네 개의 최대 절대 차이는 (5×10⁻⁶) 미만이었다. [S0 재현](S0/reproduction.json) · [평가와 export 검사](final_analysis/evaluation_audit.json)
- B0는 Sim2Sim 141조건씩, Native 공칭 전체 85조건과 별도 S1 23조건을 확보했다. 후보는 Sim2Sim에서 5k당 5조건씩 40회, 10k당 23조건씩 184회, Native에서 10k당 23조건씩 92회를 평가했다. S1 Native와 Sim2Sim의 모든 후보가 60초를 완료했다. Sim2Sim의 기본 속도 분포, 범위 경계, DR·외란은 아래 별도 결과에 기록했다. [B0 전체 명령 구성](eval/B0/full_cases.json) · [S1 명령 구성](eval/B0/screen_cases.json)
- Height 주 지표는 전진·후진·좌우 제자리 회전에서 Height 0.370 m, 좌곡선 Height 0.370 m, 좌곡선 Roll/Pitch/Height 동시 명령의 6개 조건을 동일 가중한 50–60초 MAE다. `실제−적용`과 `실제−요청`을 각각 기록했다. 표의 채택 지표는 적용 명령 기준이다. 초기 과도응답은 요청 ramp, 목표 도달 후 2초, 각 전환 마지막 2초, 기존 회귀창 0.5–60초로 나눴다. 몸체 속도와 각속도는 body frame, 정지 변위와 경로는 월드 평면, Height는 평지 기준 `base_link` 높이다. 각도 오차는 wrap한 뒤 집계했다. [물리 지표와 시간창](final_analysis/tracking.csv) · [전환·경로 지표](final_analysis/transitions.csv)

## 3. 공칭 Height 성능

공통 6조건의 평균 Height MAE다. 괄호는 B0 대비 감소율이며 음수는 악화다. 두 solver는 별도로 해석한다.

| 정책 | Sim2Sim `impratio=100` (mm) | Sim2Sim `impratio=1` (mm) | Native (mm) |
|---|---:|---:|---:|
| B0 | 42.78 | 28.09 | 20.76 |
| B1 | 48.39 (−13.1%) | 36.91 (−31.4%) | 31.77 (−53.0%) |
| H1 | 20.20 (+52.8%) | 10.26 (+63.5%) | 9.46 (+54.4%) |
| H2 | 9.53 (+77.7%) | 6.73 (+76.0%) | 6.19 (+70.2%) |
| H3 | 9.79 (+77.1%) | 4.39 (+84.4%) | 4.10 (+80.3%) |

기본 Sim2Sim solver의 조건별 50–60초 Height MAE다. 모든 값은 mm다.

| 정책 | 정지 0.37 m | 전진 높이 | 후진 높이 | 좌회전 높이 | 우회전 높이 | 곡선 높이 | 곡선 다축 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 4.61 | 19.56 | 3.04 | 91.46 | 0.45 | 70.89 | 71.27 |
| B1 | 6.47 | 24.30 | 7.27 | 96.25 | 20.41 | 68.76 | 73.36 |
| H1 | 3.54 | 2.87 | 21.41 | 37.14 | 5.77 | 38.11 | 15.89 |
| H2 | 2.21 | 10.31 | 1.80 | 29.40 | 0.90 | 6.57 | 8.23 |
| H3 | 1.32 | 11.30 | 1.89 | 2.72 | 36.56 | 3.62 | 2.64 |

- H1–H3는 평균 25% 감소, 기본 solver 곡선 두 조건 50 mm 이하, 정지 0.37 m의 10 mm 이하를 달성했다. 개별조건 허용 악화폭 5 mm는 H1의 기본 solver 후진·우회전, H3의 기본 solver 우회전 등에서 초과했다. H2는 기본 solver에서 S1 보호 집합에 포함된 우곡선 높이 조건의 5 mm 기준을 초과했다. 기본 solver의 B1 대비 핵심 주행 Height MAE는 H1/H2/H3에서 각각 28.20/38.86/38.61 mm 감소했다. [Height 선별표](final_analysis/screen.csv) · [조건별 그래프](final_analysis/height_by_condition.png) · [요청·적용·응답](final_analysis/height_response.png) · [B0·B1 짝차](final_analysis/paired_deltas.csv)
- 5k에서 10k로 갈 때 기본 solver의 곡선 Height는 H1에서 9.10→38.11 mm로 악화됐고, H2에서 24.87→6.57 mm, H3에서 31.77→3.62 mm로 개선됐다. 곡선 다축의 순서와 변화량도 달랐다. 5k는 5개 조건 중간 진단이므로 10k S1 대신 채택에 사용하지 않았다. [5k와 10k 원자료 집계](final_analysis/tracking.csv)

## 4. 속도·자세·정지·안정성 보호

아래는 50–60초의 직접적인 보호 기준 위반 사례다. 속도 MAE 허용 증가는 운전 조건별 `vx/vy +0.01 m/s`, `wz +0.02 rad/s`다. 기존 절대 기준 `0.10/0.08/0.10`을 통과하던 조건의 유지 여부도 별도로 확인했다.

| 정책 | 기본 solver의 대표 회귀 | 대체 solver의 대표 회귀 |
|---|---|---|
| B1 | +1.2 m/s 전진 `vx` MAE +0.0445 m/s | 우곡선 높이 `vx` MAE +0.1085 m/s |
| H1 | 공칭 후진 `vx` MAE 0.0081→0.2388 m/s. 좌회전 높이 `wz` MAE 0.0027→0.1012 rad/s | 후진 높이 `vx` MAE 0.0024→0.1779 m/s. 공칭 우곡선 `wz` +0.0763 rad/s |
| H2 | 공칭 좌곡선 `vx` MAE +0.0632 m/s. 공칭 우곡선 `wz` +0.0488 rad/s | 공칭 좌곡선 `vx` +0.0330 m/s. 곡선 다축 `vy` +0.0300 m/s |
| H3 | 곡선 다축 `vx` MAE 0.0240→0.1760 m/s. +1.2 m/s 전진 `vx` +0.0842 m/s | 곡선 다축 `vx` MAE 0.0279→0.1748 m/s. 공칭 좌곡선 `vx` +0.1106 m/s |

- 공칭 정지에서 최대 변위는 기본 solver B0 0.717 m, B1 4.781 m, H1 0.018 m, H2 4.024 m, H3 4.922 m였다. H1도 순차 명령 후 마지막 정지에서는 기본 solver 최대 변위가 0.044→0.068 m로 잠정 허용 증가 0.02 m를 넘었다. H2/H3는 공칭 정지 및 이 전환 후 정지에서 1초 유지 정착 기준을 관측창 안에 달성하지 못했다. 기동·전환 정착시간, 경로 변위, heading, cross-track은 조건별 CSV에 보존했다. [전환 지표](final_analysis/transitions.csv) · [정지·경로·속도 위반 근거](final_analysis/gate_failures.csv)
- 기본 solver에서 Roll/Pitch 명령축 평균 MAE는 B0 1.46°/3.94°, H1 3.04°/0.99°, H2 0.65°/4.81°, H3 1.00°/3.68°였다. Roll과 Pitch는 각각 해당 단일축 정지, 정지 3축, 곡선 다축의 평균이다. H3의 Pitch 개선은 약 6.6%로 잠정 10%에 미치지 못했다. 보호 기준은 각 축 평균과 개별조건 악화를 따로 본다. [조건별 추종과 최악 회귀](final_analysis/operating_points.csv)
- S1의 Sim2Sim에서 4개 군 모두 신규 base·무릎 접촉, 조기 종료, XML 모델 위치 한계 및 URDF 속도 참조선 위반이 없었다. 여러 조건의 일부 관절은 B0 대비 torque RMS 증가 제한을 넘겼다. H1–H3의 S1 최대 포화율은 각각 약 0.033%였다. H3의 기본 solver 곡선 다축 선속도 signed error는 약 −0.176 m/s였고, 해당 조건 최대 관절 토크 포화율은 약 0.033%였다. H2/H3 정지 순이동에서도 토크 포화를 관측하지 않았다. 이 사례들은 토크 clip만으로 설명하기 어렵다. 근본 원인은 action, 접촉 및 정책 내부 적응을 함께 검증해야 한다. [토크·접촉·관절 지표](final_analysis/actuation.csv)
- 공칭 Pareto 분석은 핵심 Height, Roll, Pitch, 최악 `vx/wz` 회귀, 정지 최대 변위를 함께 사용했다. 5개 정책 모두 두 solver에서 하나 이상의 축에서 비교 우위를 가져 단순 비지배 집합에 남았다. 별도의 필수 보호 조건을 먼저 적용하면 선택 가능한 후보는 0개다. [Pareto 판정](final_analysis/pareto.csv) · [Height–속도 비교](final_analysis/height_speed_tradeoff.png)

## 5. Replay와 critic 진단

마지막 1k vector step의 학습 로그와 10k에서 추출한 replay batch를 함께 요약했다. 학습 Height 오차는 리셋되는 에피소드의 로그 값이며, S1의 60초 평가 지표와 다른 통계다.

| 군 | 마지막 1k 학습 Height 오차 (mm) | 마지막 1k Height 에피소드 항 | 절대 보상 항 중 Height 비중 | 10k 정규화 분모 | 10k raw → normalized n-step 중앙값 |
|---|---:|---:|---:|---:|---:|
| B1 | 31.11 | −0.01547 | 0.48% | 11.40 | 0.1404 → 0.01232 |
| H1 | 23.73 | −0.04558 | 0.93% | 2.46 | 0.1419 → 0.05758 |
| H2 | 26.32 | −0.05088 | 1.29% | 2.66 | 0.1415 → 0.05327 |
| H3 | 16.79 | −0.11661 | 1.74% | 6.46 | 0.1364 → 0.02111 |

- Height 가중치를 높이면 절대 보상 항에서 차지하는 비중이 커졌다. 반면 `D=max(√(Var(G)+ε), max|G|/5)`가 군마다 달라 normalized n-step 중앙값 순서는 가중치의 절댓값 순서와 달랐다. 각 군의 critic이 보는 스케일이 다르므로 raw weight의 배율을 그대로 learner 신호의 배율로 해석하기 어렵다. 이 차이는 보상 변경 이후 형성된 replay 분포와 정규화 상태를 포함한 결과다.
- 100 vector step마다 저장한 100개 실제 minibatch에서, projection 전 support 밖 확률질량의 최대는 모든 군을 통틀어 약 `3.08×10⁻⁹`였다. 양 끝 atom 질량 최대는 약 `5.44×10⁻⁹`였다. 사전 경보인 B1 대비 5%p 증가의 3회 연속 관측은 발생하지 않았다. 샘플링한 학습 구간에서 critic support clipping이 속도 악화의 주원인이라는 근거는 확보되지 않았다.
- 사전 설정된 모든 군이 동일 방식으로 보상을 새로 수집했으며, 원래 보상으로 추가 학습한 B1부터 주행 높이와 정지 성능이 바뀌었다. H군의 B0 대비 개선과 B1 대비 변화는 각각 사용 조건과 가중치 효과를 평가하는 짝이다. 단일 seed의 닫힌 루프에서 생긴 상호작용, 정책의 상태 정보 부족, 실제 물리 한계 및 목적별 gradient 간섭의 영향은 각각 미검증 상태다. [학습 통계](final_analysis/training_audit.csv) · [보상 정규화·support 진단 그래프](final_analysis/reward_diagnostics.png) · [H2 토픽별 학습 신호](train/H2_s42/terms.jsonl) · [H2 replay 진단](train/H2_s42/support.jsonl)

## 6. 강건성 기준선과 중단 결정

- B0 Native 결합 DR에서 256개 중 2개가 base 접촉으로 종료됐다. `stop` draw 11은 약 0.44초, `left_high` draw 26은 약 0.28초였다. Native DR는 저장된 물리·gain·delay·센서 분포를 사용했고 랜덤 push는 별도 조건으로 분리했다. B0 Sim2Sim에서는 Native 대표 물리 draw 64개와 별도 rate·PD·물리 적분·외란·저마찰 조건 25개를 실행했다. 이 중 `μ=0.2`에서 +1.2 m/s 전진 1건이 base 접촉으로 조기 종료했다. Sim2Sim DR draw에 매핑한 항목은 질량·COM·관성·접촉 마찰·관절 gain이다. Native의 센서 잡음과 actuator delay가 Sim2Sim draw에 그대로 복제되지는 않았다. [Native 실패·물리 지표](final_analysis/native_physical.csv) · [Native 적용 물리 draw](eval/B0/native_dr/draws.npz) · [Sim2Sim DR·외란 기준선](B0_stress/)
- H1–H3는 Height 평균은 개선했지만 두 solver의 속도·정지·자세·구동 보호 조건을 모두 만족하는 군이 없었다. 이에 따라 `H*`를 잠그지 않았다. O1/O2, HO1/HO2, seed 43·44 확대, 후보 S2–S4, 조건부 scratch 및 20k 연장 학습은 사전 분기에 따라 미실행이다. 특히 상위 후보 임의 선정은 강건성 검증의 전제와 달라진다.
- 이 결론의 범위는 고정된 FlashSAC 설정, 85k warm start, 10k budget, 세 Height 가중치, 단일 학습 seed의 선별이다. 개선율은 탐색 관측값이며 다중 학습 seed 신뢰구간을 추정하지 않았다. B0의 랜덤화 자료로 후보 안정성이나 Sim2Real 강건성을 판단할 수 없다. 실제 로봇 적용과 Phase 2 이후 실험은 미실행이다.

## 7. 저장 위치와 재현

| 산출물 | 위치 |
|---|---|
| 셋별 명령과 초기 상태, actor 관측·action, 적용 명령, 몸체 GT | [Sim2Sim 평가 원자료](eval/) · [Native 평가 원자료](eval/B0/native_screen/) |
| PD 전후, torque clip, 관절 상태, 접촉·slip, 물리 tick | 각 Sim2Sim 평가 폴더의 `physics.npz`, `events.csv`, `manifest.json` |
| 추종, 전환, 토크, paired delta, 게이트 상세, 평가 감사 결과 | [최종 분석](final_analysis/) |
| 학습 실행 설정, JSONL, 5k·10k 체크포인트, W&B offline | [학습군별 파일과 링크](train/) · [원래 W&B 저장 위치](../wandb/) |
| 테스트용 실행 코드 | [학습](../../../../test/train_posture_phase1.py) · [Sim2Sim](../../../../test/evaluate_posture_phase1.py) · [Native](../../../../test/native_posture_phase1.py) · [채점](../../../../test/report_posture_phase1.py) · [감사·집계](../../../../test/summarize_posture_phase1.py) |

최초 채점의 중간 산출물은 `analysis/`에 보존했다. 이번 재개에서 최종 점수와 감사 기록은 `final_analysis/`에 작성했다. 학습은 RTX 5070 12 GiB에서 군당 약 8.5–9.5분, 4개 군 합계 약 36분이 걸렸다. 저장된 실행 결과 기준 전체 학습량은 163.84M 환경 전이 및 79,792 learner update다. 모델·학습 로그·평가 원자료를 참조하는 링크의 대상 경로는 동일 worktree에서 유지한다.

저장된 체크포인트와 궤적을 다시 채점하는 명령이다.

```bash
root=docs/exp/2026-11-24/posture_height_phase1
out="$root/recheck"
~/venvs/tita_mjlab/bin/python test/report_posture_phase1.py "$root" \
  --include-extended-baseline --analysis-dir "$out"
~/venvs/tita_mjlab/bin/python test/summarize_posture_phase1.py "$root" \
  --analysis-dir "$out"
```
