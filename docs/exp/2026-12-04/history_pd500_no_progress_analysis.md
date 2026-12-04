# TITA 500 Hz PD 감소율 제거군 제어 성능 분석

- 실행 도메인 `VALIDATION_SIM`, 200K Scratch 체크포인트 `main-no_progress`, 학습 seed 42, 평가 seed 84379
- Actor SHA-256 `2ecc9161b53ec8f860dbb54b180badfa99b5fe4625e628dc4aec04c49134f492`
- Base-only, Actor 50 Hz, PD 500 Hz, 물리 2 kHz(0.5 ms)
- 기존 Base-only 성능 판정 `FAIL`, 실기 `NOT_TESTED`

우측 바퀴의 토크 포화는 주행 중 자세 변경에서 두드러졌다. 대표 회전 명령의 Yaw rate 추종은 양호했고, 영 Yaw 명령에서는 작은 편향이 누적돼 정지 방향 유지 기준을 넘었다. 대표 조건에서 Roll·Pitch·Height는 세 축의 정상상태 기준을 충족했다. 경계 조건에서는 양의 Roll과 음의 Pitch 추종 오차가 컸다. [최종 평가 보고서](history_pd500_evaluation.md) · [채점 원본](../2026-12-03/pd500_local_main/evaluation/main-no_progress/report.json)

## 분석 조건

Native와 Sim2Sim `impratio=1`, `impratio=100`에서 각각 대표 35건과 경계 56건을 평가했다. 세 설정 모두 대표와 경계 전 건에서 안전 판정을 통과했다. Native 복합 외란도 320/320건이 안전했다. 자세와 Yaw rate 오차는 50 Hz 차체 상태에서 실제 적용 명령을 빼서 계산했다. Roll·Pitch 오차는 ±π로 래핑했다. 정상상태는 각 완주 구간의 마지막 10초를 사용했다. 대표 정상상태 요약은 30초 이상인 32개 구간에 동일 가중치를 줬다. 300초 정지의 방향 이탈은 구간 전체에서 따로 계산했다. [Native 대표 manifest](../2026-12-03/pd500_local_main/evaluation/main-no_progress/native/representative/manifest.json) · [Sim2Sim 대표 manifest](../2026-12-03/pd500_local_main/evaluation/main-no_progress/sim2sim/representative/sim1/pose_step_drive/manifest.json)

## 좌우 바퀴 토크 비대칭

`joint_left_leg_4`와 `joint_right_leg_4`의 500 Hz 제어 토크를 사용했다. 두 바퀴의 양의 회전축은 평가 초기 자세에서 같은 방향이다. 평균 절대 토크는 바퀴별 부하 크기를, 부호가 있는 `τR−τL` 평균은 지속적인 차동 토크를 보여준다. 포화율은 좌우 ±12 N·m 한계에 도달한 샘플 비율이다. 기존 채점과 동일하게 Native는 기록된 제어 입력, Sim2Sim은 클리핑 전 PD 출력을 사용했다. 대표 전체 포화율은 35개 사례의 시간 비율을 동일 가중치로 평균했다. [바퀴 축과 토크 한계](../../../sim2sim/robot/tita/mujoco_corrected/robot.xml) · [포화율 집계 코드](../../../test/report_pd500_policy.py)

| 평가 설정 | 대표 전체 포화율 좌 / 우 | 주행 중 자세 변경 전 10초 포화율 좌 / 우 | 자세 변경 후 마지막 10초 포화율 좌 / 우 | 자세 변경 후 평균 절대 토크 좌 / 우 |
| --- | ---: | ---: | ---: | ---: |
| Native | 0.045% / 0.485% | 0.08% / 0.44% | 0.06% / 2.80% | 2.15 / 3.66 N·m |
| Sim2Sim `impratio=1` | 1.036% / 2.072% | 0.42% / 0.88% | 0.00% / 7.28% | 3.99 / 5.87 N·m |
| Sim2Sim `impratio=100` | 1.727% / 3.718% | 0.58% / 1.38% | 0.00% / 7.94% | 3.67 / 5.63 N·m |

`pose_step_drive`는 `vx=0.8 m/s`, `wz=0.8 rad/s`를 유지하면서 Roll `+10°`, Pitch `+5°`, Height `370 mm`를 요청한다. 같은 속도·Yaw·높이에서 Roll과 Pitch가 0인 `curve_height`의 우측 포화율은 Native 0.22%, Sim2Sim 0.84% / 1.20%였다. 자세 변경 후에는 세 설정 모두 우측 평균 절대 토크가 1.51~1.96 N·m 컸으며, 부호가 있는 `τR−τL` 평균도 +0.357~+0.365 N·m였다. [Native·Sim2Sim 제어 로그 위치](../2026-12-03/history_pd500_scratch.md#로컬-원본)

| Native 사례 | 마지막 10초 평균 절대 토크 좌 / 우 | 평균 `τR−τL` | 포화율 좌 / 우 | 마지막 10초 Yaw rate 편향 |
| --- | ---: | ---: | ---: | ---: |
| 정지 | 2.48 / 2.75 N·m | −0.0003 N·m | 0.00% / 0.38% | −0.0081 rad/s |
| 공칭 전진 | 2.35 / 2.68 N·m | −0.0023 N·m | 0.00% / 0.00% | −0.0142 rad/s |
| 공칭 후진 | 2.66 / 2.97 N·m | +0.0001 N·m | 0.00% / 0.64% | +0.0045 rad/s |

정지에서 우측 평균 절대 토크가 더 컸지만 지속적인 차동 토크의 평균은 0에 가까웠다. 공칭 전진에서는 양쪽 바퀴 포화율이 0%였으며 60초 동안 방향이 48.4° 변했다. 포화율과 토크 크기만으로 Yaw 편향의 원인을 특정할 수 없다. 이 로그는 관절 제어 입력을 기록하며, 바퀴의 접촉력과 미끄럼을 분리한 인과 검증은 수행하지 않았다. [Native 상태 로그 위치](../2026-12-03/history_pd500_scratch.md#로컬-원본)

## Yaw 제어 성능

| 평가 설정 | 활성 Yaw 구간 정상상태 MAE, 12개 평균 | `+1 / −1 rad/s` 제자리 회전 MAE | 300초 정지 평균 Yaw rate | 300초 정지 최대 방향 이탈, 언랩 |
| --- | ---: | ---: | ---: | ---: |
| Native | 0.0176 rad/s | 0.0169 / 0.0127 rad/s | −0.0080 rad/s | 138.0° |
| Sim2Sim `impratio=1` | 0.0268 rad/s | 0.0239 / 0.0222 rad/s | −0.0182 rad/s | 312.2° |
| Sim2Sim `impratio=100` | 0.0240 rad/s | 0.0256 / 0.0157 rad/s | −0.0100 rad/s | 177.3° |

Native 제자리 좌·우 회전은 각각 0.16초와 0.12초에 추종 오차 ±0.12 rad/s 이내에 들어가 0.5초 이상 유지됐다. 오버슈트는 7.4%와 4.6%, 마지막 10초 평균 병진 속도는 각각 0.0140 m/s와 0.0141 m/s였다. 활성 Yaw의 정상상태 MAE·RMSE 기준은 대표 구간 41/41개에서 세 설정 모두 충족했다. 이 집계에는 600초 명령 시퀀스의 반복 구간이 포함된다. 경계 활성 Yaw 구간에서는 Native 17/18, Sim2Sim 16/18 및 17/18이었다. 단독 `±3 rad/s` 회전은 세 설정에서 모두 Yaw 축 기준을 충족했다. [구간별 Yaw 채점](../2026-12-03/pd500_local_main/evaluation/main-no_progress/report.json)

| 정지 평가 | 방향 이탈 상한 | Native | Sim2Sim `impratio=1` | Sim2Sim `impratio=100` |
| --- | ---: | ---: | ---: | ---: |
| 60초 정지 | 3° | 27.35° | 61.34° | 32.47° |
| 전진 후 정지 20초 | 3° | 9.11° | 19.61° | 11.13° |
| 후진 후 정지 20초 | 3° | 9.12° | 19.64° | 10.64° |

전·후진 후 20초는 기존 채점에서 제동 완료로 검출한 시점부터다. 300초 정지의 기존 상한은 6°다. `impratio=1`의 312.2°는 각도 래핑을 풀어 계산한 값이며 기존 채점의 래핑 값은 179.99°다. Native 센서 단일 외란 64건에서 정지 Yaw MAE 중앙값은 0.0536 rad/s, 방향 이탈 중앙값은 81.0°였다. 공칭 정지의 0.0140 rad/s와 27.35°보다 컸다. [정지 채점 코드](../../../test/score_history_policy.py) · [센서 단일 외란 점수](../2026-12-03/pd500_local_main/evaluation/main-no_progress/native/sensor/absolute_scores.json)

## Roll·Pitch·Height 추종

| 평가 설정 | 대표 32구간 평균 MAE, Roll / Pitch / Height | 경계 정적 36건 평균 MAE, Roll / Pitch / Height | 경계 정적 자세 기준 충족 |
| --- | ---: | ---: | ---: |
| Native | 0.34° / 0.31° / 3.13 mm | 17.44° / 5.36° / 2.33 mm | 8/36 |
| Sim2Sim `impratio=1` | 0.34° / 0.87° / 4.75 mm | 17.74° / 5.49° / 3.21 mm | 8/36 |
| Sim2Sim `impratio=100` | 0.35° / 1.01° / 4.35 mm | 17.97° / 5.62° / 2.93 mm | 8/36 |

정상상태 자세 최소 기준은 MAE (Roll 3°, Pitch 3°, Height 20 mm), RMSE (4.5°, 4.5°, 30 mm)다. 대표 32구간은 세 설정 모두 자세 세 축의 기준을 충족했다. Native 단축 경계 명령에서 Roll `+30° / −30°`의 실제 평균은 `+1.2° / −14.8°`, Pitch `+15° / −15°`의 실제 평균은 `+14.5° / +3.5°`였다. Sim2Sim 두 설정에서도 `+30°` Roll의 실제 평균은 약 `+2°`, `−15°` Pitch의 실제 평균은 약 `+2~3°`였다. [Native 경계 점수](../2026-12-03/pd500_local_main/evaluation/main-no_progress/native/edge/absolute_scores.json) · [Sim2Sim 경계 점수](../2026-12-03/pd500_local_main/evaluation/main-no_progress/report.json)

`pose_step_stop`과 `pose_step_drive`에서 실제 적용 Roll·Pitch·Height 명령은 요청 후 각각 1.18초, 0.60초, 1.76초에 최종 목표에 도달했다. 세 설정 모두 각 적용 명령의 도달 시점부터 오차가 허용대역 안에 0.5초 연속 머물렀다. 기존 채점의 정착 시간 0.00초는 이 시점을 기준으로 한다. 주행 중 자세 변경 후 370 mm 명령에 대한 실제 평균 높이는 Native 363.0 mm, Sim2Sim 362.0 mm와 361.8 mm였다. Native에서 같은 주행 조건으로 높이만 370 mm를 주면 366.4 mm였다. [자세 변경 명령과 상태 로그 위치](../2026-12-03/history_pd500_scratch.md#로컬-원본) · [자세 과도응답 채점](../../../test/score_history_policy.py)

Native 복합 외란의 `combined` 명령 64건에서 Roll·Pitch·Height MAE 중앙값은 0.47°, 1.20°, 8.48 mm였고, 95백분위는 1.37°, 2.54°, 13.17 mm였다. 같은 구간의 Yaw MAE 중앙값과 95백분위는 0.0580 rad/s와 0.1052 rad/s였다. 바퀴 포화율 95백분위는 좌 0.42%, 우 5.03%였다. 이 결과는 한 학습 seed의 시뮬레이션 관측이다. [Native 복합 외란 점수](../2026-12-03/pd500_local_main/evaluation/main-no_progress/native/combined/absolute_scores.json) · [Native 복합 외란 제어 로그 위치](../2026-12-03/history_pd500_scratch.md#로컬-원본)
