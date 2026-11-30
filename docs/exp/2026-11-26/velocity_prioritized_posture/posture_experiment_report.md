# 자세 추종 개선 실험 결과

실행 도메인 · TRAINING_SIM, VALIDATION_SIM, DESKTOP_DRY_RUN

B0의 정지 보상·관측·제어 계약으로 학습했다. 속도·제동·정지·안정성은 여전히 채택 보호 조건이다.

[프로토콜](protocol.md) · [학습](train/) · [평가](eval/) · [명령 노출](analysis/exposure.csv)

| 처리 | 완료 학습 step | 채점 checkpoint |
|---|---:|---|
| original_s42 | 10000 | 10000 |
| plateau_s42 | 10000 | 10000 |
| height_small_s42 | 10000 | 2500, 5000, 7500, 10000 |
| height_full_s42 | 10000 | 10000 |
| rw1_s42 | 10000 | 10000 |

| 정책 | 도메인 | 핵심 Height MAE (mm) | B0 대비 개선 | 보호 위반 수 | Height 개발 통과 |
|---|---|---:|---:|---:|---|
| height_full_s42_10000 | sim100 | 21.42 | 49.9% | 107 | False |
| height_full_s42_10000 | sim1 | 8.89 | 68.3% | 81 | False |
| height_full_s42_10000 | native | nan | nan% | 183 | False |
| height_small_s42_10000 | sim100 | 35.14 | 17.8% | 160 | False |
| height_small_s42_10000 | sim1 | 4.17 | 85.2% | 142 | False |
| height_small_s42_10000 | native | nan | nan% | 233 | False |
| height_small_s42_2500 | sim100 | 16.95 | 60.4% | 191 | False |
| height_small_s42_2500 | sim1 | 11.54 | 58.9% | 199 | False |
| height_small_s42_2500 | native | nan | nan% | 279 | False |
| height_small_s42_5000 | sim100 | 29.51 | 31.0% | 152 | False |
| height_small_s42_5000 | sim1 | 16.33 | 41.9% | 148 | False |
| height_small_s42_5000 | native | nan | nan% | 258 | False |
| height_small_s42_7500 | sim100 | 7.54 | 82.4% | 169 | False |
| height_small_s42_7500 | sim1 | 8.25 | 70.6% | 155 | False |
| height_small_s42_7500 | native | nan | nan% | 231 | False |
| original_s42_10000 | sim100 | 22.24 | 48.0% | 145 | False |
| original_s42_10000 | sim1 | 16.47 | 41.4% | 114 | False |
| original_s42_10000 | native | 16.05 | 22.7% | 112 | False |
| plateau_s42_10000 | sim100 | 15.13 | 64.6% | 88 | False |
| plateau_s42_10000 | sim1 | 12.38 | 55.9% | 79 | False |
| plateau_s42_10000 | native | 11.09 | 46.6% | 82 | False |
| rw1_s42_10000 | sim100 | 31.58 | 26.2% | 186 | False |
| rw1_s42_10000 | sim1 | 27.27 | 2.9% | 194 | False |
| rw1_s42_10000 | native | 26.97 | -29.9% | 196 | False |

## 정상상태 속도 회귀 예시

- plateau_s42_10000 sim1 reverse_high vx MAE 0.0024 → 0.0550
- height_small_s42_10000 native stop_pitch vx MAE 0.0289 → 1.0129
- height_full_s42_10000 sim100 combined vx MAE 0.0240 → 0.1095
- rw1_s42_10000 sim1 combined vx MAE 0.0279 → 0.1919

[보호 위반](analysis/protection_failures.csv) · [물리 추종 지표](analysis/tracking.csv) · [정지 짝비교](analysis/stop_pairs.csv)

## 단계 판정

CU0에서 세 도메인의 Height·보호 동시 통과 정책이 나오지 않았다. 작은 Height 범위의 초기 단계와 비점진 범위를 같은 명령 분포에서 비교한다.
작은 Height 단계는 연속 두 보호 판정을 충족하지 못했다. 범위 확대와 Roll/Pitch 추가는 이 초기 단계 결과에 따라 보류한다.
