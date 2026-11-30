# 정지 개선 실험 결과

실행 도메인 · DESKTOP_DRY_RUN, TRAINING_SIM, VALIDATION_SIM

B0는 model_85000이다. 드리프트 변경률은 독립 제동 판정 이후의 큰 drift 조건을 동일 가중한다. 미정지와 신규 접촉 실패는 별도로 집계한다.

[실험 계획](velocity_prioritized_posture_plan.md) · [정지 진단](stop_diagnostics.md) · [학습](train/) · [원자료](eval/) · [기존 B0의 자세 시간표 탐색](cp0/B0/)

| 처리 | Vector step | 채점 완료 도메인 |
|---|---:|---:|
| legacy_s42 | 10000 | 3/3 |
| reward_s42 | 10000 | 3/3 |
| observation_s42 | 10000 | 3/3 |
| both_s42 | 10000 | 3/3 |
| scratch_legacy_s42 | 85000 | 3/3 |
| scratch_both_s42 | 85000 | 3/3 |

| 처리 | 도메인 | 보호 위반 수 | 정지 후 최대 drift 개선율 | 승격 |
|---|---|---:|---:|---|
| both_s42 | sim100 | 171 | 42.1% | False |
| both_s42 | sim1 | 148 | -48.3% | False |
| both_s42 | native | 156 | -3.5% | False |
| legacy_s42 | sim100 | 135 | -93.5% | False |
| legacy_s42 | sim1 | 135 | 63.3% | False |
| legacy_s42 | native | 138 | 66.1% | False |
| observation_s42 | sim100 | 325 | -625.7% | False |
| observation_s42 | sim1 | 326 | -2234.2% | False |
| observation_s42 | native | 327 | -1153.9% | False |
| reward_s42 | sim100 | 198 | -999.3% | False |
| reward_s42 | sim1 | 217 | -2879.7% | False |
| reward_s42 | native | 206 | -1861.0% | False |
| scratch_both_s42 | sim100 | 153 | 89.1% | False |
| scratch_both_s42 | sim1 | 135 | 67.7% | False |
| scratch_both_s42 | native | 121 | 81.9% | False |
| scratch_legacy_s42 | sim100 | 125 | 77.0% | False |
| scratch_legacy_s42 | sim1 | 128 | 51.9% | False |
| scratch_legacy_s42 | native | 126 | 75.2% | False |

위반 유형 상위 항목

- observation_s42, sim100, motor 89건
- observation_s42, native, motor 89건
- observation_s42, sim1, motor 88건
- both_s42, sim100, motor 70건
- scratch_both_s42, sim100, motor 63건
- scratch_both_s42, sim1, motor 61건
- both_s42, sim1, motor 52건
- both_s42, native, motor 49건
- scratch_both_s42, native, motor 48건
- reward_s42, sim1, late_regression 47건
- observation_s42, sim100, late_regression 46건
- reward_s42, sim1, all_regression 46건

[짝지은 정지 지표](analysis/st2_stop_pairs.csv) · [보호 기준 위반](analysis/st2_gates.csv) · [운전별 추종 지표](analysis/st2_tracking.csv)

## 단계 판정

warm-start와 scratch에서 3도메인 동시 승격 후보가 나오지 않았다. 정지 및 주행 보호 기준에 따라 자세 커리큘럼의 진입 조건은 미충족이다.
