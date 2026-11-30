# CU0 결과 · 자세 목표 체류와 속도 보호

실행 도메인 · TRAINING_SIM, VALIDATION_SIM, DESKTOP_DRY_RUN  
증거 상태 · 학습·평가 PASS, 공동 승격 FAIL  
기준 정책 · model_85000 Actor SHA-256 011c043642752e3e4adc51f8d401d9dbbce8a9d2d98948f813358fde6eb893a5

두 군은 기존 정지·속도·자세 보상과 원본 자세 rate로 B0에서 각 10k를 추가 학습했다. 4,096환경에서 군당 40.96M 전이, 19,948 learner update다. 평가에서는 Native, Sim2Sim impratio 100, Sim2Sim impratio 1에서 각각 기존 23조건과 별도 제동 4조건을 사용했다. Native 초기 draw와 요청 배열은 양 군 및 B0에서 정확히 일치했다. [프로토콜](protocol.md) · [실효 학습 설정](train/) · [세 도메인 결과](analysis/screen.csv)

| 지표 | B0 | 기존 재표본 10k | 3초 체류 10k |
|---|---:|---:|---:|
| Sim2Sim impratio 100 핵심 주행 Height MAE (mm) | 42.78 | 22.24 | 15.13 |
| Sim2Sim impratio 1 핵심 주행 Height MAE (mm) | 28.09 | 16.47 | 12.38 |
| Native 핵심 주행 Height MAE (mm) | 20.76 | 16.05 | 11.09 |
| Sim2Sim impratio 100 높은 후진 vx MAE (m/s) | 0.0087 | 0.1527 | 0.0398 |
| Sim2Sim impratio 1 높은 후진 vx MAE (m/s) | 0.0024 | 0.1285 | 0.0550 |
| Native 높은 후진 vx MAE (m/s) | 0.0025 | 0.1285 | 0.0549 |

높이 변화가 5 mm 이상인 샘플에서 적용 목표에 도달한 뒤 3초 이상 지난 표본의 비율은 순수 전진 44.56→48.11%, 후진 44.93→47.94%, 좌회전 44.26→47.74%, 우회전 44.72→48.15%였다. 곡선 네 방향에선 약 2.8–3.0%p 높아졌다. 데이터는 훈련 중 100 vector step마다 수집한 표본이다. 정책 때문에 실제 조기 종료와 상태 방문 분포도 달라질 수 있다. [훈련 명령 표본](analysis/exposure.csv)

3초 체류군은 B0 및 동일 budget의 기존 재표본군보다 Height 오차가 작았다. 높은 후진의 속도 회귀도 재표본 대조군보다 작았다. B0 대비 후진 vx 비열등 한계 +0.01 m/s를 세 도메인 모두 넘었으므로 승격하지 않았다. 관측된 체류와 성능 변화는 seed 42 및 이 훈련 예산에 한정된다. [운전별 추종](analysis/tracking.csv) · [보호 위반](analysis/protection_failures.csv)

CU1에서는 절반의 환경에서 기존 속도 분포를 유지하고 나머지에서 정지·직진·회전·곡선을 층화한다. 속도 층화와 자세 체류 규칙은 두 군 공통이다. Height 초기 범위 0.320–0.350 m와 비점진 전체 범위 0.270–0.420 m를 같은 초기화·보상·학습량에서 비교한다. 기존 Roll/Pitch 보호 시나리오도 계속 평가한다.
