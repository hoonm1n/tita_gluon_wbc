# TITA Phase 3 · Body vx 관측 대조

도메인 `TRAINING_SIM`, `VALIDATION_SIM`, `DESKTOP_DRY_RUN`. 기준 B0 actor SHA-256 `011c043642752e3e4adc51f8d401d9dbbce8a9d2d98948f813358fde6eb893a5`. 실행 전 상태 `NOT_TESTED`. [전체 채택 기준](../../2026-11-24/posture_height_improvement_plan.md) · [Phase 2 결과](../../2026-11-24/posture_height_followup/followup_report.md)

- D0는 보관 평가 및 연속 전이로 고정 월드 변위, 속도, 바퀴 상태, 정지 보상의 기준점과 latch를 확인한다. D1은 기존·확장 초기 출력, 동일 틱 GT 및 legacy observation 경계를 확인한다.
- Z25/V25는 seed 42, 4,096 환경, 10k vector step, 85k warm start, Height L2 −25 및 자세 −5로 비교한다. Actor 39번째 입력만 0 또는 현재 몸체축 GT vx다. Critic 입력은 42차원이다. Replay/optimizer/return 통계는 새 상태로 시작한다. 1k/2.5k는 진단, 5k/10k는 S1 23조건 선별에 쓴다.
- 기존 S1 상대·절대 기준은 도메인별 적용한다. 25% 핵심 Height 개선은 보호 위반 수와 함께 판정한다. 학습된 Oracle의 동일 정책 입력 마스킹은 후진·곡선·정지에서 채널 의존도를 확인한다.
- 보호와 높이를 통과하면 paired seed 43·44를 검증한다. Oracle의 보호 회복이 한 도메인뿐이면 seed 43 한 쌍으로 확인한다. 후진·감속 회복 후 정지 실패가 기준점 이동과 함께 반복되면 정지 기준점 실험으로 분기한다. 속도·정지 회귀가 남으면 action과 접촉 경로를 우선 분석한다.
