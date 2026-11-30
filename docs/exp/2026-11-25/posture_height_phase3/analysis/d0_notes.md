# Phase 3 D0 · 정지 기준점과 입력 시각

도메인 `DESKTOP_DRY_RUN`. B0 actor SHA-256 `011c043642752e3e4adc51f8d401d9dbbce8a9d2d98948f813358fde6eb893a5`. 증거 상태 `PASS`는 저장 자료 분석 완료를 가리킨다.

- 기본 Sim2Sim의 높은 후진에서 W1의 평균 바퀴 목표와 실측은 마지막 10초 각각 −9.834 및 −9.833 rad/s였다. B0 목표는 −8.555 rad/s였다. W1은 몸체 −0.910 m/s, B0는 −0.791 m/s였다. 이 구간의 W1 평균 절대 longitudinal slip은 약 3×10⁻⁸ m/s였다. [Sim2Sim 비교](d0_sim.csv)
- W1의 mirror 전환 마지막 정지에서 최대·최종 변위가 2.059 m였다. 마지막 10초 평균 몸체 vx −0.102 m/s, 바퀴 목표와 실측 −1.107 rad/s, latch 비율 0이었다. B0는 최종 0.015 m, latch 비율 0.997이었다. [전환 궤적](sim100_sequence_mirror.png)
- Native 저장 DR 전이에서는 고정점 변위 ≥0.10 m, 현재 학습 기준점에서의 오차 <0.02 m, 기준점 이동 ≥0.08 m가 같은 정지 구간에 나타났다. 두 B0 seed에서 각각 3개와 4개 독립 관측 구간이었다. B1·H2·H3에서도 두 seed 모두 이 양상이 있었다. 이 집계는 각 연속 구간을 한 번만 셌으며 새 모델의 실패 원인으로 일반화하기 전에 same-case 로그로 재확인한다. [기준점 로그](d0_native_anchor.csv)
- 정책 입력 시각의 몸체 vx는 Critic 첫 채널을 저장 scale 2로 나눠 복원했다. B0 저장 seed의 보상 샘플 offset −1/0/+1 비교에서 RMSE는 약 14.5–15.4 / 28.7–29.2 / 45.0–45.4 mm/s였다. 보상 콜백은 20 ms 정책 틱의 끝에서 호출되고 derived state가 한 5 ms 물리 substep 지연될 수 있다. 이번 Oracle은 observation manager 또는 Sim2Sim 정책 호출 직전 상태에서 값을 읽는다. [시각별 오차](d0_timing.csv)
