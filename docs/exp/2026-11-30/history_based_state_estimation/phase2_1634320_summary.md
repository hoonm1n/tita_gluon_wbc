# Phase 2 본학습 잡 1634320 종료 확인

- 실행 도메인 · `TRAINING_SIM`
- 증거 상태 · `FAIL`
- 체크포인트 SHA-256 · 없음
- 브랜치 · `agent/codex/posture-height-phase1`
- W&B offline run · `qt39n7qr`

잡은 2026-11-27 21:36 KST에 실패 결과를 보존했다. 실행기 소요 시간은 248초, 반환값은 1이다. 학습 결과의 마지막 스텝은 1,990/200,000, 완료한 학습기 업데이트는 3,926회다. [실행기 결과](phase2_200k/extracted/run.json) · [학습 결과](phase2_200k/extracted/tita_mjlab_213259_924058_result.json)

FlashSAC의 GPU 학습 지표를 가져오는 `value.item()`에서 CUDA `cudaErrorContained`가 보고됐다. 오류 메시지는 NVLink peer GPU 메모리 접근 문제 또는 하드웨어 오류 가능성을 제시한다. CUDA 비동기 실행으로 최초 실패 지점과 물리적 원인은 확인되지 않았다. [오류 원문](phase2_200k/extracted/process.log)

첫 정기 저장은 5,000스텝이었다. 저장된 체크포인트 목록은 비어 있으며 공용 결과 디렉터리에는 `partial-result.tar.gz`와 체크섬만 남아 있었다. 11월 30일 로컬에 회수해 SHA-256을 검증했다. 보존된 정책 체크포인트가 없어 이 잡을 이어서 학습할 수 없다. [서버 파일 목록](phase2_200k/cluster_inventory.txt)
