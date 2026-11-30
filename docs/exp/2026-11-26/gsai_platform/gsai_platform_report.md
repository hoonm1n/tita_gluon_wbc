# TITA GSAI 통합 실행 검증

실행 도메인 · DESKTOP_DRY_RUN, TRAINING_SIM, VALIDATION_SIM  
기준 정책 · flat_roll_pitch_height/model_85000  
Actor SHA-256 · 011c043642752e3e4adc51f8d401d9dbbce8a9d2d98948f813358fde6eb893a5  
실험 worktree · agent/codex/posture-height-phase1

## 접속 및 로컬 확인

| 항목 | 증거 상태 | 관측 |
|---|---|---|
| 계정과 Slurm 요청 | PASS | junghoonk, gsai-login-3, /home3/junghoonk, ulimit unlimited. cpu-max16/nogpu와 A100-80GB/hpgpu 요청은 sbatch --test-only를 통과했다. |
| 공정 배분 | PASS | priority/multifactor, FairShare 가중치 1,000, 반감기 7일을 확인했다. |
| 계정별 기여도 및 한도 | BLOCKED | sshare, sacctmgr 조회 권한이 제한됐다. 승인된 소규모 pilot의 자원 요청을 기준으로 진행했다. |
| 소스 패키지 | PASS | 두 worktree의 필요한 파일과 mjlab Git SHA를 보존하고 B0의 training source hash 전체를 확인했다. 최초 격리 smoke에서 FlashSAC 기본 설정 파일 누락을 발견해 번들에 포함했다. |
| 로컬 smoke | PASS | 4,096환경, seed 42, 100 vector step, 148 learner update를 완료하고 Actor를 재검증했다. |
| 로컬 재개 | PASS | 자세 명령 클래스 import 경로를 추가한 후 model_100에서 목표 누적 175 step까지 복구했다. 환경 상태와 replay는 새로 초기화했다. |
| 로컬 B0 반복 | SUSPICIOUS | 27조건의 초기 계약과 추종 지표가 기준선 허용 범위에 들었다. 같은 날 두 반복에서 stop_pitch 최대 위치 변위가 0.1567 m 달라 0.02 m 보호선보다 컸다. |

[로컬 반복 판정](b0_contemporaneous_repeat.json) · [과거 결과와 반복 비교](b0_local_repeat_full.json) · [로컬 smoke](local/smoke.json) · [로컬 재개](local/resume.json)

## 원격 실행

계산 환경 구축 잡 1611231을 cpu-max16/nogpu에서 4 CPU, 16 GiB, 최대 1시간으로 요청했다. 원격 실행 상태와 사용 기록은 프로젝트 server/USAGE_LOG.md에 남긴다.

GPU smoke 1611343은 구축 잡 성공에 의존한다. 동결 B0 Native 잡 1611344는 GPU smoke 성공에 의존한다. GPU 작업은 각각 A100-80GB GPU 1장, 4 CPU, 16 GiB, 최대 30분을 요청했다.

## 정지 반복 편차

stop_pitch에서 과거 기록과 새 두 반복의 최대 변위는 각각 1.825, 1.765, 1.922 m였다. 세 반복에서 최초 2 cm 이탈은 0.28초였고 base/knee 접촉과 torque clipping은 관측되지 않았다. 50–60초의 선속도 MAE는 0.0289, 0.0231, 0.0289 m/s였다. 작은 속도 차이가 60초 이동량 차이와 함께 나타났다. 이 관측은 정지 결과의 플랫폼 동등성을 보류할 근거이며, 원인 가설의 검증은 별도다. [정지 반복 원자료 요약](stop_pitch_repeats.json)

## 로컬 B1 재실행 및 회수 사전 검증

B1은 4,096환경, 10,000 step, 40.96M 전이, 19,948 learner update를 완료했다. 실행기는 509.4초를 기록했다. 5k와 10k 체크포인트를 검증한 후 개별 아카이브로 저장했다. 10k Actor SHA-256은 3bc88705a7d2a6c09fe06da9f02152da78f223a924defa9212dd55fd8634ac92이며 offline W&B ID는 55a4nygx다. [실행 기록](local/b1_train.json) · [실효 설정 차이](local/b1_learner_diff.json)

공칭 Native에서 같은 날 B0와 B1의 핵심 Height MAE는 20.76→19.31 mm, reverse_high의 vx MAE는 0.00251→0.02313 m/s였다. B1은 대조 실험이며, 후진 조건은 기존 정책 채택 보호선을 초과했다. 기존 Phase 1 기록은 23조건 배치이고 이번 평가는 제동 4조건을 더한 27조건 배치다. [속도와 자세 지표](local/tracking_steady.json)

ONNX의 256개 관측 대비 최대 출력 절대오차는 3.34e-6이었다. 로컬 B1 체크포인트로 reverse_high를 impratio=100 및 1에서 각각 3,000 tick 실행했으며 이벤트 인한 조기 종료는 관측되지 않았다. 로컬 중단 모사에서는 SIGUSR1로 자식 프로세스를 중지하고 부분 진단 archive의 해시를 검증했다. Actor 파일을 수정한 검증 복사본은 로더가 거부했다. [Sim2Sim impratio=100](local/b1_reverse_sim100.json) · [Sim2Sim impratio=1](local/b1_reverse_sim1.json) · [중단 모사](local/interruption_probe.json)

## 클러스터 첫 구축 실패와 수정

잡 1611231에서 wheel 설치는 완료됐으나, MuJoCo plugin을 불러오는 동안 libmujoco.so.3.11.0을 찾지 못했다. mujoco-core 4.0.1과 mujoco 3.11.0은 134개 설치 경로를 공유한다. 로컬 파일을 wheel RECORD 해시와 비교한 결과, 전체 파일이 core를 먼저 적용하고 공유 경로를 3.11.0으로 덮는 순서와 일치했다. 명시적 wheel overlay와 버전 확인을 추가했다. 같은 방식의 로컬 격리 import는 MuJoCo와 MuJoCo Warp 3.11.0을 로드했다.

수정한 CPU 잡은 1611465다. 이후 GPU smoke 1611466과 B0 Native 평가 1611467을 성공 의존성으로 연결했다.

수정 잡 1611465는 uv의 hardlink 때문에 overlay와 설치 대상이 같은 inode를 공유하는 경우를 만나 복사에서 종료됐다. 로컬에서 hardlink 설치를 강제로 재현한 후 uv copy 모드와 기존 inode 교체를 적용했다. 시험 경로에서 MuJoCo 3.11.0 import를 통과했다. 세 번째 구축 잡 1611734 뒤에 GPU smoke 1611735, B0 Native 1611736, B1 10k 1611739와 B1 Native 1611740을 이어서 제출했다. B1은 기존 단일 GPU 대조군 규모로 한정했다.

## 세 번째 클러스터 구축

잡 1611734에서 계산 노드의 다른 경로에 설치본을 옮긴 뒤 Python 3.12.3, Torch 2.9.1+cu128, Warp 1.18.0 및 MuJoCo 3.11.0을 불러오고 FlashSAC와 B0 환경 설정을 로드했다. 확인 시점에 4.3 GiB 런타임의 공용 저장소 복사 및 확인 단계가 진행 중이었다. 이후 제출에서는 런타임을 로컬 SSD로 한 번 읽은 뒤 해시 검사와 압축 해제를 SSD에서 수행하도록 수정했다.

## A100 실행 결과

| 검증 | 잡 | 증거 상태 | 관측 |
|---|---:|---|---|
| 계산 노드 런타임 | 1611734 | PASS | 4.3 GiB 아카이브 SHA-256 a30309da77b7ba2a22be79c0e7d5f0ce42e25b556443dcbaa694cbf960942843를 확인했다. |
| GPU smoke | 1611735 | PASS | A100-SXM4-80GB와 드라이버 610.43.02에서 100 step, 148 finite update, model_100을 생성했다. 실행기 경과 69.8초이며 offline W&B ID는 yk9hoqtj다. |
| 동결 B0 Native | 1611736 | PASS | 기존 명령과 초기 상태의 27조건 배치를 완료했으며 검증한 결과 아카이브를 회수했다. 실행기 경과 128.0초다. |
| 동결 B0 플랫폼 수치 비교 | 1611736 | SUSPICIOUS | 초기 조건과 명령 계약은 일치했다. 정밀 비교에서 459개 행 중 10개가 사전 허용폭을 벗어났다. 해당 차이의 최대 크기는 속도 0.00030 m/s, 이동량 0.00314 m, 토크 RMS 0.00246 N·m였다. 로컬 반복의 stop_pitch 편차로 플랫폼 동등성 전체 판정은 보류한다. |
| B1 10k | 1611739 | PASS | 10k와 19,948 update를 완료하고 10k 체크포인트를 회수했다. |
| B1 Native | 1611740 | PASS | 27조건을 완료하고 결과를 회수했다. |
| 두 seed array smoke | 1612347 | PASS | 두 태스크의 독립 실행과 산출물을 검증했다. 동시 실행 검증은 미통과다. |

[GPU smoke 실행 정보](cluster/smoke/run.json) · [동결 B0 실행 정보](cluster/b0-native/run.json) · [플랫폼 비교](b0_cluster_comparison.json)

## B1 플랫폼 실행 대조

A100 B1 잡 1611739는 10,000 step과 19,948회 learner update를 마쳤다. 가중치 외 초기화 플래그 차이를 기록한 실효 설정과 로컬 기록이 일치했다. 실행기 경과는 로컬 509.4초, A100 756.2초였다. 각각 GPU 한 장의 실행기 구간을 환산하면 0.142 및 0.210 GPU-hour다. 이 값에는 Slurm 대기와 실행기 시작 이전 staging 시간이 포함되지 않는다. A100 offline W&B ID는 tel5efte다. 10k Actor SHA-256은 2296e5438a90108ab5a4ea8ea039a83f7accc71482932f475cdc26250890f3ac이다.

| Native 지표 | 로컬 B0 | A100 B0 | 로컬 B1 | A100 B1 |
|---|---:|---:|---:|---:|
| 핵심 주행 Height MAE (mm) | 20.76 | 20.76 | 19.31 | 7.23 |
| reverse_high vx MAE (m/s) | 0.00251 | 0.00251 | 0.02313 | 0.05225 |
| stop_pitch 최대 변위 (m) | 1.765 | 1.763 | 3.412 | 3.826 |
| 조기 종료 | 0/27 | 0/27 | 0/27 | 0/27 |

같은 seed와 설정으로 실행했지만 학습된 B1과 추종 지표는 달랐다. 이 단일 seed 관측으로 GPU 종류의 효과와 학습 궤적의 표본 변동을 추정할 수 없다. 두 B1 모두 기존 후진 속도 보호선을 초과했다. 학습 환경의 작동을 확인했으며 성능 채택 기준은 별도로 적용한다. [A100 학습 기록](cluster/b142/run.json) · [A100 Native 기록](cluster/b1-native/run.json) · [조건별 물리 지표](tracking_steady_native.json)

A100 체크포인트를 SHA-256 확인 후 로컬로 회수했다. 256개 입력에 대한 Torch–ONNX 최대 절대오차는 5.90e-6이며 Actor 입력 38, 출력 8을 확인했다.

회수한 A100 정책의 Sim2Sim은 impratio=100과 1에서 각각 27/27 조건을 3,000 tick까지 완료했다. 각 manifest의 체크포인트 SHA-256을 대조했다. 50–60초 핵심 주행 Height MAE는 각각 18.65 mm, 9.97 mm였다. [Sim2Sim 케이스별 지표](tracking_steady_sim2sim.csv) · [원자료](cluster/b142/sim2sim/)

## Array와 최종 인수

Array 1612347은 1 GPU·4 CPU·16 GiB인 두 행을 최대 동시 2개로 요청했다. seed 42는 child 1612508에서 68.7초, seed 43은 child 1612347에서 72.8초 걸렸다. 두 행 모두 100 step과 148회 learner update를 완료했고, W&B ID와 결과 디렉터리가 서로 달랐다. 첫 학습 종료와 다음 학습 시작 사이가 54.9초여서 두 learner의 동시 실행은 확인되지 않았다. 계정 단위 GPU 한도를 조회할 수 없어 스케줄러가 직렬로 배치한 이유는 확인하지 못했다. [seed 42 기록](cluster/array-s42/run.json) · [seed 43 기록](cluster/array-s43/run.json)

B1의 Slurm 로그 생성과 마지막 수정 사이에 814.2초가 관측됐다. GPU 한 장의 해당 구간을 환산하면 약 0.226 GPU-hour다. 이 값은 staging을 포함한 로그 기반 추정치다. sacct 접근 제한으로 Slurm이 집계한 최종 할당시간과 MaxRSS는 확보하지 못했다. [로그 타임스탬프](remote_array_inventory.log)

두 번째 fetch는 기존 archive를 보존하고 SHA-256을 통과했다. 로컬 재개와 종료 시 보존은 통과했다. 클러스터에서 의도적인 취소 후 재개 시험과 DR 대규모 실행은 미검증이다. agent-check와 diff 무결성 검사를 통과했다. 클러스터 작업 묶음의 결과 회수를 마치고 ControlMaster를 종료했다.

**최종 상태 · 구축 완료.** 단일 GPU의 코드 동기화, 학습, Native 평가, 결과 회수와 로컬 Sim2Sim 연계를 검증했다. 여러 조건·seed의 Slurm array 실행도 검증했다. 사용자 결정에 따라 실제 GPU 동시 실행과 로컬·클러스터 간 수치 동등성은 이번 구축의 인수 기준에서 제외한다. 위 실측 결과는 연구 실험을 설계할 때 참고할 수 있도록 보존한다.
