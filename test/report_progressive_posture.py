"""DESKTOP_DRY_RUN. Report physical qualification of completed posture experiments."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from report_posture_phase1 import read

DOMAINS = ('sim100','sim1','native')
WARM = ('original_s42','plateau_s42','height_small_s42','height_full_s42','rw1_s42')


def tail_step(path):
    if not path.exists():
        return 0
    for line in reversed(path.read_text().splitlines()):
        try:
            return int(json.loads(line)['step'])
        except (json.JSONDecodeError, KeyError):
            continue
    return 0


def main(root):
    result = root/'analysis'
    summary = read(result/'screen.csv') if (result/'screen.csv').exists() else []
    issues = read(result/'protection_failures.csv') if (result/'protection_failures.csv').exists() else []
    by_arm = defaultdict(list)
    for row in summary:
        by_arm[row['policy']].append(row)
    narrative = ['# 자세 추종 개선 실험 결과', '',
        '실행 도메인 · TRAINING_SIM, VALIDATION_SIM, DESKTOP_DRY_RUN', '',
        'B0의 정지 보상·관측·제어 계약으로 학습했다. 속도·제동·정지·안정성은 여전히 채택 보호 조건이다.', '',
        '[프로토콜](protocol.md) · [학습](train/) · [평가](eval/) · [명령 노출](analysis/exposure.csv)', '',
        '| 처리 | 완료 학습 step | 채점 checkpoint |', '|---|---:|---|']
    for arm in WARM:
        step = tail_step(root/'train'/arm/'exposure.jsonl')
        scored = sorted(int(key.rsplit('_',1)[-1]) for key in by_arm if key.startswith(arm+'_'))
        narrative.append(f'| {arm} | {step or "대기"} | {", ".join(map(str,scored)) or "대기"} |')
    if summary:
        narrative += ['', '| 정책 | 도메인 | 핵심 Height MAE (mm) | B0 대비 개선 | 보호 위반 수 | Height 개발 통과 |',
                      '|---|---|---:|---:|---:|---|']
        for arm, rows in by_arm.items():
            for r in rows:
                narrative.append(f"| {arm} | {r['domain']} | {float(r['core_height_mm']):.2f} | "
                                 f"{float(r['height_reduction_pct']):.1f}% | {r['protection_failures']} | "
                                 f"{r['passes_height_development']} |")
        narrative += ['', '## 정상상태 속도 회귀 예시', '']
        for key in ('plateau_s42_10000','height_small_s42_10000','height_full_s42_10000','rw1_s42_10000'):
            values = [r for r in issues if r['policy']==key and r['gate']=='late_regression'
                      and r['axis'] in ('vx','vy','wz') and r.get('candidate')]
            if values:
                worst = max(values,key=lambda r:float(r['candidate'])-float(r['baseline']))
                narrative.append(f"- {key} {worst['domain']} {worst['case']} {worst['axis']} MAE "
                                 f"{float(worst['baseline']):.4f} → {float(worst['candidate']):.4f}")
        narrative += ['', '[보호 위반](analysis/protection_failures.csv) · '
                        '[물리 추종 지표](analysis/tracking.csv) · [정지 짝비교](analysis/stop_pairs.csv)']
    narrative += ['', '## 단계 판정', '']
    if all(len(by_arm[arm+'_10000'])==3 for arm in ('original_s42','plateau_s42')):
        cu0_pass = [arm for arm in ('original_s42','plateau_s42')
                    if all(row['passes_height_development']=='True' for row in by_arm[arm+'_10000'])]
        if cu0_pass:
            narrative.append('CU0 Height·보호 동시 통과 · '+', '.join(cu0_pass))
        else:
            narrative.append('CU0에서 세 도메인의 Height·보호 동시 통과 정책이 나오지 않았다. 작은 Height 범위의 초기 단계와 비점진 범위를 같은 명령 분포에서 비교한다.')
    else:
        narrative.append('CU0 두 군의 공칭 비교가 진행 중이다.')
    steps = (2500,5000,7500,10000)
    results = [by_arm[f'height_small_s42_{step}'] for step in steps]
    if all(len(rows)==3 for rows in results) and len(by_arm['height_full_s42_10000'])==3:
        valid = [all(int(row['protection_failures'])==0 for row in rows) for rows in results]
        if any(a and b for a,b in zip(valid,valid[1:])):
            narrative.append('작은 Height 단계에서 연속 두 보호 판정을 통과했다. 적용 목표 기한과 실제 정착 결과로 범위 확대를 판단한다.')
        else:
            narrative.append('작은 Height 단계는 연속 두 보호 판정을 충족하지 못했다. 범위 확대와 Roll/Pitch 추가는 이 초기 단계 결과에 따라 보류한다.')
    (root/'posture_experiment_report.md').write_text('\n'.join(narrative)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    main(parser.parse_args().root)
