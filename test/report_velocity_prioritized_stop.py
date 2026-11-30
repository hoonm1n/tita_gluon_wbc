"""DESKTOP_DRY_RUN. Summarize completed stop checkpoints and next-stage decisions."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from report_posture_phase1 import read


def last_training_step(path):
    if not path.exists():
        return None
    with path.open() as stream:
        last = None
        for line in stream:
            try:
                last = json.loads(line)
            except json.JSONDecodeError:
                continue
    return None if last is None else int(last['step'])


def main(root):
    path = root/'analysis/st2_summary.csv'
    summary = read(path) if path.exists() else []
    gates = root/'analysis/st2_gates.csv'
    violations = Counter((r['policy'],r['domain'],r['gate']) for r in read(gates)) if gates.exists() else Counter()
    arms = defaultdict(list)
    for row in summary:
        arms[row['policy']].append(row)
    text = [
        '# 정지 개선 실험 결과',
        '',
        '실행 도메인 · DESKTOP_DRY_RUN, TRAINING_SIM, VALIDATION_SIM',
        '',
        'B0는 model_85000이다. 드리프트 변경률은 독립 제동 판정 이후의 큰 drift 조건을 동일 가중한다. '
        '미정지와 신규 접촉 실패는 별도로 집계한다.',
        '',
        '[실험 계획](velocity_prioritized_posture_plan.md) · [정지 진단](stop_diagnostics.md) · '
        '[학습](train/) · [원자료](eval/) · [기존 B0의 자세 시간표 탐색](cp0/B0/)',
        '',
        '| 처리 | Vector step | 채점 완료 도메인 |',
        '|---|---:|---:|',
    ]
    for arm in ('legacy_s42', 'reward_s42', 'observation_s42', 'both_s42',
                'scratch_legacy_s42', 'scratch_both_s42'):
        step = last_training_step(root/'train'/arm/'terms.jsonl')
        text.append(f'| {arm} | {step if step is not None else "대기"} | {len(arms.get(arm, []))}/3 |')
    if summary:
        text += ['', '| 처리 | 도메인 | 보호 위반 수 | 정지 후 최대 drift 개선율 | 승격 |',
                 '|---|---|---:|---:|---|']
        for arm, results in arms.items():
            for r in results:
                percent = float(r['post_stop_improvement'])*100
                text.append(f"| {arm} | {r['domain']} | {r['failures']} | {percent:.1f}% | {r['promotable']} |")
        text += ['', '위반 유형 상위 항목', '']
        for (arm, domain, gate), count in violations.most_common(12):
            text.append(f'- {arm}, {domain}, {gate} {count}건')
        text += ['', '[짝지은 정지 지표](analysis/st2_stop_pairs.csv) · '
                 '[보호 기준 위반](analysis/st2_gates.csv) · [운전별 추종 지표](analysis/st2_tracking.csv)']
    warm_arms = [rows for name, rows in arms.items() if not name.startswith('scratch')]
    graduates = [name for name, rows in arms.items() if len(rows)==3 and all(r['promotable']=='True' for r in rows)]
    text += ['', '## 단계 판정', '']
    if len(warm_arms) < 4:
        text.append('ST2는 네 군의 세 도메인 결과가 완비된 뒤 판정한다. 정지 처리의 정책 채택은 아직 결정되지 않았다.')
    elif graduates:
        text.append('3도메인 통과 처리 · '+', '.join(graduates))
    elif len(arms.get('scratch_legacy_s42', [])) == 3 and len(arms.get('scratch_both_s42', [])) == 3:
        text.append('warm-start와 scratch에서 3도메인 동시 승격 후보가 나오지 않았다. 정지 및 주행 보호 기준에 따라 자세 커리큘럼의 진입 조건은 미충족이다.')
    else:
        text.append('네 warm-start 군에서 3도메인 동시 승격 후보가 나오지 않았다. 사전 규정한 scratch 비교를 연다.')
    (root/'stop_experiment_report.md').write_text('\n'.join(text)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
