"""DESKTOP_DRY_RUN. Verify frozen checkpoint identity and ST2 controls."""
import argparse
import json
from pathlib import Path

from evaluate_velocity_prioritized_stop import B0, BRAKE, cases
from evaluate_posture_phase1 import ctrl


def read(path):
    return json.loads(path.read_text())


def main(root):
    baseline = read(B0/'ddt.json')
    parent = ctrl.sha256(B0/'actor.pt')
    assert parent == baseline['actor_sha256']
    provenance = dict(execution_domain='DESKTOP_DRY_RUN', actor_sha256=parent,
                      control_seed=42, evidence_status='PASS', arms={})
    for directory in sorted((root/'train').glob('*_s*')):
        if not directory.is_dir():
            continue
        protocol = read(directory/'stop_protocol.json')
        status = provenance['arms'][directory.name] = dict(protocol=protocol, checkpoints={})
        status['initialization'] = protocol.get('initialization', 'warm')
        assert protocol['source'].endswith('/tita_gluon_wbc')
        diff = read(directory/'learner_diff.json')
        assert set(diff) <= {'seed', 'load_optimizer', 'load_reward_normalizer'}
        for filename in sorted(directory.glob('mj_lab/logs/flash_sac/*/model_*/ddt.json')):
            meta = read(filename)
            actors = filename.parent
            assert ctrl.sha256(actors/'actor.pt') == meta['actor_sha256']
            assert ctrl.sha256(actors/'env.pkl') == meta['env_config_sha256']
            assert meta['actor_obs_dim'] == 40 and meta['critic_obs_dim'] == 42
            differences = {key for key, actual in meta['agent'].items()
                           if actual != baseline['agent'][key]}
            assert differences <= {'seed', 'load_optimizer', 'load_reward_normalizer'}, differences
            assert meta['agent']['learning_rate_decay_step'] == 200000
            status['checkpoints'][meta['step']] = dict(path=str(actors), actor_sha256=meta['actor_sha256'],
                                                         changed_agent_fields=sorted(differences))
        folder = root/'eval'/directory.name
        if (folder/'native/manifest.json').exists():
            last = status['checkpoints'][max(status['checkpoints'])]
            manifests = [read(p) for p in sorted(folder.glob('sim*/*/manifest.json'))]
            manifests.append(read(folder/'native/manifest.json'))
            assert len(manifests) == len(cases()[1]['screen'])*2+1
            assert all(row['checkpoint_sha256']==last['actor_sha256'] for row in manifests)
            status['eval_checkpoint_sha256'] = last['actor_sha256']
            status['sim_rollouts'] = len(manifests)-1
            status['new_braking_cases'] = list(BRAKE)
    ctrl.output_json(root/'analysis/st2_audit.json', provenance)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
