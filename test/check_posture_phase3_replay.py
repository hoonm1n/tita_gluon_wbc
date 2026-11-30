"""TRAINING_SIM. Verify Oracle replay boundaries using selective native resets."""
import argparse
from pathlib import Path
import pickle
from unittest.mock import patch

import torch

import train_posture_phase3 as adapter
from mj_lab.flash_sac import TitaFlashSACEnv
from mjlab.envs import ManagerBasedRlEnv

phase1 = adapter.phase1


def check(out):
    with (phase1.PARENT / "env.pkl").open("rb") as stream:
        cfg = pickle.load(stream)
    cfg.scene.num_envs = 4
    cfg.seed = 42
    adapter.install_observation(cfg, "vx")
    before = {}
    with torch.no_grad():
        raw = ManagerBasedRlEnv(cfg, device="cuda:0")
        try:
            env = TitaFlashSACEnv(raw)
            packed = env.reset()
            torch.testing.assert_close(packed[:, 38], packed[:, 39] / 2, atol=0, rtol=0)
            # Arrange a timeout for only the first row. The regular step
            # calculates terminal and reset observations in the actual model.
            raw.episode_length_buf[0] = raw.max_episode_length - 1
            step = raw.step

            def terminal_step(action):
                result = step(action)
                before["obs"] = {k: t.clone() for k, t in result[0].items()}
                return result

            with patch.object(raw, "step", terminal_step):
                obs, replay, _, terminated, truncated, _ = env.step(torch.zeros(4, 8, device="cuda:0"))
            assert not terminated.any()
            assert truncated.tolist() == [True, False, False, False]
            terminal = torch.cat((before["obs"]["policy"], before["obs"]["critic"]), 1)
            torch.testing.assert_close(replay, terminal, rtol=0, atol=0)
            torch.testing.assert_close(obs[1:], replay[1:], rtol=0, atol=0)
            for data in (obs, replay):
                torch.testing.assert_close(data[:, 38], data[:, 39]/2, atol=0, rtol=0)
            torch.testing.assert_close(obs[0,38], raw.scene["robot"].data.root_link_lin_vel_b[0,0],
                                       rtol=0, atol=0)
            # A robust timeout case also needs visibly distinct observations.
            assert not torch.equal(obs[0], replay[0])
            phase1.write(out, dict(execution_domain="TRAINING_SIM", evidence_status="PASS",
                actor_sha256=phase1.digest(phase1.PARENT / "actor.pt"), envs=4, truncated=truncated.tolist(),
                terminal_vx_m_s=float(replay[0,38]), reset_vx_m_s=float(obs[0,38]),
                surviving_rows_exact=True, critic_offset=39))
        finally:
            raw.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    check(parser.parse_args().output)
