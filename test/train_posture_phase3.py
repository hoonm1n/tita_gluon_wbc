"""TRAINING_SIM. Matched zero and body-vx observation arms."""
import argparse
from contextlib import ExitStack
from copy import copy
from pathlib import Path
import sys
from unittest.mock import patch

import torch

import train_posture_followup as followup
from mj_lab import checkpoint

phase1 = followup.phase1
TERM = "phase3_extra"
MASK_VX = False


def observation(env, mode):
    vx = phase1.mdp.data(env).root_link_lin_vel_b[:, :1]
    return vx if mode == "vx" and not MASK_VX else torch.zeros_like(vx)


def install_observation(cfg, mode):
    from train_posture_phase3 import observation as term_func

    policy = cfg.observations["policy"]
    term = copy(cfg.observations["critic"].terms["base_lin_vel"])
    term.func = term_func
    term.params = {"mode": mode}
    term.scale = term.clip = None
    policy.terms[TERM] = term


def expanded_actor(checkpoint_path, device):
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)["network_state_dict"]
    while all(name.startswith("_orig_mod.") for name in state):
        torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state, "_orig_mod.")
    key = "embedder.w.w.weight"
    state[key] = torch.nn.functional.pad(state[key], (0, 1))
    for name, initial in (("weight", 1), ("bias", 0), ("running_mean", 0), ("running_var", 1)):
        key = "embedder.norm." + name
        state[key] = torch.nn.functional.pad(state[key], (0, 1), value=initial)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("mode", choices=("zero", "vx"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height-weight", type=float, default=-25)
    args = parser.parse_args()

    train = phase1.train
    original_main = train.main
    original_contract = checkpoint.playback_contract
    check_dimensions = train.runtime.check_dimensions

    def playback(cfg):
        base = copy(cfg)
        base.observations = dict(cfg.observations)
        policy = copy(cfg.observations["policy"])
        base.observations["policy"] = policy
        policy.terms = {name: term for name, term in policy.terms.items() if name != TERM}
        result = original_contract(base)
        result[TERM] = dict(index=38, unit="m/s", frame="base_link", mode=args.mode, simulation_only=True)
        return result

    def run():
        make_config = train.TitaFlatRollPitchHeightEnvCfg
        make_agent = train.runtime.make_agent

        def config(num_envs):
            cfg = make_config(num_envs)
            install_observation(cfg, args.mode)
            return cfg

        def dimensions(env, meta):
            assert (meta["actor_obs_dim"], meta["critic_obs_dim"], meta["action_dim"]) == (38, 42, 8)
            check_dimensions(env, {**meta, "actor_obs_dim": 39})

        def factory(env, cfg):
            learner = make_agent(env, cfg)
            original_load = learner.load

            def load(path):
                device = env.device
                actor = learner._actor
                def load_actor(filename, *, load_optimizer):
                    assert not load_optimizer
                    actor._checkpoint_network().load_state_dict(expanded_actor(Path(filename), device))

                with patch.object(actor, "load", load_actor):
                    original_load(path)
                reset = env.reset

                def verify_reset():
                    packed = reset()
                    assert packed.shape == (env.num_envs, 81)
                    obs = env.env.obs_buf
                    torch.testing.assert_close(packed[:, :39], obs["policy"], rtol=0, atol=0)
                    torch.testing.assert_close(packed[:, 39:], obs["critic"], rtol=0, atol=0)
                    torch.testing.assert_close(packed[:, 38:39], observation(env.env, args.mode), rtol=0, atol=0)
                    print("[TRAINING_SIM] packed actor 39 / critic 42 verified", flush=True)
                    env.reset = reset
                    return packed

                env.reset = verify_reset

            learner.load = load
            return learner

        with ExitStack() as stack:
            stack.enter_context(patch.object(train, "TitaFlatRollPitchHeightEnvCfg", config))
            stack.enter_context(patch.object(train.runtime, "check_dimensions", dimensions))
            stack.enter_context(patch.object(train.runtime, "make_agent", factory))
            stack.enter_context(patch.object(checkpoint, "playback_contract", playback))
            original_main()

    cli = [sys.argv[0], str(args.folder), "--height-weight", str(args.height_weight),
           "--seed", str(args.seed), "--save-every", "500"]
    with patch.object(train, "main", run), patch.object(sys, "argv", cli):
        followup.main()


if __name__ == "__main__":
    main()
