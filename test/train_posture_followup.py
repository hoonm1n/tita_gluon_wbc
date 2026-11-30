"""TRAINING_SIM. Isolated follow-up arms on the Phase 1 training contract."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

import train_posture_phase1 as phase1


def height_loss(error, cost, delta):
    if cost == "legacy_l2":
        return error.square()
    x = error.abs() / delta
    if cost == "normalized_l2":
        return delta**2 * x.square()
    if cost == "huber":
        return delta**2 * torch.where(x <= 1, x.square(), 2 * x - 1)
    raise ValueError(cost)


def height_reward(env, cost, delta):
    height = phase1.mdp.data(env).root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    goal = env.command_manager.get_command("base_pose")[:, 2]
    return height_loss(height - goal, cost, delta) * phase1.mdp.upright(env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--height-cost", choices=("legacy_l2", "normalized_l2", "huber"), default="legacy_l2")
    parser.add_argument("--height-weight", type=float, required=True)
    parser.add_argument("--height-delta-m", type=float, default=.020)
    parser.add_argument("--orientation-weight", type=float, default=-5)
    parser.add_argument("--normalizer-init", choices=("fresh", "parent_global"), default="fresh")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, choices=(5000, 10000), default=10000)
    parser.add_argument("--save-every", type=int, choices=(500, 5000), default=5000)
    args = parser.parse_args()
    if not (args.height_delta_m > 0 and args.height_weight < 0 and args.orientation_weight < 0):
        parser.error("Use positive delta and negative cost weights")

    # Keep the pickle reference importable from the evaluation process.
    from train_posture_followup import height_reward as reward

    folder = args.folder.resolve()
    train = phase1.train
    original_main = train.main

    def run():
        saved_config = train.TitaFlatRollPitchHeightEnvCfg
        make_phase1_agent = train.runtime.make_agent

        def config(num_envs):
            cfg = saved_config(num_envs)
            if args.height_cost != "legacy_l2":
                height = cfg.rewards["base_height_l2"]
                height.func = reward
                height.params = {"cost": args.height_cost, "delta": args.height_delta_m}
            return cfg

        def make_agent(env, cfg):
            agent = make_phase1_agent(env, cfg)
            assert phase1.plain(agent._cfg)["learning_rate_decay_step"] == 200000
            if args.normalizer_init == "parent_global":
                original_load = agent.load

                def load(path):
                    original_load(path)
                    normalizer = agent.reward_normalizer
                    state = torch.load(phase1.PARENT / "reward_normalizer.pt",
                                       map_location=env.device, weights_only=True)
                    normalizer.G_r.zero_()
                    normalizer.G_r_max.copy_(state["G_r_max"])
                    for key in ("mean", "var", "count"):
                        getattr(normalizer.G_rms, key).copy_(state["G_rms_" + key])

                agent.load = load
            return agent

        for option, value in (("--steps", args.steps), ("--save_every", args.save_every),
                              ("--run_name", "posture_followup_" + folder.name)):
            sys.argv[sys.argv.index(option) + 1] = str(value)
        manifest = dict(vars(args), folder=str(folder), argv=sys.argv[1:],
                        execution_domain="TRAINING_SIM", launcher_sha256=phase1.digest(Path(__file__)),
                        inherited_protocol="protocol.json",
                        height_slope_log="legacy_l2 reference slope")
        phase1.write(folder / "followup.json", manifest)
        with ExitStack() as hooks:
            hooks.enter_context(patch.object(train, "TitaFlatRollPitchHeightEnvCfg", config))
            hooks.enter_context(patch.object(train.runtime, "make_agent", make_agent))
            original_main()

    with patch.object(train, "main", run), patch.object(phase1, "ARMS", {"followup": (
            args.height_weight, args.orientation_weight)}), patch.object(
                sys, "argv", [sys.argv[0], str(folder), "followup", str(args.seed)]):
        phase1.main()
    assert json.loads((folder / "followup.json").read_text())["steps"] == args.steps


if __name__ == "__main__":
    main()
