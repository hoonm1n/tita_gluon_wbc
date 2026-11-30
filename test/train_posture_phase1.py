"""TRAINING_SIM. Run the verified 85k trainer with two isolated reward overrides."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "tita_gluon_wbc"
PARENT = ROOT / "mj_lab/logs/flash_sac/heading_baseline/model_85000"
ARMS = {"B1": (-10, -5), "H1": (-50, -5), "H2": (-100, -5), "H3": (-250, -5),
        "O1": (-10, -10), "O2": (-10, -20)}
sys.path.insert(0, str(SOURCE))

import torch
from mj_lab.scripts import train
from mj_lab.checkpoint import plain
from mj_lab.robots.tita.common import mdp

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")

def quantiles(t):
    return [float(x) for x in torch.quantile(t.detach().float().flatten(),
            t.new_tensor([.05, .5, .95], dtype=torch.float32)).cpu()]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    folder = args.folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    weights = ARMS[args.arm]
    meta = json.loads((PARENT / "ddt.json").read_text())
    paths = {str(p): digest(p) for p in PARENT.iterdir() if p.is_file()}
    assert paths[str(PARENT / "actor.pt")] == meta["actor_sha256"]
    assert all(digest(SOURCE / p) == h for p, h in meta["training_source_sha256"].items())
    assert Path(train.__file__).resolve().is_relative_to(SOURCE)
    invocation = ["--task", "flat_roll_pitch_height", "--headless", "--warm_start", str(PARENT),
        "--num_envs", "4096", "--steps", "10000", "--seed", str(args.seed), "--buffer_size", "1000000",
        "--min_buffer", "100000", "--batch_size", "2048", "--updates_per_step", "2", "--n_step", "3",
        "--save_every", "5000", "--log_every", "100", "--video_interval", "0", "--logger", "wandb",
        "--wandb_mode", "offline", "--run_name", "posture_P1_" + folder.name]
    write(folder / "protocol.json", dict(arm=args.arm, weights=weights, seed=args.seed,
          checkpoint_files=paths, training_sources=meta["training_source_sha256"], argv=invocation,
          wrapper_sha256=digest(Path(__file__)), source=str(SOURCE)))
    def config(num_envs):
        with (PARENT / "env.pkl").open("rb") as stream:
            cfg = pickle.load(stream)
        assert cfg.scene.num_envs == num_envs and cfg.episode_length_s == 20
        for name, weight, old in zip(("base_height_l2", "flat_orientation_l2"), weights, (-10, -5)):
            assert cfg.rewards[name].weight == old
            cfg.rewards[name].weight = float(weight)
        return cfg
    train.runtime.setup_imports(False)
    from flash_rl.agents.flashSAC import update
    original_target = update._compute_categorical_td_target
    agent_factory = train.runtime.make_agent
    capture = {"sample": False}
    def factory(env, cfg):
        proposed = plain(cfg)
        write(folder / "default_config_delta.json", {k:v for k,v in proposed.items() if v != meta["agent"][k]})
        cfg = type(cfg)(**{**meta["agent"], "seed": args.seed, "load_optimizer": False, "load_reward_normalizer": False})
        learner = agent_factory(env, cfg)
        settings = plain(cfg)
        delta = {k:v for k,v in settings.items() if v != meta["agent"][k]}
        assert set(delta) <= {"seed","load_optimizer","load_reward_normalizer"}, delta
        assert not cfg.load_optimizer and not cfg.load_reward_normalizer
        write(folder / "learner_diff.json", delta)
        capture["normalizer"] = learner.reward_normalizer
        return learner
    def td_target(**kw):
        projected = original_target(**kw)
        if capture["sample"]:
            z = torch.linspace(kw["min_v"], kw["max_v"], kw["num_bins"], device=projected.device)
            def column(key):
                return kw[key].reshape(-1, 1)
            y = column("reward") + column("gamma") * (1-column("done").float()) * (z-column("actor_entropy"))
            p = kw["target_log_probs"].exp()
            norm = capture["normalizer"]
            denom = torch.maximum((norm.G_rms.var+norm.epsilon).sqrt(), norm.G_r_max/norm.G_max)
            diagnostics = dict(step=capture["tick"], denom=denom.item(), return_variance=norm.G_rms.var.item(),
                return_absmax=norm.G_r_max.item(), raw_nstep=quantiles(kw["reward"]*denom),
                normalized_nstep=quantiles(kw["reward"]), entropy_term=quantiles(kw["actor_entropy"]),
                next_q=quantiles((p*z).sum(-1)), target_expectation=quantiles((p*y).sum(-1)),
                discount=quantiles(kw["gamma"]), outside=(p*((y<z[0])|(y>z[-1]))).sum(-1).mean().item(),
                edge=projected[:, [0,-1]].sum(-1).mean().item())
            print(json.dumps(diagnostics), file=capture["support"], flush=True)
            capture["sample"] = False
        return projected
    class LoggedEnv(train.TitaFlashSACEnv):
        tick = 0
        def step(self, actions):
            self.tick += 1
            sample = self.tick % 100 == 0
            if sample:
                pose = self.env.command_manager.get_term("base_pose")
                target, goal = pose.target.clone(), pose.command.clone()
                motion = self.env.command_manager.get_command("base_velocity").clone()
            obs, nxt, rew, terminated, truncated, info = super().step(actions)
            if self.tick == 1:
                self.running_returns = torch.zeros_like(rew)
            self.running_returns += rew
            done = terminated | truncated
            if sample:
                rm = self.env.reward_manager
                terms = rm._step_reward
                if not torch.allclose(terms.sum(1)*self.env.step_dt, rew, atol=5e-6):
                    raise ValueError("Weighted step term sum mismatch")
                row = dict(step=self.tick, terms=dict(zip(rm.active_terms, terms.mean(0).tolist())),
                           fractional_absolute=dict(zip(rm.active_terms,(terms.abs().mean(0)/terms.abs().mean(0).sum()).tolist())))
                h_idx = rm.active_terms.index("base_height_l2")
                u = mdp.upright(self.env)
                # Terminal rows have reset sensor states. Only use continuing rows for conditional statistics.
                h = mdp.data(self.env).root_link_pos_w[:,2]-self.env.scene.env_origins[:,2]
                err = h-goal[:,2]
                row["groups"] = {}
                for k,mask in {"moving": motion.abs().sum(1)>0, "stop": motion.abs().sum(1)==0,
                        "low": goal[:,2]<.30, "high": goal[:,2]>.37,
                        "plateau": (goal[:,2]-target[:,2]).abs()<1e-6,
                        "err_lt20mm": err.abs()<.02, "err_20to50mm": (err.abs()>=.02)&(err.abs()<.05),
                        "err_ge50mm": err.abs()>=.05}.items():
                    mask = mask & ~done
                    if mask.any():
                        row["groups"][k] = dict(n=int(mask.sum()), h_mae=err[mask].abs().mean().item(),
                            h_raw=(terms[mask,h_idx]/weights[0]).mean().item(), upright=u[mask].mean().item(),
                            slope_abs=(2*weights[0]*err[mask]*u[mask]).abs().mean().item(),
                            terms=dict(zip(rm.active_terms,terms[mask].mean(0).tolist())))
                row["requested_height"] = quantiles(target[:,2])
                row["applied_height"] = quantiles(goal[:,2])
                if done.any():
                    row["finished_return"] = quantiles(self.running_returns[done])
                print(json.dumps(row), file=capture["terms"], flush=True)
                capture.update(sample=True, tick=self.tick)
            self.running_returns.masked_fill_(done,0)
            return obs,nxt,rew,terminated,truncated,info
    os.environ.update(WANDB_RUN_GROUP="posture_height", WANDB_JOB_TYPE="train")
    with ExitStack() as stack:
        for k in ("terms", "support"):
            capture[k] = stack.enter_context((folder / (k+".jsonl")).open("x"))
        for obj, attr, value in [(train,"REPO_ROOT",ROOT),(train,"TitaFlatRollPitchHeightEnvCfg",config),
              (train,"TitaFlashSACEnv",LoggedEnv),(train.runtime,"make_agent",factory),
              (update,"_compute_categorical_td_target",td_target),(sys,"argv",[sys.argv[0],*invocation])]:
            stack.enter_context(patch.object(obj,attr,value))
        train.main()

if __name__ == "__main__":
    main()
