#!/usr/bin/env python3
"""
Standalone Phase 1 Evaluation Script
=====================================

Usage (from unitree_rl_lab root, with conda env activated):

    python scripts/rsl_rl/eval_phase1.py \
        --task=Unitree-G1-29dof-Rough-Distill \
        --num_envs=50 --headless --enable_cameras \
        --load_run=<DISTILL_RUN_DIR> \
        --checkpoint=model_XXXX.pt \
        --eval_steps=500

This loads a Phase 1 checkpoint, runs the 3-condition evaluation, and
prints the summary + saves CSV to the run's log directory.
"""

import gymnasium as gym
import pathlib
import sys

sys.path.insert(0, f"{pathlib.Path(__file__).parent.parent}")
from list_envs import import_packages  # noqa: F401
sys.path.pop(0)

tasks = [t.id for t in gym.registry.values() if "Unitree" in t.id and "Isaac" not in t.id]

import argparse
import argcomplete
from isaaclab.app import AppLauncher
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Phase 1 evaluation for distillation.")
parser.add_argument("--num_envs", type=int, default=50)
parser.add_argument("--task", type=str, default=None, choices=tasks)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--eval_steps", type=int, default=500, help="Rollout steps per condition.")
parser.add_argument("--perturb_mode", type=str, default="noise", choices=["noise", "zero"])
parser.add_argument("--perturb_std", type=float, default=0.3)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
argcomplete.autocomplete(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = True
args_cli.headless = True

sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── rest of imports ──

import gymnasium as gym
import os
import torch

from rsl_rl.runners import OnPolicyRunner
from rsl_rl.eval.eval_phase1 import evaluate_phase1_protocol

import isaaclab_tasks  # noqa: F401
import unitree_rl_lab.tasks  # noqa: F401
from isaaclab.envs import ManagerBasedRLEnvCfg, DirectRLEnvCfg, DirectMARLEnvCfg, DirectMARLEnv, multi_agent_to_single_agent
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg,
         agent_cfg: RslRlOnPolicyRunnerCfg):

    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs else env_cfg.scene.num_envs

    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device else env_cfg.sim.device

    # log path (same as training)
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)

    # create env
    env = gym.make(args_cli.task, cfg=env_cfg)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # create runner + load checkpoint
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    print(f"[EvalPhase1] Loading checkpoint: {resume_path}")
    runner.load(resume_path)

    # CSV saved next to checkpoint
    csv_path = os.path.join(os.path.dirname(resume_path), "eval_phase1.csv")

    # run evaluation
    summary = evaluate_phase1_protocol(
        runner,
        num_steps=args_cli.eval_steps,
        perturb_mode=args_cli.perturb_mode,
        perturb_std=args_cli.perturb_std,
        save_csv=csv_path,
    )

    env.close()
    return summary


if __name__ == "__main__":
    main()
    simulation_app.close()
