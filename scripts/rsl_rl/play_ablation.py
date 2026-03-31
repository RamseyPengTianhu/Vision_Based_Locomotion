# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""
Stage 3 Scene-Based Ablation Script for ActorCriticNeuro.

Runs ablation on flat or rough terrain with detailed gate metrics.

Usage:
  python scripts/rsl_rl/play_ablation.py --task Unitree-G1-29dof-Neuro-Teacher \
    --ablation <MODE> --checkpoint <CKPT> --terrain <flat|rough> \
    --num_envs 1000 --headless

Modes:
  normal, force_alpha_0, force_alpha_1, zero_null, zero_potent,
  zero_commit, zero_potent_alpha0
"""

"""Launch Isaac Sim Simulator first."""
import argparse
from importlib.metadata import version

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Scene-based ablation for ActorCriticNeuro.")
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=200)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--real-time", action="store_true", default=False)
parser.add_argument(
    "--ablation",
    type=str,
    default="normal",
    choices=[
        "normal", "force_alpha_0", "force_alpha_1",
        "zero_null", "zero_potent", "zero_commit",
        "zero_potent_alpha0",
    ],
)
parser.add_argument(
    "--terrain",
    type=str,
    default="rough",
    choices=["flat", "rough"],
    help="Terrain type: flat or rough.",
)
parser.add_argument("--steps", type=int, default=2000)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.video:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""
import gymnasium as gym
import os
import time
import torch
import numpy as np

from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg


# ---- Ablation config ----
ABLATION_KWARGS = {
    "normal":             dict(),
    "force_alpha_0":      dict(force_alpha=0.0),
    "force_alpha_1":      dict(force_alpha=1.0),
    "zero_null":          dict(zero_null=True),
    "zero_potent":        dict(zero_potent=True),
    "zero_commit":        dict(zero_commit=True),
    "zero_potent_alpha0": dict(zero_potent=True, force_alpha=0.0),
}

PREDICTIONS = {
    "normal":             "Learned α baseline — best on rough.",
    "force_alpha_0":      "2025: input-driven, jittery on rough.",
    "force_alpha_1":      "2025: autonomous, falls on novel terrain.",
    "zero_null":          "2024: remove prep — movement UNAFFECTED.",
    "zero_potent":        "2024: remove m_raw (m_auto may compensate).",
    "zero_commit":        "2024: zero execution latent — DEGRADE.",
    "zero_potent_alpha0": "2024: m_commit=0, should be WORST.",
}


class GateTracker:
    """Track per-episode gate (α) statistics + collapse events."""
    COMMIT_THRESH = 0.5

    def __init__(self, num_envs, device, collapse_thr_on=0.7, collapse_thr_off=0.3):
        self.num_envs = num_envs
        self.device = device
        self.collapse_thr_on = collapse_thr_on
        self.collapse_thr_off = collapse_thr_off
        self.reset_all()

    def reset_all(self):
        # Per-env accumulators (active episode)
        self.ep_alphas = [[] for _ in range(self.num_envs)]
        self.ep_commit_shifts = [[] for _ in range(self.num_envs)]
        self.ep_z_acc_norms = [[] for _ in range(self.num_envs)]
        self.ep_collapse_events = [[] for _ in range(self.num_envs)]  # list of (step, z_before, z_after, alpha_before, alpha_after)
        self.prev_alpha = np.zeros(self.num_envs)
        # Completed episode stats
        self.completed = []  # list of dicts

    def step(self, alpha, commit_shift, z_acc_norm=None):
        """alpha: [B], commit_shift: [B] or None, z_acc_norm: [B] or None."""
        if alpha is None:
            return
        alpha_np = alpha.detach().cpu().numpy().flatten()
        shift_np = commit_shift.detach().cpu().numpy() if commit_shift is not None else None
        z_np = z_acc_norm.detach().cpu().numpy().flatten() if z_acc_norm is not None else None

        for i in range(self.num_envs):
            step_idx = len(self.ep_alphas[i])
            self.ep_alphas[i].append(float(alpha_np[i]))
            if shift_np is not None:
                self.ep_commit_shifts[i].append(float(shift_np[i]))
            if z_np is not None:
                self.ep_z_acc_norms[i].append(float(z_np[i]))

            # Detect hysteresis crossing (collapse event)
            if (self.prev_alpha[i] <= self.collapse_thr_off
                    and alpha_np[i] > self.collapse_thr_on
                    and z_np is not None and step_idx > 0):
                z_before = self.ep_z_acc_norms[i][-2] if len(self.ep_z_acc_norms[i]) >= 2 else 0.0
                z_after = float(z_np[i])
                self.ep_collapse_events[i].append({
                    "step": step_idx,
                    "z_before": z_before,
                    "z_after": z_after,
                    "alpha_before": float(self.prev_alpha[i]),
                    "alpha_after": float(alpha_np[i]),
                })

        self.prev_alpha = alpha_np.copy()

    def on_done(self, dones, time_outs=None):
        """Process episode completions."""
        done_idx = dones.nonzero(as_tuple=False).squeeze(-1).cpu().tolist()
        if isinstance(done_idx, int):
            done_idx = [done_idx]
        for i in done_idx:
            if len(self.ep_alphas[i]) < 2:
                self.ep_alphas[i] = []
                self.ep_commit_shifts[i] = []
                self.ep_z_acc_norms[i] = []
                self.ep_collapse_events[i] = []
                self.prev_alpha[i] = 0.0
                continue
            alphas = np.array(self.ep_alphas[i])
            is_fall = False
            if time_outs is not None:
                is_fall = not time_outs[i].item()

            # 1. mean_alpha
            mean_a = float(alphas.mean())
            # 2. alpha_std
            std_a = float(alphas.std())
            # 3. switch_count
            committed = alphas > self.COMMIT_THRESH
            switches = int(np.sum(np.abs(np.diff(committed.astype(int)))))
            # 4. first_commit_time
            high_indices = np.where(committed)[0]
            first_commit = int(high_indices[0]) if len(high_indices) > 0 else len(alphas)
            # 5. high_commit_dwell_time (mean consecutive run of committed)
            runs = []
            run_len = 0
            for c in committed:
                if c:
                    run_len += 1
                else:
                    if run_len > 0:
                        runs.append(run_len)
                    run_len = 0
            if run_len > 0:
                runs.append(run_len)
            mean_dwell = float(np.mean(runs)) if runs else 0.0
            # 6. mean_commit_shift
            mean_shift = float(np.mean(self.ep_commit_shifts[i])) if self.ep_commit_shifts[i] else 0.0
            # 7. z_acc stats
            z_norms = np.array(self.ep_z_acc_norms[i]) if self.ep_z_acc_norms[i] else np.array([0.0])
            mean_z = float(z_norms.mean())
            # 8. collapse events
            collapse_events = self.ep_collapse_events[i]
            n_collapses = len(collapse_events)
            mean_z_drop = 0.0
            if n_collapses > 0:
                drops = [(e["z_after"] / e["z_before"] if e["z_before"] > 1e-6 else 1.0)
                         for e in collapse_events]
                mean_z_drop = float(np.mean(drops))  # ratio: <1 means z_acc shrunk

            self.completed.append({
                "is_fall": is_fall,
                "ep_len": len(alphas),
                "mean_alpha": mean_a,
                "alpha_std": std_a,
                "switch_count": switches,
                "first_commit_time": first_commit,
                "high_commit_dwell": mean_dwell,
                "mean_commit_shift": mean_shift,
                "mean_z_acc_norm": mean_z,
                "collapse_count": n_collapses,
                "mean_z_drop_ratio": mean_z_drop,
            })
            # Reset for next episode
            self.ep_alphas[i] = []
            self.ep_commit_shifts[i] = []
            self.ep_z_acc_norms[i] = []
            self.ep_collapse_events[i] = []
            self.prev_alpha[i] = 0.0

    def summary(self):
        if not self.completed:
            return {}
        df = self.completed
        n = len(df)
        falls = sum(1 for e in df if e["is_fall"])
        s = {
            "n_episodes": n,
            "fall_count": falls,
            "fall_rate": falls / n * 100 if n > 0 else 0,
            "mean_alpha": np.mean([e["mean_alpha"] for e in df]),
            "alpha_std": np.mean([e["alpha_std"] for e in df]),
            "mean_switch_count": np.mean([e["switch_count"] for e in df]),
            "mean_first_commit": np.mean([e["first_commit_time"] for e in df]),
            "mean_dwell": np.mean([e["high_commit_dwell"] for e in df]),
            "mean_commit_shift": np.mean([e["mean_commit_shift"] for e in df]),
            "mean_ep_len": np.mean([e["ep_len"] for e in df]),
            "mean_z_acc_norm": np.mean([e["mean_z_acc_norm"] for e in df]),
            "mean_collapse_count": np.mean([e["collapse_count"] for e in df]),
            "total_collapse_events": sum(e["collapse_count"] for e in df),
        }
        # Only compute z_drop ratio for episodes that had collapses
        eps_with_collapse = [e for e in df if e["collapse_count"] > 0]
        if eps_with_collapse:
            s["mean_z_drop_ratio"] = np.mean([e["mean_z_drop_ratio"] for e in eps_with_collapse])
            s["eps_with_collapse"] = len(eps_with_collapse)
        else:
            s["mean_z_drop_ratio"] = None
            s["eps_with_collapse"] = 0
        return s


def main():
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="play_env_cfg_entry_point",
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    # NOTE: --terrain is a LABEL for display purposes only.
    # To switch terrain, manually edit rough_env_neuro_cfg.py:
    #   ROUGH: terrain_generator=ROUGH_TERRAINS_CFG (default)
    #   FLAT:  terrain_generator=FLAT_TERRAINS_CFG

    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)

    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(os.path.dirname(resume_path), "videos",
                                         f"ablation_{args_cli.ablation}_{args_cli.terrain}"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)

    policy = runner.alg.policy
    policy.eval()

    # Initialize persistent neuro state for cross-step accumulation
    num_envs_init = env.unwrapped.num_envs
    if hasattr(policy, 'init_neuro_states'):
        policy.init_neuro_states(num_envs_init, agent_cfg.device)

    ablation_mode = args_cli.ablation
    abl_kwargs = ABLATION_KWARGS[ablation_mode]
    terrain_type = args_cli.terrain

    print(f"\n{'='*70}")
    print(f"  ABLATION: {ablation_mode}  |  TERRAIN: {terrain_type}")
    print(f"  kwargs:   {abl_kwargs}")
    print(f"  Theory:   {PREDICTIONS[ablation_mode]}")
    print(f"{'='*70}\n")

    dt = env.unwrapped.step_dt
    obs = env.get_observations()
    if version("rsl-rl-lib").startswith("2.3."):
        obs, _ = env.get_observations()

    num_envs = obs.shape[0]
    # Get collapse thresholds from policy if available
    thr_on = getattr(policy, 'collapse_thr_on', 0.7)
    thr_off = getattr(policy, 'collapse_thr_off', 0.3)
    gate_tracker = GateTracker(num_envs, device=obs.device,
                               collapse_thr_on=thr_on, collapse_thr_off=thr_off)

    rewards_all = []
    step_count = 0
    max_steps = args_cli.steps

    while simulation_app.is_running() and step_count < max_steps:
        start_time = time.time()
        with torch.inference_mode():
            if ablation_mode == "normal":
                actions = policy.act_inference(obs)
            else:
                actions = policy.act_inference_ablation(obs, **abl_kwargs)

            obs, rewards, dones, infos = env.step(actions)

            rewards_all.append(rewards.mean().item())

            # Get alpha, commit_shift, z_acc_norm
            alpha = getattr(policy, "last_alpha", None)
            commit_shift = None
            if (hasattr(policy, "last_m_t") and policy.last_m_t is not None
                    and hasattr(policy, "last_m_raw") and policy.last_m_raw is not None):
                commit_shift = (policy.last_m_t - policy.last_m_raw).norm(dim=-1)
            z_acc_norm = None
            if hasattr(policy, '_z_acc_persistent') and policy._z_acc_persistent is not None:
                z_acc_norm = policy._z_acc_persistent.norm(dim=-1)

            gate_tracker.step(alpha, commit_shift, z_acc_norm)

            if dones.any():
                time_outs = infos.get("time_outs", None)
                gate_tracker.on_done(dones, time_outs)
                # Reset persistent neuro state for done envs
                done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
                if hasattr(policy, 'reset_neuro_states'):
                    policy.reset_neuro_states(done_ids)

        step_count += 1
        if args_cli.video and step_count >= args_cli.video_length:
            break
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # ---- Summary ----
    stats = gate_tracker.summary()

    print(f"\n{'='*70}")
    print(f"  ABLATION: {ablation_mode}  |  TERRAIN: {terrain_type}")
    print(f"{'='*70}")
    print(f"  Steps:               {step_count}")
    print(f"  Mean reward/step:    {np.mean(rewards_all):.4f} ± {np.std(rewards_all):.4f}")

    if stats:
        print(f"\n  --- Episode Stats ({stats['n_episodes']} episodes) ---")
        print(f"  Falls:               {stats['fall_count']}  ({stats['fall_rate']:.1f}%)")
        print(f"  Mean ep length:      {stats['mean_ep_len']:.1f} steps")
        print(f"\n  --- Gate Metrics ---")
        print(f"  1. mean_alpha:       {stats['mean_alpha']:.4f}")
        print(f"  2. alpha_std:        {stats['alpha_std']:.4f}")
        print(f"  3. switch_count:     {stats['mean_switch_count']:.2f} /ep")
        print(f"  4. first_commit_t:   {stats['mean_first_commit']:.1f} steps")
        print(f"  5. hi_commit_dwell:  {stats['mean_dwell']:.1f} steps")
        print(f"  6. commit_shift:     {stats['mean_commit_shift']:.4f}  (||m_commit-m_raw||)")
        print(f"  7. mean_z_acc_norm:  {stats['mean_z_acc_norm']:.4f}")
        print(f"\n  --- Collapse Events (Stage 4) ---")
        print(f"  8. collapse_count:   {stats['mean_collapse_count']:.2f} /ep  (total: {stats['total_collapse_events']})")
        print(f"  9. eps_with_collapse: {stats['eps_with_collapse']} / {stats['n_episodes']}")
        if stats['mean_z_drop_ratio'] is not None:
            print(f"  10. z_acc_drop_ratio: {stats['mean_z_drop_ratio']:.4f}  (< 1.0 = evidence reset)")
        else:
            print(f"  10. z_acc_drop_ratio: N/A  (no collapse events detected)")
    else:
        print(f"  No completed episodes in {step_count} steps.")

    print(f"\n  Theory: {PREDICTIONS[ablation_mode]}")
    print(f"{'='*70}\n")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
