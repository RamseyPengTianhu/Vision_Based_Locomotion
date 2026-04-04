#!/usr/bin/env python3
"""
Neuro vs Teacher Baseline — Comprehensive Comparative Evaluation
=================================================================

Tests five core challenges:
  1. Jitter:           Action smoothness under normal conditions
  2. Noise Spike:      Robustness to single-frame scan noise spikes
  3. Persistent Noise: Robustness to continuous scan noise (simulating noisy vision)
  4. Scan Dropout:     Robustness to random scan occlusion/dropout
  5. Command Response: Latency to sudden velocity command changes

Usage:
  python scripts/rsl_rl/eval_neuro_compare.py --headless \\
    --neuro_ckpt  <path_to_neuro_stage2.pt>    \\
    --teacher_ckpt <path_to_teacher_baseline.pt> \\
    --num_envs 50 --eval_steps 500
"""

import argparse
from importlib.metadata import version
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Neuro vs Teacher comparison evaluation")
parser.add_argument("--neuro_ckpt", type=str, required=True, help="Path to Neuro Stage 2 checkpoint")
parser.add_argument("--teacher_ckpt", type=str, required=True, help="Path to Teacher baseline checkpoint")
parser.add_argument("--num_envs", type=int, default=50)
parser.add_argument("--eval_steps", type=int, default=500, help="Steps per evaluation phase")
parser.add_argument("--noise_scale", type=float, default=5.0, help="Noise spike multiplier for Challenge 2")
parser.add_argument("--persistent_noise_std", type=float, default=0.5, help="Persistent scan noise std")
parser.add_argument("--dropout_prob", type=float, default=0.3, help="Scan dropout probability per frame")
parser.add_argument("--cmd_step_vx", type=float, default=1.0, help="Sudden vx command for Challenge 5")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import os
import torch
import json
from datetime import datetime

from rsl_rl.runners import OnPolicyRunner
import isaaclab_tasks  # noqa: F401
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg

from unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg import NeuroPPORunnerCfg

# Constants
SINGLE_STEP_DIM = 286   # proprio(99) + scan(187)
PROPRIO_DIM = 99
SCAN_DIM = 187
HISTORY_LEN = 5
LAST_FRAME_START = 4 * SINGLE_STEP_DIM


# ─────────────────────────────────────────────────────
# Helper: Load a policy
# ─────────────────────────────────────────────────────
def load_policy(env, ckpt_path, agent_cfg, device):
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
    runner.load(ckpt_path)
    policy_fn = runner.get_inference_policy(device=device)
    try:
        policy_nn = runner.alg.policy
    except AttributeError:
        policy_nn = runner.alg.actor_critic
    return policy_fn, policy_nn


def get_obs(env):
    obs = env.get_observations()
    if version("rsl-rl-lib").startswith("2.3."):
        obs, _ = env.get_observations()
    return obs


def inject_scan_noise(obs, noise_std):
    """Add Gaussian noise to scan channels in all history frames."""
    obs_noisy = obs.clone()
    for frame in range(HISTORY_LEN):
        scan_start = frame * SINGLE_STEP_DIM + PROPRIO_DIM
        scan_end = scan_start + SCAN_DIM
        obs_noisy[:, scan_start:scan_end] += torch.randn_like(obs_noisy[:, scan_start:scan_end]) * noise_std
    return obs_noisy


def inject_scan_dropout(obs, dropout_prob):
    """Randomly zero out scan channels (simulating occlusion/blind spots)."""
    obs_dropped = obs.clone()
    for frame in range(HISTORY_LEN):
        scan_start = frame * SINGLE_STEP_DIM + PROPRIO_DIM
        scan_end = scan_start + SCAN_DIM
        mask = (torch.rand(obs.shape[0], SCAN_DIM, device=obs.device) > dropout_prob).float()
        obs_dropped[:, scan_start:scan_end] *= mask
    return obs_dropped


# ─────────────────────────────────────────────────────
# Challenge 1: Normal conditions — measure jitter
# ─────────────────────────────────────────────────────
def eval_jitter(policy_fn, env, num_steps, device):
    obs = get_obs(env)
    actions_list = []
    ang_vels = []
    rewards_total = []

    with torch.no_grad():
        for _ in range(num_steps):
            actions = policy_fn(obs)
            actions_list.append(actions.clone())
            ang_vels.append(obs[:, LAST_FRAME_START + 3 : LAST_FRAME_START + 6].clone())
            obs, rewards, _, _ = env.step(actions)
            rewards_total.append(rewards.mean().item())

    actions = torch.stack(actions_list)
    action_rate = (actions[1:] - actions[:-1]).norm(dim=-1)
    ang_vel_norms = torch.stack(ang_vels).norm(dim=-1)

    return {
        "action_rate_mean": action_rate.mean().item(),
        "action_rate_std": action_rate.std().item(),
        "ang_vel_mean_norm": ang_vel_norms.mean().item(),
        "ang_vel_std": ang_vel_norms.std().item(),
        "mean_reward": float(np.mean(rewards_total)),
    }


# ─────────────────────────────────────────────────────
# Challenge 2: Single-frame noise spike
# ─────────────────────────────────────────────────────
def eval_noise_spike(policy_fn, env, num_steps, noise_scale, device):
    obs = get_obs(env)
    spike_step = num_steps // 2

    actions_before_spike = None
    deviations = []

    with torch.no_grad():
        for step in range(num_steps):
            obs_input = obs.clone()
            if step == spike_step:
                obs_input = inject_scan_noise(obs_input, noise_scale)

            actions = policy_fn(obs_input)

            if step == spike_step - 1:
                actions_before_spike = actions.clone()
            if step >= spike_step and step < spike_step + 10 and actions_before_spike is not None:
                deviations.append((actions - actions_before_spike).norm(dim=-1).mean().item())

            obs, _, _, _ = env.step(actions)

    return {
        "spike_deviation_immediate": deviations[0] if deviations else 0,
        "spike_deviation_mean_10steps": float(np.mean(deviations)) if deviations else 0,
        "spike_deviation_max": float(np.max(deviations)) if deviations else 0,
    }


# ─────────────────────────────────────────────────────
# Challenge 3: Persistent scan noise (simulating noisy vision)
# ─────────────────────────────────────────────────────
def eval_persistent_noise(policy_fn, env, num_steps, noise_std, device):
    """Run with continuous scan noise and compare action smoothness + tracking."""
    obs = get_obs(env)
    actions_list = []
    tracking_errors = []
    rewards_total = []

    with torch.no_grad():
        for _ in range(num_steps):
            obs_noisy = inject_scan_noise(obs, noise_std)
            actions = policy_fn(obs_noisy)
            actions_list.append(actions.clone())

            # Tracking error
            base_vx = obs[:, LAST_FRAME_START]
            cmd_vx = obs[:, LAST_FRAME_START + 9]
            tracking_errors.append((base_vx - cmd_vx).abs().mean().item())

            obs, rewards, _, _ = env.step(actions)
            rewards_total.append(rewards.mean().item())

    actions = torch.stack(actions_list)
    action_rate = (actions[1:] - actions[:-1]).norm(dim=-1)

    return {
        "noisy_action_rate_mean": action_rate.mean().item(),
        "noisy_action_rate_std": action_rate.std().item(),
        "noisy_tracking_error_mean": float(np.mean(tracking_errors)),
        "noisy_mean_reward": float(np.mean(rewards_total)),
    }


# ─────────────────────────────────────────────────────
# Challenge 4: Scan dropout (occlusion simulation)
# ─────────────────────────────────────────────────────
def eval_scan_dropout(policy_fn, env, num_steps, dropout_prob, device):
    """Run with random scan dropout and measure degradation."""
    obs = get_obs(env)
    actions_list = []
    tracking_errors = []
    rewards_total = []

    with torch.no_grad():
        for _ in range(num_steps):
            obs_dropped = inject_scan_dropout(obs, dropout_prob)
            actions = policy_fn(obs_dropped)
            actions_list.append(actions.clone())

            base_vx = obs[:, LAST_FRAME_START]
            cmd_vx = obs[:, LAST_FRAME_START + 9]
            tracking_errors.append((base_vx - cmd_vx).abs().mean().item())

            obs, rewards, _, _ = env.step(actions)
            rewards_total.append(rewards.mean().item())

    actions = torch.stack(actions_list)
    action_rate = (actions[1:] - actions[:-1]).norm(dim=-1)

    return {
        "dropout_action_rate_mean": action_rate.mean().item(),
        "dropout_tracking_error_mean": float(np.mean(tracking_errors)),
        "dropout_mean_reward": float(np.mean(rewards_total)),
    }


# ─────────────────────────────────────────────────────
# Challenge 5: Command step response
# ─────────────────────────────────────────────────────
def eval_cmd_response(policy_fn, env, num_steps, cmd_step_vx, device):
    obs = get_obs(env)
    step_change = num_steps // 2
    tracking_before = []
    tracking_after = []

    with torch.no_grad():
        for step in range(num_steps):
            if step >= step_change:
                for frame in range(HISTORY_LEN):
                    cmd_start = frame * SINGLE_STEP_DIM + 9
                    obs[:, cmd_start] = cmd_step_vx
                    obs[:, cmd_start + 1] = 0.0
                    obs[:, cmd_start + 2] = 0.0

            actions = policy_fn(obs)
            obs, _, _, _ = env.step(actions)

            actual_vx = obs[:, LAST_FRAME_START]
            cmd_vx = obs[:, LAST_FRAME_START + 9]
            error = (actual_vx - cmd_vx).abs().mean().item()

            if step < step_change:
                tracking_before.append(error)
            else:
                tracking_after.append(error)

    steady_state_err = float(np.mean(tracking_after[-20:])) if tracking_after else 0
    settling_time = len(tracking_after)
    for i, err in enumerate(tracking_after):
        if err < steady_state_err * 2.0 + 0.05:
            settling_time = i
            break

    return {
        "tracking_error_before": float(np.mean(tracking_before)) if tracking_before else 0,
        "tracking_error_steady_state": steady_state_err,
        "settling_steps": settling_time,
        "settling_time_sec": settling_time * env.unwrapped.step_dt,
    }


# ─────────────────────────────────────────────────────
# Print helpers
# ─────────────────────────────────────────────────────
def print_section(title, metrics_keys, neuro_data, teacher_data, lower_better=True):
    direction = "lower = better" if lower_better else "higher = better"
    print(f"\n{title} ({direction})")
    print(f"  {'Metric':<35} {'Neuro':>10} {'Teacher':>10} {'Δ%':>10}")
    print(f"  {'-'*65}")
    for k in metrics_keys:
        n_val = neuro_data.get(k, 0)
        t_val = teacher_data.get(k, 0)
        delta = ((n_val - t_val) / max(abs(t_val), 1e-8)) * 100
        winner = "✓" if (delta < 0 and lower_better) or (delta > 0 and not lower_better) else ""
        print(f"  {k:<35} {n_val:>10.4f} {t_val:>10.4f} {delta:>+9.1f}% {winner}")


# ─────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────
def main():
    device = getattr(args, 'device', 'cuda:0')

    env_cfg = parse_env_cfg(
        "Unitree-G1-29dof-Neuro-Teacher",
        device=device,
        num_envs=args.num_envs,
        use_fabric=True,
        entry_point_key="play_env_cfg_entry_point",
    )
    env = gym.make("Unitree-G1-29dof-Neuro-Teacher", cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    neuro_cfg = NeuroPPORunnerCfg()
    from unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg import G1RoughPPORunnerCfg
    teacher_cfg = G1RoughPPORunnerCfg()

    all_results = {}

    for name, ckpt, cfg in [
        ("Neuro_Stage2", args.neuro_ckpt, neuro_cfg),
        ("Teacher_Baseline", args.teacher_ckpt, teacher_cfg),
    ]:
        print(f"\n{'='*60}")
        print(f"  Evaluating: {name}")
        print(f"  Checkpoint: {ckpt}")
        print(f"{'='*60}\n")

        policy_fn, _ = load_policy(env, ckpt, cfg, device)

        env.reset()
        print(f"  [{name}] Challenge 1: Jitter (normal conditions)...")
        ch1 = eval_jitter(policy_fn, env, args.eval_steps, device)

        env.reset()
        print(f"  [{name}] Challenge 2: Single-frame noise spike (scale={args.noise_scale})...")
        ch2 = eval_noise_spike(policy_fn, env, args.eval_steps, args.noise_scale, device)

        env.reset()
        print(f"  [{name}] Challenge 3: Persistent scan noise (std={args.persistent_noise_std})...")
        ch3 = eval_persistent_noise(policy_fn, env, args.eval_steps, args.persistent_noise_std, device)

        env.reset()
        print(f"  [{name}] Challenge 4: Scan dropout (p={args.dropout_prob})...")
        ch4 = eval_scan_dropout(policy_fn, env, args.eval_steps, args.dropout_prob, device)

        env.reset()
        print(f"  [{name}] Challenge 5: Command step response (vx={args.cmd_step_vx})...")
        ch5 = eval_cmd_response(policy_fn, env, args.eval_steps, args.cmd_step_vx, device)

        all_results[name] = {
            "ch1_jitter": ch1,
            "ch2_noise_spike": ch2,
            "ch3_persistent_noise": ch3,
            "ch4_scan_dropout": ch4,
            "ch5_command_response": ch5,
        }

    # ── Print Comparison ──
    neuro = all_results["Neuro_Stage2"]
    teacher = all_results["Teacher_Baseline"]

    print(f"\n{'='*70}")
    print("  COMPREHENSIVE COMPARISON: Neuro Stage 2 vs Teacher Baseline")
    print(f"{'='*70}")

    print_section(
        "Challenge 1: Action Smoothness (normal conditions)",
        ["action_rate_mean", "action_rate_std", "ang_vel_mean_norm", "mean_reward"],
        neuro["ch1_jitter"], teacher["ch1_jitter"], lower_better=True)

    print_section(
        "Challenge 2: Single-Frame Noise Spike Robustness",
        ["spike_deviation_immediate", "spike_deviation_mean_10steps"],
        neuro["ch2_noise_spike"], teacher["ch2_noise_spike"], lower_better=True)

    print_section(
        "Challenge 3: Persistent Scan Noise (simulating noisy vision)",
        ["noisy_action_rate_mean", "noisy_tracking_error_mean", "noisy_mean_reward"],
        neuro["ch3_persistent_noise"], teacher["ch3_persistent_noise"], lower_better=True)

    print_section(
        "Challenge 4: Scan Dropout (simulating occlusion)",
        ["dropout_action_rate_mean", "dropout_tracking_error_mean", "dropout_mean_reward"],
        neuro["ch4_scan_dropout"], teacher["ch4_scan_dropout"], lower_better=True)

    print_section(
        "Challenge 5: Command Step Response",
        ["settling_steps", "tracking_error_steady_state"],
        neuro["ch5_command_response"], teacher["ch5_command_response"], lower_better=True)

    # ── Save ──
    save_dir = os.path.join("logs", "rsl_rl", "neuro_teacher", "eval_comparison")
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(save_dir, f"comparison_{timestamp}.json")

    def to_serializable(d):
        if isinstance(d, dict):
            return {k: to_serializable(v) for k, v in d.items()}
        elif isinstance(d, (np.floating, np.integer)):
            return float(d)
        return d

    with open(save_path, "w") as f:
        json.dump(to_serializable(all_results), f, indent=2)
    print(f"\n  Results saved to: {save_path}")


if __name__ == "__main__":
    main()
    simulation_app.close()
