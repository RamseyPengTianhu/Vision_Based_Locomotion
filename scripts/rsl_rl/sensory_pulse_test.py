# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""
Sensory Pulse Test: Pre-Commit vs Post-Commit Sensitivity.

Validates the 2024 theory prediction: after commitment (high α),
sensory perturbations should have LESS influence on action.

Protocol:
  1. Collect rollout data, recording α at each step
  2. Identify pre-commit windows (α < thr_low) and post-commit windows (α > thr_high)
  3. Inject identical scan perturbation pulses in both conditions
  4. Compare: Δα, Δm_commit, Δaction

Usage:
  python scripts/rsl_rl/sensory_pulse_test.py --task Unitree-G1-29dof-Neuro-Teacher \\
    --checkpoint <CKPT> --num_envs 200 --headless
"""

"""Launch Isaac Sim Simulator first."""
import argparse
from importlib.metadata import version

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Pre/post-commit sensory pulse test.")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=200)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--steps", type=int, default=1000, help="Steps to collect rollout data.")
parser.add_argument("--pulse_eps", type=float, default=2.0,
                    help="L2 norm of the scan perturbation pulse.")
parser.add_argument("--thr_low", type=float, default=0.3,
                    help="Alpha threshold for pre-commit condition.")
parser.add_argument("--thr_high", type=float, default=0.7,
                    help="Alpha threshold for post-commit condition.")
parser.add_argument("--output_dir", type=str, default="logs/sensory_pulse_test")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""
import gymnasium as gym
import os
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg


# ==========================================================================
# Core: Forward with scan perturbation
# ==========================================================================
def _fixed_norm_noise(shape, eps, device, dtype):
    """Generate noise with fixed L2 norm = eps."""
    n = torch.randn(shape, device=device, dtype=dtype)
    n = n / (n.norm(dim=-1, keepdim=True) + 1e-8)
    return n * eps


def forward_with_scan_pulse(policy, obs, z_acc_init, scan_noise=None):
    """
    One forward pass. If scan_noise is not None, add it to scan at the last
    history frame (most recent observation), simulating a sudden terrain change.

    Returns: action, alpha, m_commit, m_raw, z_acc_out
    """
    B = obs.shape[0]
    device = obs.device
    dtype = obs.dtype

    proprio_hist, scan_hist, proprio_hist_flat = policy._process_actor_obs(obs)
    H = proprio_hist.shape[1]
    beta = torch.sigmoid(policy.w_beta)

    z_acc = z_acc_init.clone() if z_acc_init is not None else \
        torch.zeros(B, policy.z_acc_dim, device=device, dtype=dtype)
    m_commit = torch.zeros(B, policy.d_mov, device=device, dtype=dtype)

    for t in range(H):
        scan_t = scan_hist[:, t, :]

        # Inject scan pulse at the LAST frame only
        if scan_noise is not None and t == H - 1:
            scan_t = scan_t + scan_noise

        z_t = policy.height_encoder(scan_t)
        proprio_t = proprio_hist[:, t, :]
        x_base = torch.cat([proprio_t, z_t], dim=-1)
        h_t = policy.fusion_mlp(x_base)

        n_t = policy.proj_null(h_t)
        m_raw = policy.proj_mov(h_t)
        q_t = policy.q_proj(n_t)

        if z_acc_init is None or t == H - 1:
            z_acc = (1.0 - beta) * z_acc + beta * q_t

        alpha_logit = policy.meta_gate_zacc(z_acc)
        alpha_t = torch.sigmoid(alpha_logit / policy.gate_temperature)

        m_auto = policy.mov_auto(m_commit)
        m_commit = (1.0 - alpha_t) * m_raw + alpha_t * m_auto

    feat = m_commit
    exec_input = torch.cat([proprio_hist_flat, feat], dim=-1)
    action = policy.actor_exec(exec_input)

    return action, alpha_t, m_commit, m_raw, z_acc


# ==========================================================================
# Main
# ==========================================================================
def main():
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="play_env_cfg_entry_point",
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    env = gym.make(args_cli.task, cfg=env_cfg)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"\n[INFO]: Loading checkpoint: {resume_path}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)

    policy = runner.alg.policy
    policy.eval()

    if hasattr(policy, 'init_neuro_states'):
        policy.init_neuro_states(env.unwrapped.num_envs, agent_cfg.device)

    # ================================================================
    # Phase 1: Collect rollout data with alpha labels
    # ================================================================
    print(f"\n[INFO] Phase 1: Collecting {args_cli.steps} steps of rollout data...")
    obs_buffer = []
    z_acc_buffer = []
    alpha_buffer = []

    obs = env.get_observations()
    if version("rsl-rl-lib").startswith("2.3."):
        obs, _ = env.get_observations()

    is_persistent = getattr(policy, 'persistent_z_acc', False)

    with torch.inference_mode():
        for step in range(args_cli.steps):
            obs_buffer.append(obs.clone())
            if is_persistent and policy._z_acc_persistent is not None:
                z_acc_buffer.append(policy._z_acc_persistent.detach().clone())

            actions = policy.act_inference(obs)

            # Record alpha
            alpha = getattr(policy, 'last_alpha', None)
            if alpha is not None:
                alpha_buffer.append(alpha.detach().clone().squeeze(-1))  # [B]

            obs, _, dones, infos = env.step(actions)
            if hasattr(policy, 'reset_neuro_states') and dones.any():
                done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
                policy.reset_neuro_states(done_ids)

    print(f"  Collected {len(obs_buffer)} obs, {len(alpha_buffer)} alpha values")

    # ================================================================
    # Phase 2: Identify pre-commit and post-commit samples
    # ================================================================
    print(f"\n[INFO] Phase 2: Categorizing samples by commitment level...")
    thr_low = args_cli.thr_low
    thr_high = args_cli.thr_high

    pre_commit_indices = []   # (step, env_idx) where alpha < thr_low
    post_commit_indices = []  # (step, env_idx) where alpha > thr_high

    for step_idx, alpha_step in enumerate(alpha_buffer):
        alpha_np = alpha_step.cpu().numpy()
        for env_idx in range(len(alpha_np)):
            if alpha_np[env_idx] < thr_low:
                pre_commit_indices.append((step_idx, env_idx))
            elif alpha_np[env_idx] > thr_high:
                post_commit_indices.append((step_idx, env_idx))

    print(f"  Pre-commit  samples (α < {thr_low}): {len(pre_commit_indices)}")
    print(f"  Post-commit samples (α > {thr_high}): {len(post_commit_indices)}")

    if len(pre_commit_indices) < 10 or len(post_commit_indices) < 10:
        print("\n  ⚠️ Not enough samples in one category. Try adjusting thresholds.")
        print(f"  Alpha distribution: mean={np.mean([a.mean().item() for a in alpha_buffer]):.4f}")
        # Fall back to median split
        all_alphas = torch.cat(alpha_buffer).cpu().numpy().flatten()
        median_alpha = np.median(all_alphas)
        print(f"  Median α = {median_alpha:.4f}")
        print(f"  Using median split instead...")
        thr_low = median_alpha
        thr_high = median_alpha
        pre_commit_indices = []
        post_commit_indices = []
        for step_idx, alpha_step in enumerate(alpha_buffer):
            alpha_np = alpha_step.cpu().numpy()
            for env_idx in range(len(alpha_np)):
                if alpha_np[env_idx] < median_alpha:
                    pre_commit_indices.append((step_idx, env_idx))
                else:
                    post_commit_indices.append((step_idx, env_idx))
        print(f"  Pre-commit  (α < {median_alpha:.4f}): {len(pre_commit_indices)}")
        print(f"  Post-commit (α ≥ {median_alpha:.4f}): {len(post_commit_indices)}")

    # Subsample for efficiency (max 2000 per condition)
    MAX_SAMPLES = 2000
    rng = np.random.default_rng(42)
    if len(pre_commit_indices) > MAX_SAMPLES:
        sel = rng.choice(len(pre_commit_indices), MAX_SAMPLES, replace=False)
        pre_commit_indices = [pre_commit_indices[i] for i in sel]
    if len(post_commit_indices) > MAX_SAMPLES:
        sel = rng.choice(len(post_commit_indices), MAX_SAMPLES, replace=False)
        post_commit_indices = [post_commit_indices[i] for i in sel]

    # ================================================================
    # Phase 3: Inject scan pulse and measure sensitivity
    # ================================================================
    print(f"\n[INFO] Phase 3: Injecting scan pulses (eps={args_cli.pulse_eps})...")
    device = next(policy.parameters()).device
    scan_dim = policy.scan_input_dim

    results = {"pre_commit": {}, "post_commit": {}}

    for condition, indices in [("pre_commit", pre_commit_indices),
                                ("post_commit", post_commit_indices)]:
        delta_alpha_list = []
        delta_m_commit_list = []
        delta_action_list = []
        alpha_original_list = []

        for step_idx, env_idx in indices:
            # Get single-env obs and z_acc
            obs_i = obs_buffer[step_idx][env_idx:env_idx+1].to(device)
            z_acc_i = z_acc_buffer[step_idx][env_idx:env_idx+1].to(device) \
                if z_acc_buffer else None

            with torch.no_grad():
                # Baseline forward (no pulse)
                a_base, alpha_base, mc_base, mr_base, zacc_base = \
                    forward_with_scan_pulse(policy, obs_i, z_acc_i, scan_noise=None)

                # Perturbed forward (with scan pulse)
                pulse = _fixed_norm_noise((1, scan_dim), args_cli.pulse_eps, device, obs_i.dtype)
                a_pert, alpha_pert, mc_pert, mr_pert, zacc_pert = \
                    forward_with_scan_pulse(policy, obs_i, z_acc_i, scan_noise=pulse)

            # Measure deltas
            d_alpha = (alpha_pert - alpha_base).abs().item()
            d_m = (mc_pert - mc_base).norm().item()
            d_action = (a_pert - a_base).norm().item()

            delta_alpha_list.append(d_alpha)
            delta_m_commit_list.append(d_m)
            delta_action_list.append(d_action)
            alpha_original_list.append(alpha_base.item())

        results[condition] = {
            "n_samples": len(indices),
            "mean_alpha_orig": np.mean(alpha_original_list),
            "delta_alpha": np.mean(delta_alpha_list),
            "delta_alpha_std": np.std(delta_alpha_list),
            "delta_m_commit": np.mean(delta_m_commit_list),
            "delta_m_commit_std": np.std(delta_m_commit_list),
            "delta_action": np.mean(delta_action_list),
            "delta_action_std": np.std(delta_action_list),
            # Raw for plotting
            "_deltas": {
                "alpha": delta_alpha_list,
                "m_commit": delta_m_commit_list,
                "action": delta_action_list,
                "alpha_orig": alpha_original_list,
            }
        }

    # ================================================================
    # Phase 4: Print and Plot Results
    # ================================================================
    output_dir = os.path.abspath(args_cli.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("  SENSORY PULSE TEST — PRE-COMMIT vs POST-COMMIT")
    print(f"  Pulse L2 norm: {args_cli.pulse_eps}, applied to scan (dim={scan_dim})")
    print("=" * 70)

    pre = results["pre_commit"]
    post = results["post_commit"]

    header = f"  {'Metric':<25} {'Pre-commit':>15} {'Post-commit':>15} {'Ratio P/Q':>12}"
    print(header)
    print("  " + "-" * 67)

    for metric, label in [
        ("delta_alpha", "|Δα|"),
        ("delta_m_commit", "||Δm_commit||"),
        ("delta_action", "||Δaction||"),
    ]:
        pre_val = pre[metric]
        post_val = post[metric]
        ratio = pre_val / (post_val + 1e-10)
        pre_std = pre[f"{metric}_std"]
        post_std = post[f"{metric}_std"]
        print(f"  {label:<25} {pre_val:>10.6f}±{pre_std:<4.4f} {post_val:>10.6f}±{post_std:<4.4f} {ratio:>10.2f}x")

    print(f"\n  Samples: pre={pre['n_samples']}, post={post['n_samples']}")
    print(f"  Mean orig α: pre={pre['mean_alpha_orig']:.4f}, post={post['mean_alpha_orig']:.4f}")

    # Theory prediction
    print("\n  --- Theory Prediction (Nature 2024) ---")
    action_ratio = pre["delta_action"] / (post["delta_action"] + 1e-10)
    if action_ratio > 1.5:
        print(f"  ✅ CONFIRMED: Pre-commit sensitivity {action_ratio:.1f}x > Post-commit")
        print(f"     → Commitment DOES attenuate sensory influence on actions")
    elif action_ratio > 1.0:
        print(f"  ⚠️ WEAK: Pre-commit only {action_ratio:.2f}x > Post-commit")
    else:
        print(f"  ❌ NOT CONFIRMED: Post-commit sensitivity ≥ Pre-commit ({1/action_ratio:.2f}x)")

    # ---- Plot ----
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax_idx, (metric, label) in enumerate([
        ("alpha", "|Δα|"),
        ("m_commit", "||Δm_commit||"),
        ("action", "||Δaction||"),
    ]):
        pre_data = pre["_deltas"][metric]
        post_data = post["_deltas"][metric]

        ax = axes[ax_idx]
        bp = ax.boxplot([pre_data, post_data],
                        labels=["Pre-commit\n(low α)", "Post-commit\n(high α)"],
                        patch_artist=True)
        bp["boxes"][0].set_facecolor("#5BC0EB")
        bp["boxes"][1].set_facecolor("#FFA07A")
        ax.set_ylabel(label)
        ax.set_title(f"Sensory Pulse → {label}")
        ax.grid(True, alpha=0.3)

    plt.suptitle(f"Sensory Pulse Test (scan perturbation eps={args_cli.pulse_eps})",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "sensory_pulse_boxplot.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\n[SAVED] Boxplot → {plot_path}")

    # ---- Scatter: Δaction vs α_orig ----
    fig, ax = plt.subplots(figsize=(8, 5))
    pre_a = pre["_deltas"]["alpha_orig"]
    pre_d = pre["_deltas"]["action"]
    post_a = post["_deltas"]["alpha_orig"]
    post_d = post["_deltas"]["action"]
    ax.scatter(pre_a, pre_d, c="#5BC0EB", alpha=0.4, s=8, label="Pre-commit")
    ax.scatter(post_a, post_d, c="#FFA07A", alpha=0.4, s=8, label="Post-commit")
    ax.set_xlabel("Original α (commitment level)")
    ax.set_ylabel("||Δaction|| after scan pulse")
    ax.set_title("Action Sensitivity vs Commitment Level")
    ax.legend()
    ax.grid(True, alpha=0.3)
    scatter_path = os.path.join(output_dir, "sensitivity_vs_alpha.png")
    plt.savefig(scatter_path, dpi=150)
    plt.close()
    print(f"[SAVED] Scatter → {scatter_path}")

    print(f"\n  All outputs → {output_dir}/")
    print("=" * 70)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
