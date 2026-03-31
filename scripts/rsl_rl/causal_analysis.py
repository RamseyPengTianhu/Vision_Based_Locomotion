# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""
Causal Separation Analysis for ActorCriticNeuro (2024 Theory Validation).

Three analyses:
  1. Perturbation Sensitivity (4-point chain): n_t → q_t → z_acc → feat
  2. PCA Visualization: n_t vs m_raw latent spaces
  3. Orthogonality Metrics: pairwise cosine, CKA, R² linear probe

Usage:
  python scripts/rsl_rl/causal_analysis.py --task Unitree-G1-29dof-Neuro-Teacher \\
    --checkpoint <CKPT> --num_envs 200 --headless
"""

"""Launch Isaac Sim Simulator first."""
import argparse
from importlib.metadata import version

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Causal separation analysis for ActorCriticNeuro.")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=200)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--steps", type=int, default=500, help="Steps to collect data.")
parser.add_argument("--output_dir", type=str, default="logs/causal_analysis",
                    help="Directory to save results.")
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
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg


# ==========================================================================
# Perturbation Sensitivity — 4-point causal chain
#   n_t → q_t → z_acc → α → m_commit(feat) → action
# ==========================================================================
def _fixed_norm_noise(x, eps):
    """Noise with fixed L2 norm = eps, regardless of dimension."""
    n = torch.randn_like(x)
    n = n / (n.norm(dim=-1, keepdim=True) + 1e-8)
    return n * eps


def _single_forward(policy, proprio_hist, scan_hist, proprio_hist_flat, H, beta,
                    z_acc_init=None,
                    perturb_n=None, perturb_q=None, perturb_zacc=None, perturb_feat=None):
    """One forward pass with optional perturbation at exactly one point."""
    B = proprio_hist.shape[0]
    device = proprio_hist.device

    z_acc = z_acc_init.clone() if z_acc_init is not None else \
        torch.zeros(B, policy.z_acc_dim, device=device)
    m_commit = torch.zeros(B, policy.d_mov, device=device)

    last_n = last_q = last_zacc = None

    for t in range(H):
        scan_t = scan_hist[:, t, :]
        z_t = policy.height_encoder(scan_t)
        proprio_t = proprio_hist[:, t, :]
        x_base = torch.cat([proprio_t, z_t], dim=-1)
        h_t = policy.fusion_mlp(x_base)

        n_t = policy.proj_null(h_t)
        m_raw = policy.proj_mov(h_t)

        # Perturb n_t at last frame
        if perturb_n is not None and t == H - 1:
            n_t = n_t + perturb_n

        q_t = policy.q_proj(n_t)

        # Perturb q_t at last frame
        if perturb_q is not None and t == H - 1:
            q_t = q_t + perturb_q

        # z_acc accumulation (newest-frame-only if persistent)
        if z_acc_init is None or t == H - 1:
            z_acc = (1.0 - beta) * z_acc + beta * q_t

        # Perturb z_acc at last frame (after accumulation)
        if perturb_zacc is not None and t == H - 1:
            z_acc = z_acc + perturb_zacc

        alpha_logit = policy.meta_gate_zacc(z_acc)
        alpha_t = torch.sigmoid(alpha_logit / policy.gate_temperature)

        m_auto = policy.mov_auto(m_commit)
        m_commit = (1.0 - alpha_t) * m_raw + alpha_t * m_auto

        last_n = n_t
        last_q = q_t
        last_zacc = z_acc.clone()

    feat = m_commit
    # Perturb feat directly
    if perturb_feat is not None:
        feat = feat + perturb_feat

    exec_input = torch.cat([proprio_hist_flat, feat], dim=-1)
    action = policy.actor_exec(exec_input)
    return action, last_n, last_q, last_zacc, feat


def perturbation_analysis(policy, obs_buffer, z_acc_buffer=None,
                          eps_values=(0.01, 0.1, 0.5, 1.0)):
    """
    Test sensitivity at 4 points: n_t → q_t → z_acc → feat.
    All perturbations use fixed L2 norm = eps.
    """
    policy.eval()
    device = next(policy.parameters()).device
    use_persistent = z_acc_buffer is not None
    points = ["n_t", "q_t", "z_acc", "feat"]
    results = {}

    for eps in eps_values:
        deltas = {p: [] for p in points}

        for idx, obs in enumerate(obs_buffer):
            obs = obs.to(device)
            proprio_hist, scan_hist, proprio_hist_flat = policy._process_actor_obs(obs)
            H = proprio_hist.shape[1]
            beta = torch.sigmoid(policy.w_beta)
            z_init = z_acc_buffer[idx].to(device) if use_persistent else None

            # Baseline
            a_base, ref_n, ref_q, ref_zacc, ref_feat = _single_forward(
                policy, proprio_hist, scan_hist, proprio_hist_flat, H, beta,
                z_acc_init=z_init)

            # Perturb each point with fixed-norm noise
            refs = {"n_t": ref_n, "q_t": ref_q, "z_acc": ref_zacc, "feat": ref_feat}
            for point in points:
                noise = _fixed_norm_noise(refs[point], eps)
                kw = {f"perturb_{point.replace('.', '_')}": noise}
                # Map point name to kwarg name
                kwarg_map = {"n_t": "perturb_n", "q_t": "perturb_q",
                             "z_acc": "perturb_zacc", "feat": "perturb_feat"}
                kwargs = {kwarg_map[point]: noise}
                a_pert, *_ = _single_forward(
                    policy, proprio_hist, scan_hist, proprio_hist_flat, H, beta,
                    z_acc_init=z_init, **kwargs)
                delta = (a_pert - a_base).norm(dim=-1).mean().item()
                deltas[point].append(delta)

        results[eps] = {p: np.mean(deltas[p]) for p in points}

    return results


# ==========================================================================
# PCA Visualization + Orthogonality Metrics
# ==========================================================================
def collect_latents(policy, obs_buffer, z_acc_buffer=None):
    """Collect n_t, m_raw, m_commit, z_acc, alpha from forward passes."""
    policy.eval()
    device = next(policy.parameters()).device
    use_persistent = z_acc_buffer is not None

    all_n_t = []
    all_m_raw = []
    all_m_commit = []
    all_z_acc = []
    all_alpha = []

    for idx, obs in enumerate(obs_buffer):
        obs = obs.to(device)
        B = obs.shape[0]
        proprio_hist, scan_hist, proprio_hist_flat = policy._process_actor_obs(obs)
        H = proprio_hist.shape[1]
        beta = torch.sigmoid(policy.w_beta)

        if use_persistent:
            z_acc = z_acc_buffer[idx].to(device).clone()
        else:
            z_acc = torch.zeros(B, policy.z_acc_dim, device=device)
        m_commit = torch.zeros(B, policy.d_mov, device=device)

        for t in range(H):
            scan_t = scan_hist[:, t, :]
            z_t = policy.height_encoder(scan_t)
            proprio_t = proprio_hist[:, t, :]
            x_base = torch.cat([proprio_t, z_t], dim=-1)
            h_t = policy.fusion_mlp(x_base)

            n_t = policy.proj_null(h_t)
            m_raw = policy.proj_mov(h_t)
            q_t = policy.q_proj(n_t)

            if not use_persistent or t == H - 1:
                z_acc = (1.0 - beta) * z_acc + beta * q_t

            alpha_logit = policy.meta_gate_zacc(z_acc)
            alpha_t = torch.sigmoid(alpha_logit / policy.gate_temperature)

            m_auto = policy.mov_auto(m_commit)
            m_commit = (1.0 - alpha_t) * m_raw + alpha_t * m_auto

        all_n_t.append(n_t.detach().cpu().numpy())
        all_m_raw.append(m_raw.detach().cpu().numpy())
        all_m_commit.append(m_commit.detach().cpu().numpy())
        all_z_acc.append(z_acc.detach().cpu().numpy())
        all_alpha.append(alpha_t.detach().cpu().numpy().squeeze(-1))

    return {
        "n_t": np.concatenate(all_n_t, axis=0),
        "m_raw": np.concatenate(all_m_raw, axis=0),
        "m_commit": np.concatenate(all_m_commit, axis=0),
        "z_acc": np.concatenate(all_z_acc, axis=0),
        "alpha": np.concatenate(all_alpha, axis=0),
    }


def compute_orthogonality(latents, output_dir):
    """Rigorous orthogonality metrics between n_t and m_raw."""
    n_t = latents["n_t"]
    m_raw = latents["m_raw"]
    alpha = latents["alpha"]

    os.makedirs(output_dir, exist_ok=True)

    print("\n  --- Orthogonality Metrics ---")

    # 1. PCA subspace cosine similarity (existing)
    d_n, d_m = n_t.shape[1], m_raw.shape[1]
    pca_n = PCA(n_components=min(5, d_n)).fit(n_t)
    pca_m = PCA(n_components=min(5, d_m)).fit(m_raw)
    V_n = pca_n.components_
    V_m = pca_m.components_
    max_cols = max(V_n.shape[1], V_m.shape[1])
    V_n_pad = np.pad(V_n, ((0, 0), (0, max_cols - V_n.shape[1])))
    V_m_pad = np.pad(V_m, ((0, 0), (0, max_cols - V_m.shape[1])))
    cos_matrix = V_n_pad @ V_m_pad.T
    print(f"  1. PCA subspace cosine (top-5 PCs):")
    print(f"     Max |cos|: {np.abs(cos_matrix).max():.4f}")
    print(f"     Mean |cos|: {np.abs(cos_matrix).mean():.4f}")

    # 2. Linear Probe: can n_t predict m_raw? (R²)
    N = min(20000, len(n_t))
    idx = np.random.choice(len(n_t), N, replace=False)
    split = int(0.8 * N)

    reg_n2m = Ridge(alpha=1.0).fit(n_t[idx[:split]], m_raw[idx[:split]])
    r2_n2m = reg_n2m.score(n_t[idx[split:]], m_raw[idx[split:]])

    reg_m2n = Ridge(alpha=1.0).fit(m_raw[idx[:split]], n_t[idx[:split]])
    r2_m2n = reg_m2n.score(m_raw[idx[split:]], n_t[idx[split:]])

    print(f"  2. Linear Probe R² (lower = more independent):")
    print(f"     n_t → m_raw:  R² = {r2_n2m:.4f}")
    print(f"     m_raw → n_t:  R² = {r2_m2n:.4f}")

    # 3. CKA (Linear Centered Kernel Alignment)
    def _linear_cka(X, Y):
        """Linear CKA (Kornblith et al., 2019)"""
        n = X.shape[0]
        X = X - X.mean(axis=0)
        Y = Y - Y.mean(axis=0)
        hsic_xy = np.linalg.norm(X.T @ Y, 'fro') ** 2
        hsic_xx = np.linalg.norm(X.T @ X, 'fro') ** 2
        hsic_yy = np.linalg.norm(Y.T @ Y, 'fro') ** 2
        return hsic_xy / (np.sqrt(hsic_xx * hsic_yy) + 1e-10)

    cka = _linear_cka(n_t[idx], m_raw[idx])
    print(f"  3. Linear CKA (lower = more independent):")
    print(f"     CKA(n_t, m_raw) = {cka:.4f}")

    # 4. Functional test: does n_t predict alpha? does m_raw predict alpha?
    reg_n2a = Ridge(alpha=1.0).fit(n_t[idx[:split]], alpha[idx[:split]])
    r2_n2a = reg_n2a.score(n_t[idx[split:]], alpha[idx[split:]])

    reg_m2a = Ridge(alpha=1.0).fit(m_raw[idx[:split]], alpha[idx[:split]])
    r2_m2a = reg_m2a.score(m_raw[idx[split:]], alpha[idx[split:]])

    print(f"  4. Functional Probe — who predicts α?")
    print(f"     n_t → α:   R² = {r2_n2a:.4f}  (should be HIGH if n_t drives gate)")
    print(f"     m_raw → α: R² = {r2_m2a:.4f}  (should be LOW if m_raw is motor)")

    if r2_n2a > r2_m2a * 1.5:
        print(f"     ✅ n_t is {r2_n2a/max(r2_m2a,1e-6):.1f}x better at predicting α → evidence pathway confirmed")
    else:
        print(f"     ⚠️ n_t and m_raw predict α similarly — functional separation unclear")

    return {
        "pca_max_cos": float(np.abs(cos_matrix).max()),
        "pca_mean_cos": float(np.abs(cos_matrix).mean()),
        "r2_n2m": r2_n2m,
        "r2_m2n": r2_m2n,
        "cka": cka,
        "r2_n2a": r2_n2a,
        "r2_m2a": r2_m2a,
    }


def plot_pca(latents, output_dir):
    """PCA visualization of n_t and m_raw latent spaces."""
    n_t_data = latents["n_t"]
    m_raw_data = latents["m_raw"]
    alpha_data = latents["alpha"]
    os.makedirs(output_dir, exist_ok=True)

    d_n = n_t_data.shape[1]
    d_m = m_raw_data.shape[1]
    max_d = max(d_n, d_m)
    n_pad = np.pad(n_t_data, ((0, 0), (0, max_d - d_n))) if d_n < max_d else n_t_data
    m_pad = np.pad(m_raw_data, ((0, 0), (0, max_d - d_m))) if d_m < max_d else m_raw_data

    combined = np.concatenate([n_pad, m_pad], axis=0)

    pca = PCA(n_components=2)
    proj = pca.fit_transform(combined)
    N = len(n_t_data)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    ax.scatter(proj[:N, 0], proj[:N, 1], c="steelblue", alpha=0.3, s=5, label="n_t (null)")
    ax.scatter(proj[N:, 0], proj[N:, 1], c="tomato", alpha=0.3, s=5, label="m_raw (mov)")
    ax.set_title(f"Joint PCA: n_t vs m_raw\nExpl.Var: {pca.explained_variance_ratio_}")
    ax.legend(fontsize=9)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")

    pca_n = PCA(n_components=2)
    proj_n = pca_n.fit_transform(n_t_data)
    ax = axes[1]
    sc = ax.scatter(proj_n[:, 0], proj_n[:, 1], c=alpha_data, cmap="RdYlGn",
                    alpha=0.4, s=5, vmin=0, vmax=1)
    ax.set_title("n_t PCA, colored by α")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    plt.colorbar(sc, ax=ax, label="α")

    pca_m = PCA(n_components=2)
    proj_m = pca_m.fit_transform(m_raw_data)
    ax = axes[2]
    sc = ax.scatter(proj_m[:, 0], proj_m[:, 1], c=alpha_data, cmap="RdYlGn",
                    alpha=0.4, s=5, vmin=0, vmax=1)
    ax.set_title("m_raw PCA, colored by α")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    plt.colorbar(sc, ax=ax, label="α")

    plt.tight_layout()
    path = os.path.join(output_dir, "pca_latent_separation.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\n[SAVED] PCA plot → {path}")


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

    # ---- Collect observations + z_acc states ----
    print(f"\n[INFO] Collecting {args_cli.steps} steps of observations...")
    obs_buffer = []
    z_acc_buffer = []
    obs = env.get_observations()
    if version("rsl-rl-lib").startswith("2.3."):
        obs, _ = env.get_observations()

    is_persistent = getattr(policy, 'persistent_z_acc', False)
    print(f"  persistent_z_acc = {is_persistent}")

    with torch.inference_mode():
        for step in range(args_cli.steps):
            obs_buffer.append(obs.clone())
            if is_persistent and policy._z_acc_persistent is not None:
                z_acc_buffer.append(policy._z_acc_persistent.detach().clone())
            actions = policy.act_inference(obs)
            obs, _, dones, infos = env.step(actions)
            if hasattr(policy, 'reset_neuro_states') and dones.any():
                done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
                policy.reset_neuro_states(done_ids)

    print(f"  Collected {len(obs_buffer)} obs, {len(z_acc_buffer)} z_acc states")
    z_buf = z_acc_buffer if z_acc_buffer else None

    output_dir = os.path.abspath(args_cli.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # ================================================================
    # 1. PERTURBATION SENSITIVITY — 4-point chain
    # ================================================================
    print("\n" + "=" * 70)
    print("  PERTURBATION SENSITIVITY — CAUSAL CHAIN")
    print("  n_t → q_t → z_acc → feat(m_commit) → action")
    print("=" * 70)

    perturb_obs = obs_buffer[::5]
    perturb_zacc = z_buf[::5] if z_buf else None
    with torch.no_grad():
        results = perturbation_analysis(policy, perturb_obs,
                                        z_acc_buffer=perturb_zacc)

    # Print table
    points = ["n_t", "q_t", "z_acc", "feat"]
    print(f"\n  {'eps':>8}", end="")
    for p in points:
        print(f"  {f'||Δa||_{p}':>14}", end="")
    print()
    print(f"  {'-'*8}", end="")
    for _ in points:
        print(f"  {'-'*14}", end="")
    print()

    for eps in sorted(results.keys()):
        r = results[eps]
        print(f"  {eps:8.2f}", end="")
        for p in points:
            print(f"  {r[p]:14.6f}", end="")
        print()

    # Ratio table at eps=0.1
    r01 = results[0.1]
    print(f"\n  Ratios (relative to n_t) at eps=0.1:")
    for p in points:
        ratio = r01[p] / (r01["n_t"] + 1e-10)
        marker = "◀ evidence" if p in ("n_t", "q_t") else "◀ execution"
        print(f"    {p:>8}: {ratio:8.2f}x  {marker}")

    # ================================================================
    # 2. PCA VISUALIZATION
    # ================================================================
    print("\n" + "=" * 70)
    print("  PCA LATENT SPACE VISUALIZATION")
    print("=" * 70)

    with torch.no_grad():
        latents = collect_latents(policy, obs_buffer, z_acc_buffer=z_buf)

    print(f"  n_t: {latents['n_t'].shape}, m_raw: {latents['m_raw'].shape}")
    print(f"  alpha range: [{latents['alpha'].min():.4f}, {latents['alpha'].max():.4f}]")

    plot_pca(latents, output_dir)

    # ================================================================
    # 3. ORTHOGONALITY METRICS
    # ================================================================
    print("\n" + "=" * 70)
    print("  ORTHOGONALITY & FUNCTIONAL SEPARATION METRICS")
    print("=" * 70)

    orth_results = compute_orthogonality(latents, output_dir)

    # ================================================================
    # SUMMARY
    # ================================================================
    print("\n" + "=" * 70)
    print("  FULL CAUSAL SEPARATION SUMMARY")
    print("=" * 70)
    print(f"  Perturbation ratio (feat/n_t) @ eps=0.1: "
          f"{r01['feat']/(r01['n_t']+1e-10):.1f}x")
    print(f"  PCA cos (mean): {orth_results['pca_mean_cos']:.4f}")
    print(f"  Linear CKA:     {orth_results['cka']:.4f}")
    print(f"  R²(n_t→α):      {orth_results['r2_n2a']:.4f}")
    print(f"  R²(m_raw→α):    {orth_results['r2_m2a']:.4f}")
    print(f"  Outputs → {output_dir}/")
    print("=" * 70)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
