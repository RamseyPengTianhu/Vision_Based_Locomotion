# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""
Fixed-Terrain Difficulty Analysis: α(t), z_acc(t), commit_shift(t).

Fixes ONE terrain type (e.g. pyramid_stairs) and varies difficulty
from 0→1 using curriculum layout (deterministic row→difficulty mapping).
MDP curriculum is disabled so robots stay on their assigned level.

Validates 2024/2025 theory:
  - Easy (low difficulty) → high α sustained, fewer switches
  - Hard (high difficulty) → more reopening, larger commit_shift

Usage:
  python scripts/rsl_rl/terrain_timeseries.py --task Unitree-G1-29dof-Neuro-Teacher \\
    --checkpoint <CKPT> --terrain_type pyramid_stairs \\
    --num_envs 100 --steps 3000 --headless
"""

"""Launch Isaac Sim Simulator first."""
import argparse
from importlib.metadata import version

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Fixed-terrain difficulty analysis.")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=100)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--steps", type=int, default=3000)
parser.add_argument("--terrain_type", type=str, default="pyramid_stairs",
                    choices=["pyramid_stairs", "pyramid_stairs_inv", "boxes",
                             "random_rough", "hf_pyramid_slope", "hf_pyramid_slope_inv",
                             "big_step_up_down", "multi_gap", "stepping_grid"],
                    help="Which terrain type to test (single type, vary difficulty).")
parser.add_argument("--difficulty", type=float, default=0.5,
                    help="Terrain difficulty 0.0 (easiest) to 1.0 (hardest).")
parser.add_argument("--n_plot_episodes", type=int, default=6,
                    help="Number of example episodes to plot.")
parser.add_argument("--output_dir", type=str, default="logs/terrain_timeseries")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""
import gymnasium as gym
import os
import time
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg
import isaaclab.terrains as terrain_gen
import isaaclab.terrains.trimesh.mesh_terrains as mesh_terrains


# ================================================================
# Available terrain configs for --terrain_type
# ================================================================
TERRAIN_TYPE_CFGS = {
    "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
        proportion=1.0,
        step_height_range=(0.05, 0.23),
        step_width=0.3,
        platform_width=3.0,
        border_width=1.0,
        holes=False,
    ),
    "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
        proportion=1.0,
        step_height_range=(0.05, 0.23),
        step_width=0.3,
        platform_width=3.0,
        border_width=1.0,
        holes=False,
    ),
    "boxes": terrain_gen.MeshRandomGridTerrainCfg(
        proportion=1.0,
        grid_width=0.45,
        grid_height_range=(0.05, 0.2),
        platform_width=2.0,
    ),
    "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
        proportion=1.0,
        noise_range=(0.02, 0.10),
        noise_step=0.02,
        border_width=0.25,
    ),
    "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
        proportion=1.0,
        slope_range=(0.0, 0.4),
        platform_width=2.0,
        border_width=0.25,
    ),
    "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
        proportion=1.0,
        slope_range=(0.0, 0.4),
        platform_width=2.0,
        border_width=0.25,
    ),
    "big_step_up_down": terrain_gen.MeshBoxTerrainCfg(
        proportion=1.0,
        box_height_range=(0.05, 0.45),
        platform_width=1.5,
        double_box=True,
    ),
    "multi_gap": terrain_gen.MeshMultiGapTerrainCfg(
        proportion=1.0,
        num_gaps=4,
        spawn_safe_radius=1.2,
        function=mesh_terrains.multi_linear_gap_terrain_x,
    ),
    "stepping_grid": terrain_gen.MeshRandomGridTerrainCfg(
        proportion=1.0,
        grid_width=0.34,
        grid_height_range=(0.10, 0.28),
        platform_width=1.0,
        holes=False,
    ),
}


def get_difficulty_description(terrain_type: str, difficulty: float) -> str:
    """Return a human-readable description of what `difficulty` means for this terrain."""
    cfg = TERRAIN_TYPE_CFGS[terrain_type]
    if hasattr(cfg, 'step_height_range'):
        h = cfg.step_height_range[0] + difficulty * (cfg.step_height_range[1] - cfg.step_height_range[0])
        return f"step_height={h:.3f}m"
    elif hasattr(cfg, 'slope_range'):
        s = cfg.slope_range[0] + difficulty * (cfg.slope_range[1] - cfg.slope_range[0])
        return f"slope={s:.3f}"
    elif hasattr(cfg, 'box_height_range'):
        h = cfg.box_height_range[0] + difficulty * (cfg.box_height_range[1] - cfg.box_height_range[0])
        return f"box_height={h:.3f}m"
    elif hasattr(cfg, 'grid_height_range'):
        h = cfg.grid_height_range[0] + difficulty * (cfg.grid_height_range[1] - cfg.grid_height_range[0])
        return f"grid_height={h:.3f}m"
    elif hasattr(cfg, 'noise_range'):
        return f"noise_range={cfg.noise_range} (difficulty ignored)"
    else:
        return f"difficulty={difficulty:.2f}"


def get_terrain_info(env):
    """
    Extract per-env terrain_level and terrain_type from the environment.

    Returns:
        terrain_levels: [num_envs] int tensor — difficulty row (0 = easiest)
        terrain_types: [num_envs] int tensor — sub-terrain column index
    """
    terrain = env.unwrapped.scene.terrain
    terrain_levels = terrain.terrain_levels.cpu().numpy()  # [num_envs]
    terrain_types = terrain.terrain_types.cpu().numpy()    # [num_envs] column index
    return terrain_levels, terrain_types


# Terrain types that should be paired (up + down treated as one type)
_PAIRED_TERRAINS = {
    "pyramid_stairs": ["pyramid_stairs", "pyramid_stairs_inv"],
    "pyramid_stairs_inv": ["pyramid_stairs", "pyramid_stairs_inv"],
    "hf_pyramid_slope": ["hf_pyramid_slope", "hf_pyramid_slope_inv"],
    "hf_pyramid_slope_inv": ["hf_pyramid_slope", "hf_pyramid_slope_inv"],
}


def _build_sub_terrains(terrain_type: str) -> dict:
    """Build sub_terrains dict. Pairs up/down variants with 50/50 proportion."""
    if terrain_type in _PAIRED_TERRAINS:
        names = _PAIRED_TERRAINS[terrain_type]
        n = len(names)
        return {name: TERRAIN_TYPE_CFGS[name].replace(proportion=1.0 / n) for name in names}
    return {terrain_type: TERRAIN_TYPE_CFGS[terrain_type]}

def main():
    terrain_type = args_cli.terrain_type
    difficulty = max(0.0, min(1.0, args_cli.difficulty))

    desc = get_difficulty_description(terrain_type, difficulty)
    print(f"\n{'='*70}")
    print(f"  FIXED-TERRAIN DIFFICULTY ANALYSIS")
    print(f"  Terrain type : {terrain_type}")
    print(f"  Difficulty   : {difficulty:.2f} → {desc}")
    print(f"{'='*70}")

    # Validate terrain type
    if terrain_type not in TERRAIN_TYPE_CFGS:
        raise ValueError(f"Unknown terrain type: {terrain_type}. Available: {list(TERRAIN_TYPE_CFGS.keys())}")

    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="play_env_cfg_entry_point",
    )

    # --- CRITICAL: Configure terrain for controlled difficulty experiment ---
    # 1. Disable MDP curriculum → robots stay on their assigned level
    if hasattr(env_cfg, 'curriculum'):
        env_cfg.curriculum = None
    print("[INFO] MDP curriculum DISABLED.")

    # 2. Generate SINGLE ROW at the exact target difficulty
    #    num_rows=1 → all robots must be on this one row → no position/difficulty coupling
    #    difficulty_range=(d, d) → that single row gets exactly difficulty=d
    if hasattr(env_cfg, 'scene') and hasattr(env_cfg.scene, 'terrain'):
        tcfg = env_cfg.scene.terrain
        tcfg.max_init_terrain_level = None  # uniform across all rows (all same difficulty)

        from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
        tcfg.terrain_generator = TerrainGeneratorCfg(
            size=(16.0, 16.0),
            border_width=20.0,
            num_rows=8,       # 8×8 grid, all rows same difficulty
            num_cols=8,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            use_cache=False,
            curriculum=True,
            difficulty_range=(difficulty, difficulty),  # ★ Exact target difficulty
            sub_terrains=_build_sub_terrains(terrain_type),
        )
    print(f"[INFO] Terrain: num_rows=8, num_cols=8, difficulty=({difficulty}, {difficulty})")
    print(f"[INFO] All {args_cli.num_envs} robots will be on the SAME difficulty: {desc}")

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

    num_envs = env.unwrapped.num_envs

    # Get terrain info from the environment
    terrain_levels, terrain_types = get_terrain_info(env)

    print(f"\n[INFO] Terrain assignment:")
    print(f"  Level range: {terrain_levels.min()} - {terrain_levels.max()} (should be all 0 with num_rows=1)")
    print(f"  Level distribution: {dict(zip(*np.unique(terrain_levels, return_counts=True)))}")

    # ================================================================
    # Collect time-series data
    # ================================================================
    print(f"\n[INFO] Recording {args_cli.steps} steps across {num_envs} envs...")

    ep_data = [defaultdict(list) for _ in range(num_envs)]
    all_episodes = []  # includes BOTH falls and completions

    obs = env.get_observations()
    if version("rsl-rl-lib").startswith("2.3."):
        obs, _ = env.get_observations()

    with torch.inference_mode():
        for step in range(args_cli.steps):
            actions = policy.act_inference(obs)

            alpha = getattr(policy, 'last_alpha', None)
            z_acc_norm = None
            commit_shift = None

            if policy._z_acc_persistent is not None:
                z_acc_norm = policy._z_acc_persistent.norm(dim=-1).cpu().numpy()

            if (hasattr(policy, 'last_m_t') and policy.last_m_t is not None
                    and hasattr(policy, 'last_m_raw') and policy.last_m_raw is not None):
                commit_shift = (policy.last_m_t - policy.last_m_raw).norm(dim=-1).cpu().numpy()

            alpha_np = alpha.detach().cpu().numpy().flatten() if alpha is not None else np.zeros(num_envs)

            for i in range(num_envs):
                ep_data[i]["alpha"].append(float(alpha_np[i]))
                ep_data[i]["z_acc_norm"].append(float(z_acc_norm[i]) if z_acc_norm is not None else 0.0)
                ep_data[i]["commit_shift"].append(float(commit_shift[i]) if commit_shift is not None else 0.0)

            obs, _, dones, infos = env.step(actions)

            if dones.any():
                done_ids = dones.nonzero(as_tuple=False).squeeze(-1).cpu().tolist()
                if isinstance(done_ids, int):
                    done_ids = [done_ids]
                time_outs = infos.get("time_outs", None)

                terrain_levels_new = env.unwrapped.scene.terrain.terrain_levels.cpu().numpy()
                terrain_types_new = env.unwrapped.scene.terrain.terrain_types.cpu().numpy()

                for i in done_ids:
                    if len(ep_data[i]["alpha"]) >= 10:
                        if time_outs is not None and time_outs[i].item():
                            term_type = "timeout"
                        else:
                            term_type = "fall"

                        all_episodes.append({
                            "env_id": i,
                            "termination_type": term_type,
                            "terrain_level": int(terrain_levels[i]),
                            "alpha": np.array(ep_data[i]["alpha"]),
                            "z_acc_norm": np.array(ep_data[i]["z_acc_norm"]),
                            "commit_shift": np.array(ep_data[i]["commit_shift"]),
                        })
                    ep_data[i] = defaultdict(list)

                for i in done_ids:
                    terrain_levels[i] = terrain_levels_new[i]
                    terrain_types[i] = terrain_types_new[i]

                if hasattr(policy, 'reset_neuro_states'):
                    done_tensor = dones.nonzero(as_tuple=False).squeeze(-1)
                    policy.reset_neuro_states(done_tensor)

    # Also save still-running episodes (truncated at end of sim)
    for i in range(num_envs):
        if len(ep_data[i]["alpha"]) >= 10:
            all_episodes.append({
                "env_id": i,
                "termination_type": "truncated_alive",
                "terrain_level": int(terrain_levels[i]),
                "alpha": np.array(ep_data[i]["alpha"]),
                "z_acc_norm": np.array(ep_data[i]["z_acc_norm"]),
                "commit_shift": np.array(ep_data[i]["commit_shift"]),
            })

    n_falls = sum(1 for e in all_episodes if e["termination_type"] == "fall")
    n_timeout = sum(1 for e in all_episodes if e["termination_type"] == "timeout")
    n_trunc = sum(1 for e in all_episodes if e["termination_type"] == "truncated_alive")
    print(f"  Total episodes: {len(all_episodes)} (fall={n_falls}, timeout={n_timeout}, truncated={n_trunc})")

    if not all_episodes:
        print("  No episodes recorded. Try more steps.")
        env.close()
        return

    output_dir = os.path.abspath(os.path.join(args_cli.output_dir, terrain_type))
    os.makedirs(output_dir, exist_ok=True)

    # ================================================================
    # Compute per-episode stats (time-normalized)
    # ================================================================
    ep_stats = []
    for ep in all_episodes:
        alphas = ep["alpha"]
        ep_len = len(alphas)
        committed = alphas > 0.5
        switches = int(np.sum(np.abs(np.diff(committed.astype(int)))))

        # Time-normalized switch rate (per 1000 steps)
        switch_rate = switches / ep_len * 1000

        # High-α occupancy: fraction of time spent committed
        high_alpha_occ = float(committed.mean())

        # Mean uninterrupted high-α bout length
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
        mean_bout = float(np.mean(runs)) if runs else 0.0

        ep_stats.append({
            "terrain_level": ep["terrain_level"],
            "mean_alpha": float(alphas.mean()),
            "alpha_std": float(alphas.std()),
            "switch_rate": switch_rate,
            "high_alpha_occ": high_alpha_occ,
            "mean_bout": mean_bout,
            "mean_commit_shift": float(ep["commit_shift"].mean()),
            "mean_z_acc_norm": float(ep["z_acc_norm"].mean()),
            "ep_len": ep_len,
            "termination_type": ep["termination_type"],
            "is_fall": ep["termination_type"] == "fall",
        })

    # ================================================================
    # Analysis: Commitment dynamics at fixed difficulty
    # ================================================================
    print("\n" + "=" * 70)
    print(f"  COMMITMENT STATS — {terrain_type} @ difficulty={difficulty:.2f} ({desc})")
    print("=" * 70)

    ne = len(ep_stats)
    header = (f"  {'N':>4} {'α':>7} {'sw/1k':>7} "
              f"{'α_occ':>7} {'bout':>7} {'shift':>7} {'len':>6} {'fall%':>7}")
    print(header)
    print("  " + "-" * 63)
    print(f"  {ne:>4} "
          f"{np.mean([e['mean_alpha'] for e in ep_stats]):>7.4f} "
          f"{np.mean([e['switch_rate'] for e in ep_stats]):>7.2f} "
          f"{np.mean([e['high_alpha_occ'] for e in ep_stats]):>7.3f} "
          f"{np.mean([e['mean_bout'] for e in ep_stats]):>7.0f} "
          f"{np.mean([e['mean_commit_shift'] for e in ep_stats]):>7.2f} "
          f"{np.mean([e['ep_len'] for e in ep_stats]):>6.0f} "
          f"{sum(1 for e in ep_stats if e['is_fall']) / ne * 100:>6.1f}%")

    # Print individual metric distributions
    print(f"\n  Summary (n={ne} episodes):")
    print(f"    α mean ± std: {np.mean([e['mean_alpha'] for e in ep_stats]):.4f} ± {np.std([e['mean_alpha'] for e in ep_stats]):.4f}")
    print(f"    switch_rate:  {np.mean([e['switch_rate'] for e in ep_stats]):.2f} ± {np.std([e['switch_rate'] for e in ep_stats]):.2f} /1k steps")
    print(f"    α occupancy:  {np.mean([e['high_alpha_occ'] for e in ep_stats]):.3f} ± {np.std([e['high_alpha_occ'] for e in ep_stats]):.3f}")
    print(f"    bout length:  {np.mean([e['mean_bout'] for e in ep_stats]):.1f} ± {np.std([e['mean_bout'] for e in ep_stats]):.1f}")
    print(f"    commit_shift: {np.mean([e['mean_commit_shift'] for e in ep_stats]):.4f} ± {np.std([e['mean_commit_shift'] for e in ep_stats]):.4f}")
    print(f"    ep_len:       {np.mean([e['ep_len'] for e in ep_stats]):.0f} ± {np.std([e['ep_len'] for e in ep_stats]):.0f}")
    print(f"    fall rate:    {sum(1 for e in ep_stats if e['is_fall']) / ne * 100:.1f}%")

    # Save summary to CSV for cross-difficulty aggregation
    import csv
    csv_path = os.path.join(output_dir, f"summary_{terrain_type}_d{difficulty:.2f}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["terrain_type", "difficulty", "n_episodes",
                         "mean_alpha", "std_alpha", "switch_rate", "std_switch_rate",
                         "alpha_occ", "std_alpha_occ", "mean_bout", "std_bout",
                         "commit_shift", "std_commit_shift", "mean_ep_len", "std_ep_len",
                         "fall_rate_pct", "physical_param"])
        writer.writerow([
            terrain_type, f"{difficulty:.2f}", ne,
            f"{np.mean([e['mean_alpha'] for e in ep_stats]):.4f}",
            f"{np.std([e['mean_alpha'] for e in ep_stats]):.4f}",
            f"{np.mean([e['switch_rate'] for e in ep_stats]):.2f}",
            f"{np.std([e['switch_rate'] for e in ep_stats]):.2f}",
            f"{np.mean([e['high_alpha_occ'] for e in ep_stats]):.4f}",
            f"{np.std([e['high_alpha_occ'] for e in ep_stats]):.4f}",
            f"{np.mean([e['mean_bout'] for e in ep_stats]):.1f}",
            f"{np.std([e['mean_bout'] for e in ep_stats]):.1f}",
            f"{np.mean([e['mean_commit_shift'] for e in ep_stats]):.4f}",
            f"{np.std([e['mean_commit_shift'] for e in ep_stats]):.4f}",
            f"{np.mean([e['ep_len'] for e in ep_stats]):.0f}",
            f"{np.std([e['ep_len'] for e in ep_stats]):.0f}",
            f"{sum(1 for e in ep_stats if e['is_fall']) / ne * 100:.1f}",
            desc,
        ])
    print(f"\n[SAVED] Summary CSV → {csv_path}")

    # ================================================================
    # Plots
    # ================================================================

    # Plot 1: Example episode time-series — pick diverse difficulty levels
    n_plot = min(args_cli.n_plot_episodes, len(all_episodes))
    # Pick one episode from each difficulty level (spread across levels)
    plot_episodes = []
    seen_levels = set()
    # Sort episodes so we get a spread across levels
    episodes_by_level = defaultdict(list)
    for ep in all_episodes:
        episodes_by_level[ep["terrain_level"]].append(ep)
    for level in sorted(episodes_by_level.keys()):
        if len(plot_episodes) >= n_plot:
            break
        eps = episodes_by_level[level]
        if eps and level not in seen_levels:
            plot_episodes.append(eps[0])
            seen_levels.add(level)
    # Fill remaining slots if needed
    for ep in all_episodes:
        if len(plot_episodes) >= n_plot:
            break
        if ep not in plot_episodes:
            plot_episodes.append(ep)

    fig, axes = plt.subplots(len(plot_episodes), 1, figsize=(14, 3 * len(plot_episodes)),
                              sharex=False)
    if len(plot_episodes) == 1:
        axes = [axes]

    for ax_idx, ep in enumerate(plot_episodes):
        ax = axes[ax_idx]
        t = np.arange(len(ep["alpha"]))

        ax.plot(t, ep["alpha"], color="#FF6B6B", linewidth=1.2, label="α")
        ax.fill_between(t, 0, ep["alpha"], alpha=0.15, color="#FF6B6B")

        # z_acc_norm on secondary axis (normalized for visibility)
        ax2 = ax.twinx()
        z_norm = ep["z_acc_norm"]
        z_normalized = z_norm / (z_norm.max() + 1e-6)
        ax2.plot(t, z_normalized, color="#4ECDC4", linewidth=0.8, alpha=0.6, label="z_acc (norm)")
        ax2.set_ylabel("z_acc (norm)", color="#4ECDC4", fontsize=9)
        ax2.set_ylim(-0.05, 1.15)

        ax.set_ylabel("α", fontsize=9)
        ax.set_ylim(-0.05, 1.15)
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.3, linewidth=0.8)
        ax.set_title(f"difficulty={difficulty:.2f} ({desc}) | "
                     f"len={len(ep['alpha'])} | {ep['termination_type']}",
                     fontsize=10, fontweight="bold")

        if ax_idx == 0:
            lines1, labels1 = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=8)
        if ax_idx == len(plot_episodes) - 1:
            ax.set_xlabel("Timestep")

    plt.suptitle(f"α(t) Time-Series — {terrain_type} @ difficulty={difficulty:.2f}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    ts_path = os.path.join(output_dir, f"alpha_timeseries_{terrain_type}_d{difficulty:.2f}.png")
    plt.savefig(ts_path, dpi=150)
    plt.close()
    print(f"\n[SAVED] Time-series → {ts_path}")

    # Plot 2: Distribution histograms of key metrics
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    metrics = [
        ("mean_alpha", "Mean α"),
        ("switch_rate", "Switches /1k steps"),
        ("high_alpha_occ", "High-α occupancy"),
        ("mean_bout", "Mean bout length"),
        ("mean_commit_shift", "||m_commit - m_raw||"),
        ("mean_z_acc_norm", "Mean ||z_acc||"),
    ]
    for ax_idx, (metric, ylabel) in enumerate(metrics):
        vals = [e[metric] for e in ep_stats]
        ax = axes[ax_idx]
        ax.hist(vals, bins=20, color="#FF6B6B", alpha=0.7, edgecolor="white")
        ax.axvline(np.mean(vals), color='black', linestyle='--', linewidth=1.5,
                   label=f'mean={np.mean(vals):.3f}')
        ax.set_xlabel(ylabel)
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle(f"Metric Distributions — {terrain_type} @ difficulty={difficulty:.2f}",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    hist_path = os.path.join(output_dir, f"distributions_{terrain_type}_d{difficulty:.2f}.png")
    plt.savefig(hist_path, dpi=150)
    plt.close()
    print(f"[SAVED] Distributions → {hist_path}")

    print(f"\n  All outputs → {output_dir}/")
    print("=" * 70)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
