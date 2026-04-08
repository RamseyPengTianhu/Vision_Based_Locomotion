#!/usr/bin/env python3
"""
Terrain × Noise Fall-Rate Comparison: Neuro Stage 5 vs Teacher Baseline
========================================================================

For each terrain difficulty, runs both models under 3 conditions:
  1. Clean (no noise)
  2. Persistent scan noise (std=0.5)
  3. Scan dropout (p=0.3)

Reports: fall_rate, mean_episode_length, mean_reward per (model × difficulty × condition).

Usage:
  python scripts/rsl_rl/eval_terrain_fallrate.py --headless --device cuda:1 \
    --neuro_ckpt  <path_to_neuro_stage5.pt>       \
    --teacher_ckpt <path_to_teacher_baseline.pt>   \
    --terrain_type pyramid_stairs --num_envs 100 --steps 3000
"""

import argparse
from importlib.metadata import version
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Terrain fall-rate comparison")
parser.add_argument("--neuro_ckpt", type=str, required=True)
parser.add_argument("--teacher_ckpt", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=100)
parser.add_argument("--steps", type=int, default=3000)
parser.add_argument("--terrain_type", type=str, default="pyramid_stairs",
                    choices=["pyramid_stairs", "boxes", "hf_pyramid_slope"])
parser.add_argument("--difficulties", type=str, default="0.0,0.3,0.5,0.7,1.0",
                    help="Comma-separated difficulty levels")
parser.add_argument("--noise_std", type=float, default=0.5,
                    help="Persistent scan noise std for noisy condition")
parser.add_argument("--dropout_prob", type=float, default=0.3,
                    help="Scan dropout probability")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import os
import torch
import json
import csv
from datetime import datetime
from collections import defaultdict

from rsl_rl.runners import OnPolicyRunner
import isaaclab_tasks  # noqa: F401
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg
from unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg import NeuroPPORunnerCfg
import isaaclab.terrains as terrain_gen
import isaaclab.terrains.trimesh.mesh_terrains as mesh_terrains

# Constants
SINGLE_STEP_DIM = 286
PROPRIO_DIM = 99
SCAN_DIM = 187
HISTORY_LEN = 5

# Terrain configs
TERRAIN_TYPE_CFGS = {
    "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
        proportion=0.5, step_height_range=(0.05, 0.23),
        step_width=0.3, platform_width=3.0, border_width=1.0, holes=False),
    "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
        proportion=0.5, step_height_range=(0.05, 0.23),
        step_width=0.3, platform_width=3.0, border_width=1.0, holes=False),
    "boxes": terrain_gen.MeshRandomGridTerrainCfg(
        proportion=1.0, grid_width=0.45, grid_height_range=(0.05, 0.2),
        platform_width=2.0),
    "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
        proportion=0.5, slope_range=(0.0, 0.4),
        platform_width=2.0, border_width=0.25),
    "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
        proportion=0.5, slope_range=(0.0, 0.4),
        platform_width=2.0, border_width=0.25),
}

_PAIRED_TERRAINS = {
    "pyramid_stairs": ["pyramid_stairs", "pyramid_stairs_inv"],
    "hf_pyramid_slope": ["hf_pyramid_slope", "hf_pyramid_slope_inv"],
}


def _build_sub_terrains(terrain_type):
    if terrain_type in _PAIRED_TERRAINS:
        names = _PAIRED_TERRAINS[terrain_type]
        n = len(names)
        return {name: TERRAIN_TYPE_CFGS[name].replace(proportion=1.0 / n) for name in names}
    return {terrain_type: TERRAIN_TYPE_CFGS[terrain_type]}


def inject_scan_noise(obs, noise_std):
    obs_noisy = obs.clone()
    for frame in range(HISTORY_LEN):
        scan_start = frame * SINGLE_STEP_DIM + PROPRIO_DIM
        scan_end = scan_start + SCAN_DIM
        obs_noisy[:, scan_start:scan_end] += torch.randn_like(
            obs_noisy[:, scan_start:scan_end]) * noise_std
    return obs_noisy


def inject_scan_dropout(obs, dropout_prob):
    obs_dropped = obs.clone()
    for frame in range(HISTORY_LEN):
        scan_start = frame * SINGLE_STEP_DIM + PROPRIO_DIM
        scan_end = scan_start + SCAN_DIM
        mask = (torch.rand(obs.shape[0], SCAN_DIM, device=obs.device) > dropout_prob).float()
        obs_dropped[:, scan_start:scan_end] *= mask
    return obs_dropped


class PersistentZAccWrapper:
    """Wraps a Neuro policy_fn to manage persistent z_acc state during eval."""
    def __init__(self, policy_fn, policy_nn, num_envs, device):
        self.policy_fn = policy_fn
        self.policy_nn = policy_nn
        self.device = device
        self.z_acc_dim = getattr(policy_nn, 'z_acc_dim', 64)
        self.z_acc_state = torch.zeros(num_envs, self.z_acc_dim, device=device)
        self._is_neuro = hasattr(policy_nn, 'persistent_z_acc') and policy_nn.persistent_z_acc

    def reset_zacc(self, env_ids=None):
        if env_ids is None:
            self.z_acc_state.zero_()
        else:
            self.z_acc_state[env_ids] = 0.0

    def __call__(self, obs):
        if self._is_neuro:
            self.policy_nn._z_acc_persistent = self.z_acc_state.clone()
            self.policy_nn._in_rollout = True
        actions = self.policy_fn(obs)
        if self._is_neuro and hasattr(self.policy_nn, 'last_z_acc'):
            self.z_acc_state = self.policy_nn.last_z_acc.detach()
        return actions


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


def run_eval(policy_fn, env, num_steps, noise_mode, noise_std, dropout_prob, device):
    """Run one evaluation and return fall_rate, mean_ep_len, mean_reward."""
    obs = get_obs(env)
    num_envs = obs.shape[0]

    ep_lengths = []
    ep_rewards = []
    ep_outcomes = []  # "fall" or "timeout"
    cur_ep_len = torch.zeros(num_envs, device=device)
    cur_ep_reward = torch.zeros(num_envs, device=device)

    with torch.no_grad():
        for step in range(num_steps):
            # Apply noise
            if noise_mode == "noise":
                obs_input = inject_scan_noise(obs, noise_std)
            elif noise_mode == "dropout":
                obs_input = inject_scan_dropout(obs, dropout_prob)
            else:
                obs_input = obs

            actions = policy_fn(obs_input)
            obs, rewards, dones, infos = env.step(actions)

            cur_ep_len += 1
            cur_ep_reward += rewards.squeeze(-1) if rewards.dim() > 1 else rewards

            if dones.any():
                done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
                time_outs = infos.get("time_outs", None)

                for idx in done_ids.cpu().tolist():
                    is_timeout = time_outs is not None and time_outs[idx].item()
                    ep_lengths.append(cur_ep_len[idx].item())
                    ep_rewards.append(cur_ep_reward[idx].item())
                    ep_outcomes.append("timeout" if is_timeout else "fall")
                    cur_ep_len[idx] = 0
                    cur_ep_reward[idx] = 0.0

                # Reset z_acc for done envs
                if hasattr(policy_fn, 'reset_zacc'):
                    policy_fn.reset_zacc(done_ids)

    n_episodes = len(ep_outcomes)
    if n_episodes == 0:
        return {"fall_rate": 0.0, "mean_ep_len": num_steps, "mean_reward": 0.0,
                "n_episodes": 0, "n_falls": 0}

    n_falls = sum(1 for o in ep_outcomes if o == "fall")
    return {
        "fall_rate": n_falls / n_episodes * 100,
        "mean_ep_len": float(np.mean(ep_lengths)),
        "mean_reward": float(np.mean(ep_rewards)),
        "n_episodes": n_episodes,
        "n_falls": n_falls,
    }


def create_env(terrain_type, difficulty, device, num_envs):
    env_cfg = parse_env_cfg(
        "Unitree-G1-29dof-Neuro-Teacher",
        device=device, num_envs=num_envs,
        use_fabric=True,
        entry_point_key="play_env_cfg_entry_point",
    )
    # Disable curriculum
    if hasattr(env_cfg, 'curriculum'):
        env_cfg.curriculum = None

    # Fixed terrain at target difficulty
    if hasattr(env_cfg, 'scene') and hasattr(env_cfg.scene, 'terrain'):
        tcfg = env_cfg.scene.terrain
        tcfg.max_init_terrain_level = None
        from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
        tcfg.terrain_generator = TerrainGeneratorCfg(
            size=(16.0, 16.0), border_width=20.0,
            num_rows=8, num_cols=8,
            horizontal_scale=0.1, vertical_scale=0.005,
            slope_threshold=0.75, use_cache=False, curriculum=True,
            difficulty_range=(difficulty, difficulty),
            sub_terrains=_build_sub_terrains(terrain_type),
        )

    env = gym.make("Unitree-G1-29dof-Neuro-Teacher", cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)
    return env


def main():
    device = getattr(args, 'device', 'cuda:0')
    difficulties = [float(d) for d in args.difficulties.split(",")]
    terrain_type = args.terrain_type
    conditions = [
        ("clean", "No noise"),
        ("noise", f"Scan noise (std={args.noise_std})"),
        ("dropout", f"Scan dropout (p={args.dropout_prob})"),
    ]

    print(f"\n{'='*70}")
    print(f"  TERRAIN FALL-RATE COMPARISON: Neuro Stage 5 vs Teacher Baseline")
    print(f"  Terrain: {terrain_type}")
    print(f"  Difficulties: {difficulties}")
    print(f"  Conditions: {[c[1] for c in conditions]}")
    print(f"  Steps per eval: {args.steps}")
    print(f"{'='*70}\n")

    all_results = {}

    for diff in difficulties:
        print(f"\n{'='*60}")
        print(f"  Difficulty: {diff:.1f}")
        print(f"{'='*60}")

        # Create env for this difficulty
        env = create_env(terrain_type, diff, device, args.num_envs)

        neuro_cfg = NeuroPPORunnerCfg()
        from unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg import G1RoughPPORunnerCfg
        teacher_cfg = G1RoughPPORunnerCfg()

        for model_name, ckpt, cfg in [
            ("Neuro_Stage5", args.neuro_ckpt, neuro_cfg),
            ("Teacher_Baseline", args.teacher_ckpt, teacher_cfg),
        ]:
            raw_policy_fn, policy_nn = load_policy(env, ckpt, cfg, device)

            if model_name.startswith("Neuro"):
                policy_fn = PersistentZAccWrapper(
                    raw_policy_fn, policy_nn, args.num_envs, device)
            else:
                policy_fn = raw_policy_fn

            for cond_key, cond_desc in conditions:
                env.reset()
                if hasattr(policy_fn, 'reset_zacc'):
                    policy_fn.reset_zacc()

                print(f"  [{model_name}] d={diff:.1f} | {cond_desc}...", end=" ", flush=True)
                result = run_eval(
                    policy_fn, env, args.steps,
                    noise_mode=cond_key,
                    noise_std=args.noise_std,
                    dropout_prob=args.dropout_prob,
                    device=device,
                )
                key = f"{model_name}|d={diff:.1f}|{cond_key}"
                all_results[key] = result
                print(f"fall={result['fall_rate']:.1f}% | "
                      f"ep_len={result['mean_ep_len']:.0f} | "
                      f"n_ep={result['n_episodes']}")

        env.close()

    # ── Print Summary Table ──
    print(f"\n\n{'='*90}")
    print(f"  SUMMARY: {terrain_type} — Fall Rate (%)")
    print(f"{'='*90}")
    print(f"  {'Difficulty':<12} {'Condition':<22} {'Neuro':>10} {'Baseline':>10} {'Δ':>10}")
    print(f"  {'-'*74}")

    for diff in difficulties:
        for cond_key, cond_desc in conditions:
            nk = f"Neuro_Stage5|d={diff:.1f}|{cond_key}"
            tk = f"Teacher_Baseline|d={diff:.1f}|{cond_key}"
            n_fall = all_results.get(nk, {}).get("fall_rate", -1)
            t_fall = all_results.get(tk, {}).get("fall_rate", -1)
            delta = n_fall - t_fall
            marker = "✓" if delta < 0 else ""
            print(f"  {diff:<12.1f} {cond_desc:<22} {n_fall:>9.1f}% {t_fall:>9.1f}% "
                  f"{delta:>+9.1f}pp {marker}")

    print(f"\n{'='*90}")
    print(f"  SUMMARY: {terrain_type} — Mean Episode Length")
    print(f"{'='*90}")
    print(f"  {'Difficulty':<12} {'Condition':<22} {'Neuro':>10} {'Baseline':>10} {'Δ%':>10}")
    print(f"  {'-'*74}")

    for diff in difficulties:
        for cond_key, cond_desc in conditions:
            nk = f"Neuro_Stage5|d={diff:.1f}|{cond_key}"
            tk = f"Teacher_Baseline|d={diff:.1f}|{cond_key}"
            n_len = all_results.get(nk, {}).get("mean_ep_len", 0)
            t_len = all_results.get(tk, {}).get("mean_ep_len", 0)
            delta_pct = ((n_len - t_len) / max(t_len, 1)) * 100
            marker = "✓" if delta_pct > 0 else ""
            print(f"  {diff:<12.1f} {cond_desc:<22} {n_len:>10.0f} {t_len:>10.0f} "
                  f"{delta_pct:>+9.1f}% {marker}")

    # Save results
    out_dir = f"logs/rsl_rl/neuro_teacher/eval_terrain_fallrate"
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = os.path.join(out_dir, f"fallrate_{terrain_type}_{ts}.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Results saved to: {json_path}")

    csv_path = os.path.join(out_dir, f"fallrate_{terrain_type}_{ts}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["terrain", "difficulty", "condition", "model",
                         "fall_rate", "mean_ep_len", "mean_reward", "n_episodes", "n_falls"])
        for key, result in all_results.items():
            parts = key.split("|")
            model = parts[0]
            diff = parts[1].replace("d=", "")
            cond = parts[2]
            writer.writerow([terrain_type, diff, cond, model,
                             result["fall_rate"], result["mean_ep_len"],
                             result["mean_reward"], result["n_episodes"], result["n_falls"]])
    print(f"  CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()
    simulation_app.close()
