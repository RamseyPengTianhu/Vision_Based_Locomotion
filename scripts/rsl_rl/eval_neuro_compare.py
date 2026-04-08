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
parser.add_argument("--neuro_ckpt", type=str, default=None,
                    help="Single Neuro checkpoint (legacy). Use --neuro_ckpts for multi-stage.")
parser.add_argument("--neuro_ckpts", type=str, default=None,
                    help="Multiple Neuro checkpoints: 'Stage3:path1,Stage4:path2,Stage5:path3'")
parser.add_argument("--teacher_ckpt", type=str, required=True, help="Path to Teacher baseline checkpoint")
parser.add_argument("--num_envs", type=int, default=50)
parser.add_argument("--eval_steps", type=int, default=500, help="Steps per evaluation phase")
parser.add_argument("--noise_scale", type=float, default=5.0, help="Noise spike multiplier for Challenge 2")
parser.add_argument("--persistent_noise_std", type=float, default=0.5, help="Persistent scan noise std")
parser.add_argument("--dropout_prob", type=float, default=0.3, help="Scan dropout probability per frame")
parser.add_argument("--cmd_step_vx", type=float, default=1.0, help="Sudden vx command for Challenge 5")
parser.add_argument("--fixed_vx", type=float, default=1.0, help="Fixed forward velocity for all challenges")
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

# Constants — obs layout is BY TERM (flatten_history_dim=True)
# [base_lin_vel(15) | base_ang_vel(15) | proj_gravity(15) | vel_cmd(15) |
#  joint_pos(145) | joint_vel(145) | last_action(145) | height_scan(935)]
HISTORY_LEN = 5
PER_FRAME = 3       # each of lin_vel/ang_vel/gravity/cmd has 3 values per frame
JOINT_DIM = 29      # joints per frame

# Term offsets in the flattened obs
OFF_LIN_VEL = 0                          # base_lin_vel: 0..14
OFF_ANG_VEL = 15                         # base_ang_vel: 15..29
OFF_GRAVITY = 30                         # projected_gravity: 30..44
OFF_CMD = 45                             # velocity_commands: 45..59
OFF_JOINT_POS = 60                       # joint_pos_rel: 60..204
OFF_JOINT_VEL = 205                      # joint_vel_rel: 205..349
OFF_LAST_ACT = 350                       # last_action: 350..494
OFF_SCAN = 495                           # height_scan: 495..1429

# Convenience: latest frame indices (frame 4 = newest)
LATEST_VX = OFF_LIN_VEL + 4 * PER_FRAME  # index 12 = base_lin_vel_x of latest frame
LATEST_CMD_VX = OFF_CMD + 4 * PER_FRAME  # index 57 = cmd_vx of latest frame
SCAN_PER_FRAME = 187

# Legacy (for scan noise injection — still uses per-frame within scan block)
SINGLE_STEP_DIM = 286   # only used by model, not for obs reading
PROPRIO_DIM = 99
SCAN_DIM = 187


# ─────────────────────────────────────────────────────
# Helper: Load a policy
# ─────────────────────────────────────────────────────
def load_policy(env, ckpt_path, agent_cfg, device):
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
    try:
        runner.load(ckpt_path)
    except (ValueError, RuntimeError):
        # Cross-stage: optimizer state mismatch (e.g., missing w_temp in Stage 3)
        print(f"  [WARN] Optimizer mismatch, falling back to weight-only loading")
        loaded = torch.load(ckpt_path, map_location=device, weights_only=False)
        try:
            policy = runner.alg.policy
        except AttributeError:
            policy = runner.alg.actor_critic
        policy.load_state_dict(loaded["model_state_dict"], strict=False)
    policy_fn = runner.get_inference_policy(device=device)
    try:
        policy_nn = runner.alg.policy
    except AttributeError:
        policy_nn = runner.alg.actor_critic
    return policy_fn, policy_nn


class PersistentZAccWrapper:
    """Wraps a Neuro policy_fn to manage persistent z_acc state during eval."""
    def __init__(self, policy_fn, policy_nn, num_envs, device):
        self.policy_fn = policy_fn
        self.policy_nn = policy_nn
        self.device = device
        self.num_envs = num_envs
        self.z_acc_dim = getattr(policy_nn, 'z_acc_dim', 64)
        self.z_acc_state = torch.zeros(num_envs, self.z_acc_dim, device=device)
        self._is_neuro = hasattr(policy_nn, 'persistent_z_acc') and policy_nn.persistent_z_acc

    def reset_zacc(self):
        self.z_acc_state.zero_()

    def __call__(self, obs, dones=None):
        if self._is_neuro:
            self.policy_nn._z_acc_persistent = self.z_acc_state.clone()
            self.policy_nn._in_rollout = True
        actions = self.policy_fn(obs)
        if self._is_neuro:
            if hasattr(self.policy_nn, 'last_z_acc'):
                self.z_acc_state = self.policy_nn.last_z_acc.detach()
            if dones is not None:
                done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
                if len(done_ids) > 0:
                    self.z_acc_state[done_ids] = 0.0
        return actions


def get_obs(env):
    obs = env.get_observations()
    if version("rsl-rl-lib").startswith("2.3."):
        obs, _ = env.get_observations()
    return obs


def inject_scan_noise(obs, noise_std):
    """Add Gaussian noise to height_scan in all history frames."""
    obs_noisy = obs.clone()
    scan_block = obs_noisy[:, OFF_SCAN:OFF_SCAN + HISTORY_LEN * SCAN_PER_FRAME]
    scan_block += torch.randn_like(scan_block) * noise_std
    return obs_noisy


def inject_scan_dropout(obs, dropout_prob):
    """Randomly zero out scan channels (simulating occlusion/blind spots)."""
    obs_dropped = obs.clone()
    scan_len = HISTORY_LEN * SCAN_PER_FRAME
    mask = (torch.rand(obs.shape[0], scan_len, device=obs.device) > dropout_prob).float()
    obs_dropped[:, OFF_SCAN:OFF_SCAN + scan_len] *= mask
    return obs_dropped


def patch_obs_cmd(obs, vx, vy=0.0, wz=0.0):
    """Patch velocity_commands in all history frames of obs tensor.

    Obs layout (by term): [..., vel_cmd_f0(3), vel_cmd_f1(3), ..., vel_cmd_f4(3), ...]
    velocity_commands block starts at OFF_CMD=45, each frame has 3 values.
    """
    obs_patched = obs.clone()
    for frame in range(HISTORY_LEN):
        i = OFF_CMD + frame * PER_FRAME
        obs_patched[:, i]     = vx
        obs_patched[:, i + 1] = vy
        obs_patched[:, i + 2] = wz
    return obs_patched


def _common_step(policy_fn, env, obs, actions, dones):
    """Handle z_acc reset for done envs."""
    if hasattr(policy_fn, 'reset_zacc') and dones is not None:
        done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
        if len(done_ids) > 0:
            policy_fn.z_acc_state[done_ids] = 0.0


def _count_falls(dones, infos):
    """Count non-timeout terminations."""
    if not dones.any():
        return 0
    done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
    time_outs = infos.get("time_outs", None)
    falls = 0
    for idx in done_ids.cpu().tolist():
        is_timeout = time_outs is not None and time_outs[idx].item()
        if not is_timeout:
            falls += 1
    return falls


# ─────────────────────────────────────────────────────
# Challenge 1: Normal conditions — jitter + actual speed
# ─────────────────────────────────────────────────────
def eval_jitter(policy_fn, env, num_steps, device):
    obs = get_obs(env)
    obs = patch_obs_cmd(obs, args.fixed_vx)
    actions_list = []
    actual_vx_list = []
    cmd_errors = []
    rewards_total = []
    total_falls = 0
    fixed_vx = args.fixed_vx

    with torch.no_grad():
        for _ in range(num_steps):
            actions = policy_fn(obs)
            actions_list.append(actions.clone())

            actual_vx = obs[:, LATEST_VX].clone()
            actual_vx_list.append(actual_vx.mean().item())
            cmd_errors.append((actual_vx - fixed_vx).abs().mean().item())

            obs, rewards, dones, infos = env.step(actions)
            obs = patch_obs_cmd(obs, fixed_vx)  # patch AFTER step
            _common_step(policy_fn, env, obs, actions, dones)
            total_falls += _count_falls(dones, infos)
            rewards_total.append(rewards.mean().item())

    actions = torch.stack(actions_list)
    action_rate = (actions[1:] - actions[:-1]).norm(dim=-1)

    return {
        "actual_speed_mean": float(np.mean(actual_vx_list)),
        "cmd_tracking_error": float(np.mean(cmd_errors)),
        "action_rate_mean": action_rate.mean().item(),
        "action_rate_std": action_rate.std().item(),
        "fall_count": total_falls,
        "mean_reward": float(np.mean(rewards_total)),
    }


# ─────────────────────────────────────────────────────
# Challenge 2: Single-frame noise spike
# ─────────────────────────────────────────────────────
def eval_noise_spike(policy_fn, env, num_steps, noise_scale, device):
    obs = get_obs(env)
    obs = patch_obs_cmd(obs, args.fixed_vx)
    spike_at = num_steps // 2
    actions_list = []
    actual_vx_list = []
    total_falls = 0
    fixed_vx = args.fixed_vx

    with torch.no_grad():
        for step in range(num_steps):
            if step == spike_at:
                obs_input = obs.clone()
                scan_total = HISTORY_LEN * SCAN_PER_FRAME
                obs_input[:, OFF_SCAN:OFF_SCAN + scan_total] += (
                    torch.randn(obs.shape[0], scan_total, device=obs.device) * noise_scale
                )
            else:
                obs_input = obs

            actions = policy_fn(obs_input)
            actions_list.append(actions.clone())
            actual_vx_list.append(obs[:, LATEST_VX].mean().item())

            obs, rewards, dones, infos = env.step(actions)
            obs = patch_obs_cmd(obs, fixed_vx)
            _common_step(policy_fn, env, obs, actions, dones)
            total_falls += _count_falls(dones, infos)

    actions = torch.stack(actions_list)
    pre_spike = actions[spike_at - 1]
    at_spike = actions[spike_at]
    spike_deviation = (at_spike - pre_spike).norm(dim=-1).mean().item()

    speed_before = np.mean(actual_vx_list[max(0, spike_at-20):spike_at])
    speed_after = np.mean(actual_vx_list[spike_at:min(len(actual_vx_list), spike_at+20)])
    speed_recovery = np.mean(actual_vx_list[min(len(actual_vx_list)-20, spike_at+50):])

    return {
        "spike_deviation_immediate": spike_deviation,
        "speed_before_spike": float(speed_before),
        "speed_after_spike": float(speed_after),
        "speed_recovery": float(speed_recovery),
        "fall_count": total_falls,
    }


# ─────────────────────────────────────────────────────
# Challenge 3: Persistent scan noise
# ─────────────────────────────────────────────────────
def eval_persistent_noise(policy_fn, env, num_steps, noise_std, device):
    obs = get_obs(env)
    obs = patch_obs_cmd(obs, args.fixed_vx)
    actions_list = []
    actual_vx_list = []
    cmd_errors = []
    rewards_total = []
    total_falls = 0
    fixed_vx = args.fixed_vx

    with torch.no_grad():
        for _ in range(num_steps):
            obs_noisy = inject_scan_noise(obs, noise_std)
            actions = policy_fn(obs_noisy)
            actions_list.append(actions.clone())

            actual_vx = obs[:, LATEST_VX].clone()
            actual_vx_list.append(actual_vx.mean().item())
            cmd_errors.append((actual_vx - fixed_vx).abs().mean().item())

            obs, rewards, dones, infos = env.step(actions)
            obs = patch_obs_cmd(obs, fixed_vx)
            _common_step(policy_fn, env, obs, actions, dones)
            total_falls += _count_falls(dones, infos)
            rewards_total.append(rewards.mean().item())

    actions = torch.stack(actions_list)
    action_rate = (actions[1:] - actions[:-1]).norm(dim=-1)

    return {
        "actual_speed_mean": float(np.mean(actual_vx_list)),
        "cmd_tracking_error": float(np.mean(cmd_errors)),
        "action_rate_mean": action_rate.mean().item(),
        "fall_count": total_falls,
        "mean_reward": float(np.mean(rewards_total)),
    }


# ─────────────────────────────────────────────────────
# Challenge 4: Scan dropout (occlusion)
# ─────────────────────────────────────────────────────
def eval_scan_dropout(policy_fn, env, num_steps, dropout_prob, device):
    obs = get_obs(env)
    obs = patch_obs_cmd(obs, args.fixed_vx)
    actions_list = []
    actual_vx_list = []
    cmd_errors = []
    rewards_total = []
    total_falls = 0
    fixed_vx = args.fixed_vx

    with torch.no_grad():
        for _ in range(num_steps):
            obs_dropped = inject_scan_dropout(obs, dropout_prob)
            actions = policy_fn(obs_dropped)
            actions_list.append(actions.clone())

            actual_vx = obs[:, LATEST_VX].clone()
            actual_vx_list.append(actual_vx.mean().item())
            cmd_errors.append((actual_vx - fixed_vx).abs().mean().item())

            obs, rewards, dones, infos = env.step(actions)
            obs = patch_obs_cmd(obs, fixed_vx)
            _common_step(policy_fn, env, obs, actions, dones)
            total_falls += _count_falls(dones, infos)
            rewards_total.append(rewards.mean().item())

    actions = torch.stack(actions_list)
    action_rate = (actions[1:] - actions[:-1]).norm(dim=-1)

    return {
        "actual_speed_mean": float(np.mean(actual_vx_list)),
        "cmd_tracking_error": float(np.mean(cmd_errors)),
        "action_rate_mean": action_rate.mean().item(),
        "fall_count": total_falls,
        "mean_reward": float(np.mean(rewards_total)),
    }


# ─────────────────────────────────────────────────────
# Challenge 5: Command step response (vx=0 → vx=1.0)
# ─────────────────────────────────────────────────────
def eval_cmd_response(policy_fn, env, num_steps, cmd_step_vx, device):
    obs = get_obs(env)
    obs = patch_obs_cmd(obs, 0.0)  # Start with stand-still
    step_change = num_steps // 2
    actual_vx_before = []
    actual_vx_after = []
    total_falls = 0

    with torch.no_grad():
        for step in range(num_steps):
            cmd_vx = 0.0 if step < step_change else cmd_step_vx
            obs = patch_obs_cmd(obs, cmd_vx)

            actions = policy_fn(obs)
            obs, _, dones, infos = env.step(actions)
            obs = patch_obs_cmd(obs, cmd_vx)
            _common_step(policy_fn, env, obs, actions, dones)
            total_falls += _count_falls(dones, infos)

            actual_vx = obs[:, LATEST_VX].mean().item()

            if step < step_change:
                actual_vx_before.append(actual_vx)
            else:
                actual_vx_after.append(actual_vx)

    # Settling: how many steps to reach 80% of target
    target_80 = cmd_step_vx * 0.8
    settling_steps = len(actual_vx_after)
    for i, vx in enumerate(actual_vx_after):
        if vx >= target_80:
            settling_steps = i
            break

    # Steady-state speed (last 50 steps)
    steady_speed = float(np.mean(actual_vx_after[-50:])) if actual_vx_after else 0
    steady_error = abs(steady_speed - cmd_step_vx)

    return {
        "settling_steps": settling_steps,
        "steady_state_speed": steady_speed,
        "steady_state_error": steady_error,
        "cmd_fidelity": steady_speed / max(cmd_step_vx, 1e-6),
        "fall_count": total_falls,
    }


# ─────────────────────────────────────────────────────
# Challenge 6: Noise Recovery (clean → noisy → clean)
# Measures how fast the model recovers after noise stops
# ─────────────────────────────────────────────────────
def eval_noise_recovery(policy_fn, env, num_steps, noise_std, device):
    obs = get_obs(env)
    obs = patch_obs_cmd(obs, args.fixed_vx)
    phase_len = num_steps // 3
    actual_vx_clean1 = []
    actual_vx_noisy = []
    actual_vx_clean2 = []
    total_falls = 0
    fixed_vx = args.fixed_vx

    with torch.no_grad():
        for step in range(num_steps):
            if step < phase_len:
                obs_input = obs                               # Phase 1: Clean
            elif step < 2 * phase_len:
                obs_input = inject_scan_noise(obs, noise_std) # Phase 2: Noisy
            else:
                obs_input = obs                               # Phase 3: Clean (recovery)

            actions = policy_fn(obs_input)
            obs, _, dones, infos = env.step(actions)
            obs = patch_obs_cmd(obs, fixed_vx)
            _common_step(policy_fn, env, obs, actions, dones)
            total_falls += _count_falls(dones, infos)

            actual_vx = obs[:, LATEST_VX].mean().item()
            if step < phase_len:
                actual_vx_clean1.append(actual_vx)
            elif step < 2 * phase_len:
                actual_vx_noisy.append(actual_vx)
            else:
                actual_vx_clean2.append(actual_vx)

    clean1_speed = float(np.mean(actual_vx_clean1[-50:])) if actual_vx_clean1 else 0
    target_90 = clean1_speed * 0.9
    recovery_steps = len(actual_vx_clean2)
    for i, vx in enumerate(actual_vx_clean2):
        if vx >= target_90:
            recovery_steps = i
            break

    return {
        "speed_clean1": clean1_speed,
        "speed_noisy": float(np.mean(actual_vx_noisy)) if actual_vx_noisy else 0,
        "speed_recovery": float(np.mean(actual_vx_clean2[-50:])) if actual_vx_clean2 else 0,
        "recovery_steps": recovery_steps,
        "speed_drop": float(clean1_speed - np.mean(actual_vx_noisy)) if actual_vx_noisy else 0,
        "fall_count": total_falls,
    }


# ─────────────────────────────────────────────────────
# Challenge 7: Camera Freeze (Bursty Dropout)
# ─────────────────────────────────────────────────────
def eval_camera_freeze(policy_fn, env, num_steps, freeze_interval, device):
    obs = get_obs(env)
    obs = patch_obs_cmd(obs, args.fixed_vx)
    actual_vx_list = []
    total_falls = 0
    fixed_vx = args.fixed_vx
    
    frozen_scan = None
    scan_len = HISTORY_LEN * SCAN_PER_FRAME

    with torch.no_grad():
        for step in range(num_steps):
            if step % freeze_interval == 0:
                frozen_scan = obs[:, OFF_SCAN:OFF_SCAN + scan_len].clone()
            
            obs_input = obs.clone()
            if frozen_scan is not None:
                obs_input[:, OFF_SCAN:OFF_SCAN + scan_len] = frozen_scan

            actions = policy_fn(obs_input)
            obs, rewards, dones, infos = env.step(actions)
            obs = patch_obs_cmd(obs, fixed_vx)
            _common_step(policy_fn, env, obs, actions, dones)
            total_falls += _count_falls(dones, infos)
            actual_vx_list.append(obs[:, LATEST_VX].mean().item())

    return {
        "speed_mean": float(np.mean(actual_vx_list)),
        "fall_count": total_falls,
    }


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

    # Parse neuro checkpoints
    neuro_entries = []
    if args.neuro_ckpts:
        for entry in args.neuro_ckpts.split(","):
            name, path = entry.split(":", 1)
            neuro_entries.append((name.strip(), path.strip(), neuro_cfg))
    elif args.neuro_ckpt:
        neuro_entries.append(("Neuro_Stage5", args.neuro_ckpt, neuro_cfg))
    else:
        raise ValueError("Must provide --neuro_ckpt or --neuro_ckpts")

    model_list = neuro_entries + [("Teacher_Baseline", args.teacher_ckpt, teacher_cfg)]

    # ── Noise gradient levels ──
    noise_stds = [0.1, 0.3, 0.5, 1.0, 2.0]
    dropout_probs = [0.1, 0.3, 0.5, 0.7, 0.9]

    for name, ckpt, cfg in model_list:
        print(f"\n{'='*60}")
        print(f"  Evaluating: {name}")
        print(f"  Checkpoint: {ckpt}")
        print(f"{'='*60}\n")

        raw_policy_fn, policy_nn = load_policy(env, ckpt, cfg, device)

        if name != "Teacher_Baseline":
            policy_fn = PersistentZAccWrapper(
                raw_policy_fn, policy_nn, args.num_envs, device)
        else:
            policy_fn = raw_policy_fn

        results = {}

        def _reset():
            env.reset()
            if hasattr(policy_fn, 'reset_zacc'):
                policy_fn.reset_zacc()

        # Ch1: Normal
        _reset()
        print(f"  [{name}] Ch1: Normal (vx={args.fixed_vx})...")
        results["ch1_normal"] = eval_jitter(policy_fn, env, args.eval_steps, device)

        # Ch2: Spike
        _reset()
        print(f"  [{name}] Ch2: Noise Spike (scale={args.noise_scale})...")
        results["ch2_spike"] = eval_noise_spike(policy_fn, env, args.eval_steps, args.noise_scale, device)

        # Ch3: Persistent Noise — sweep noise levels
        for std in noise_stds:
            _reset()
            print(f"  [{name}] Ch3: Persistent Noise (std={std})...")
            results[f"ch3_noise_std{std}"] = eval_persistent_noise(
                policy_fn, env, args.eval_steps, std, device)

        # Ch4: Scan Dropout — sweep dropout levels
        for dp in dropout_probs:
            _reset()
            print(f"  [{name}] Ch4: Scan Dropout (p={dp})...")
            results[f"ch4_dropout_p{dp}"] = eval_scan_dropout(
                policy_fn, env, args.eval_steps, dp, device)

        # Ch5: Command response
        _reset()
        print(f"  [{name}] Ch5: Cmd Response (0→{args.cmd_step_vx})...")
        results["ch5_cmd_response"] = eval_cmd_response(
            policy_fn, env, args.eval_steps, args.cmd_step_vx, device)

        # Ch6: Noise Recovery (clean → noisy → clean)
        _reset()
        print(f"  [{name}] Ch6: Noise Recovery (std=1.0)...")
        results["ch6_noise_recovery"] = eval_noise_recovery(
            policy_fn, env, args.eval_steps, 1.0, device)

        # Ch7: Camera Freeze (1sec delay)
        _reset()
        print(f"  [{name}] Ch7: Camera Freeze (1sec delay)...")
        # For a 1 second freeze: Assuming 50Hz, that's 50 steps.
        # But wait! Decimation = 4, sim dt = 0.005 -> 0.02s per step. So 50 steps = 1.0 sec.
        results["ch7_camera_freeze"] = eval_camera_freeze(
            policy_fn, env, args.eval_steps, 50, device)

        all_results[name] = results

    # ── Print Comparison ──
    teacher = all_results["Teacher_Baseline"]
    model_names = [name for name, _, _ in model_list if name != "Teacher_Baseline"]
    col_w = max(14, max(len(mn) for mn in model_names) + 2) if model_names else 14

    print(f"\n{'='*90}")
    print(f"  MULTI-MODEL COMPARISON vs Teacher Baseline")
    print(f"  (envs={args.num_envs}, steps={args.eval_steps})")
    print(f"{'='*90}")

    # Fixed challenges
    fixed_challenges = [
        (f"Ch1: Normal (vx={args.fixed_vx})", "ch1_normal",
         [("actual_speed_mean", "higher"), ("cmd_tracking_error", "lower"),
          ("action_rate_mean", "lower"), ("fall_count", "lower")]),
        (f"Ch2: Spike (scale={args.noise_scale})", "ch2_spike",
         [("spike_deviation_immediate", "lower"), ("speed_before_spike", "higher"),
          ("speed_after_spike", "higher"), ("fall_count", "lower")]),
        (f"Ch5: Cmd Response (0→{args.cmd_step_vx})", "ch5_cmd_response",
         [("settling_steps", "lower"), ("steady_state_speed", "higher"),
          ("cmd_fidelity", "higher"), ("fall_count", "lower")]),
        ("Ch6: Noise Recovery (std=1.0)", "ch6_noise_recovery",
         [("speed_clean1", "higher"), ("speed_noisy", "higher"),
          ("speed_recovery", "higher"), ("recovery_steps", "lower"),
          ("speed_drop", "lower"), ("fall_count", "lower")]),
        ("Ch7: Camera Freeze (1sec delay)", "ch7_camera_freeze",
         [("speed_mean", "higher"), ("fall_count", "lower")]),
    ]

    for ch_title, ch_key, metrics_with_dir in fixed_challenges:
        print(f"\n{ch_title}")
        header = f"  {'Metric':<35} {'Baseline':>10}"
        for mn in model_names:
            header += f" {mn:>{col_w}}"
        print(header)
        print(f"  {'-'*max(65, 35 + 10 + col_w*len(model_names))}")

        for metric, direction in metrics_with_dir:
            t_val = teacher[ch_key].get(metric, 0)
            line = f"  {metric:<35} {t_val:>10.4f}"
            for mn in model_names:
                n_val = all_results[mn][ch_key].get(metric, 0)
                if abs(t_val) > 1e-8:
                    delta = ((n_val - t_val) / abs(t_val)) * 100
                else:
                    delta = 0
                is_better = (delta > 0 and direction == "higher") or (delta < 0 and direction == "lower")
                marker = "✓" if is_better else ""
                line += f" {n_val:>{col_w-6}.4f}{delta:>+5.0f}%{marker}"
            print(line)

    # ── Noise Degradation Curves ──
    print(f"\n{'='*90}")
    print(f"  NOISE DEGRADATION CURVES (actual_speed_mean)")
    print(f"{'='*90}")
    header = f"  {'Noise Type':<20} {'Level':<8} {'Baseline':>10}"
    for mn in model_names:
        header += f" {mn:>{col_w}}"
    print(header)
    print(f"  {'-'*max(60, 28 + 10 + col_w*len(model_names))}")

    for std in noise_stds:
        key = f"ch3_noise_std{std}"
        t_spd = teacher[key].get("actual_speed_mean", 0)
        line = f"  {'Persistent Noise':<20} {std:<8.1f} {t_spd:>10.4f}"
        for mn in model_names:
            n_spd = all_results[mn][key].get("actual_speed_mean", 0)
            diff = n_spd - t_spd
            marker = "✓" if diff > 0 else ""
            line += f" {n_spd:>{col_w-6}.4f}{diff:>+6.3f}{marker}"
        print(line)

    for dp in dropout_probs:
        key = f"ch4_dropout_p{dp}"
        t_spd = teacher[key].get("actual_speed_mean", 0)
        line = f"  {'Scan Dropout':<20} {dp:<8.1f} {t_spd:>10.4f}"
        for mn in model_names:
            n_spd = all_results[mn][key].get("actual_speed_mean", 0)
            diff = n_spd - t_spd
            marker = "✓" if diff > 0 else ""
            line += f" {n_spd:>{col_w-6}.4f}{diff:>+6.3f}{marker}"
        print(line)

    # ── Fall Count Summary ──
    print(f"\n{'='*90}")
    print(f"  FALL COUNT SUMMARY")
    print(f"{'='*90}")
    header = f"  {'Challenge':<35} {'Baseline':>10}"
    for mn in model_names:
        header += f" {mn:>{col_w}}"
    print(header)
    print(f"  {'-'*max(55, 35 + 10 + col_w*len(model_names))}")

    all_keys = list(teacher.keys())
    for key in all_keys:
        t_falls = teacher[key].get("fall_count", 0)
        line = f"  {key:<35} {t_falls:>10.0f}"
        for mn in model_names:
            n_falls = all_results[mn][key].get("fall_count", 0)
            marker = "✓" if n_falls < t_falls else ("" if n_falls == t_falls else "✗")
            line += f" {n_falls:>{col_w-2}.0f} {marker}"
        print(line)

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

