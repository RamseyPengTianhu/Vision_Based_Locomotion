# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""
nTc Commitment Analysis for ActorCriticNeuro (Event-Local Design).

Three experiments, all anchored to external terrain events:
  Exp 1: Event-local post-commit sensitivity S(τ)
         — does scan perturbation stop affecting action after local t_commit?
  Exp 2: Commitment-time variability
         — is Δt = t_commit − t_event variable across conditions?
  Exp 3: Event outcome categories
         — transition / precommitted / no-commit and their performance.

Usage:
  python scripts/rsl_rl/event_aligned_analysis.py \\
    --task Unitree-G1-29dof-Neuro-Teacher \\
    --checkpoint <CKPT> --terrain_type pyramid_stairs \\
    --difficulty 0.5 --num_envs 100 --steps 3000 --headless
"""

"""Launch Isaac Sim Simulator first."""
import argparse
from importlib.metadata import version

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="nTc commitment analysis.")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=100)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--steps", type=int, default=3000)
parser.add_argument("--terrain_type", type=str, default="pyramid_stairs",
                    choices=["pyramid_stairs", "pyramid_stairs_inv", "boxes",
                             "random_rough", "hf_pyramid_slope", "hf_pyramid_slope_inv",
                             "big_step_up_down", "multi_gap", "stepping_grid"],
                    help="Which terrain type to test.")
parser.add_argument("--difficulty", type=float, default=0.5,
                    help="Terrain difficulty 0.0-1.0.")
parser.add_argument("--W", type=int, default=30,
                    help="Half-window size for S(τ) around t_commit.")
parser.add_argument("--output_dir", type=str, default="logs/event_aligned")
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


# ================================================================
# Terrain configs
# ================================================================
TERRAIN_TYPE_CFGS = {
    "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
        proportion=1.0, step_height_range=(0.05, 0.23),
        step_width=0.3, platform_width=3.0, border_width=1.0, holes=False,
    ),
    "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
        proportion=1.0, step_height_range=(0.05, 0.23),
        step_width=0.3, platform_width=3.0, border_width=1.0, holes=False,
    ),
    "boxes": terrain_gen.MeshRandomGridTerrainCfg(
        proportion=1.0, grid_width=0.45, grid_height_range=(0.05, 0.2), platform_width=2.0,
    ),
    "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
        proportion=1.0, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25,
    ),
    "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
        proportion=1.0, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25,
    ),
}

_PAIRED_TERRAINS = {
    "pyramid_stairs": ["pyramid_stairs", "pyramid_stairs_inv"],
    "pyramid_stairs_inv": ["pyramid_stairs", "pyramid_stairs_inv"],
    "hf_pyramid_slope": ["hf_pyramid_slope", "hf_pyramid_slope_inv"],
    "hf_pyramid_slope_inv": ["hf_pyramid_slope", "hf_pyramid_slope_inv"],
}


def _build_sub_terrains(terrain_type):
    if terrain_type in _PAIRED_TERRAINS:
        names = _PAIRED_TERRAINS[terrain_type]
        n = len(names)
        return {name: TERRAIN_TYPE_CFGS[name].replace(proportion=1.0 / n) for name in names}
    return {terrain_type: TERRAIN_TYPE_CFGS[terrain_type]}


# ================================================================
# Core: forward with scan perturbation
# ================================================================
def _fixed_norm_noise(shape, eps, device, dtype):
    noise = torch.randn(shape, device=device, dtype=dtype)
    noise = noise / (noise.norm(dim=-1, keepdim=True) + 1e-8) * eps
    return noise


def forward_with_scan_pulse(policy, obs, z_acc_init, scan_noise=None):
    """One forward pass with optional scan noise at last history frame."""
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
    return action, alpha_t, z_acc


# ================================================================
# Phase 1: Data collection rollout
# ================================================================
def collect_rollout(env, policy, num_steps):
    """
    Collect timeseries. z_acc saved BEFORE act_inference (pre-step state).
    Per-env prev_scan/prev_action are reset on episode boundary to avoid
    spurious delta spikes.
    """
    num_envs = env.unwrapped.num_envs
    obs = env.get_observations()
    if version("rsl-rl-lib").startswith("2.3."):
        obs, _ = env.get_observations()

    ts = {
        "alpha": [], "z_acc_norm": [], "action_norm": [],
        "scan_delta": [], "action_delta": [],
        "obs": [], "z_acc": [],
    }
    # Per-env previous scan/action (None means "no valid previous")
    prev_scan = [None] * num_envs
    prev_action = [None] * num_envs
    resets = []

    with torch.inference_mode():
        for step in range(num_steps):
            # PRE-step z_acc
            if policy._z_acc_persistent is not None:
                ts["z_acc"].append(policy._z_acc_persistent.detach().cpu())
            else:
                ts["z_acc"].append(None)

            # Scan BEFORE act_inference
            with torch.no_grad():
                _, scan_hist, _ = policy._process_actor_obs(obs)
                scan_last = scan_hist[:, -1, :].detach()  # [num_envs, scan_dim]

            actions = policy.act_inference(obs)

            alpha = policy.last_alpha.detach().cpu().numpy().flatten()
            z_acc_norm = None
            if policy._z_acc_persistent is not None:
                z_acc_norm = policy._z_acc_persistent.norm(dim=-1).cpu().numpy()

            # Per-env scan/action delta (0 if no valid previous)
            scan_d = np.zeros(num_envs)
            act_d = np.zeros(num_envs)
            for i in range(num_envs):
                if prev_scan[i] is not None:
                    scan_d[i] = (scan_last[i] - prev_scan[i]).norm().item()
                if prev_action[i] is not None:
                    act_d[i] = (actions[i] - prev_action[i]).norm().item()
                prev_scan[i] = scan_last[i].clone()
                prev_action[i] = actions[i].detach().clone()

            ts["alpha"].append(alpha)
            ts["z_acc_norm"].append(z_acc_norm if z_acc_norm is not None else np.zeros(num_envs))
            ts["action_norm"].append(actions.norm(dim=-1).cpu().numpy())
            ts["scan_delta"].append(scan_d)
            ts["action_delta"].append(act_d)
            ts["obs"].append(obs.detach().cpu())

            obs, _, dones, infos = env.step(actions)

            if dones.any():
                done_ids = dones.nonzero(as_tuple=False).squeeze(-1).cpu().tolist()
                if isinstance(done_ids, int):
                    done_ids = [done_ids]
                for i in done_ids:
                    resets.append((step, i))
                    # Invalidate per-env previous so next step's delta = 0
                    prev_scan[i] = None
                    prev_action[i] = None
                if hasattr(policy, 'reset_neuro_states'):
                    done_tensor = dones.nonzero(as_tuple=False).squeeze(-1)
                    policy.reset_neuro_states(done_tensor)

            if (step + 1) % 500 == 0:
                print(f"  step {step + 1}/{num_steps}")

    for key in ["alpha", "z_acc_norm", "action_norm", "scan_delta", "action_delta"]:
        ts[key] = np.array(ts[key])

    return ts, resets


# ================================================================
# External event detection
# ================================================================
def detect_external_events(ts, resets, cooldown=20):
    num_steps, num_envs = ts["alpha"].shape

    # Build reset mask: mark reset step and ±5 neighbours per env
    reset_mask = np.zeros((num_steps, num_envs), dtype=bool)
    for (step, eid) in resets:
        s_lo = max(0, step - 5)
        s_hi = min(num_steps, step + 6)  # +5 inclusive
        reset_mask[s_lo:s_hi, eid] = True

    # Compute thresholds EXCLUDING reset-adjacent samples
    sd_clean = ts["scan_delta"][10:][~reset_mask[10:]]
    ad_clean = ts["action_delta"][10:][~reset_mask[10:]]
    sd_pos = sd_clean[sd_clean > 0]
    ad_pos = ad_clean[ad_clean > 0]
    scan_thr = np.percentile(sd_pos, 95) if len(sd_pos) > 0 else 1.0
    action_thr = np.percentile(ad_pos, 95) if len(ad_pos) > 0 else 1.0
    print(f"\n[Events] Thresholds (reset-excluded): "
          f"scan_P95={scan_thr:.4f}, action_P95={action_thr:.4f}")

    events = []
    last_evt = {}  # (etype, eid) -> last step

    for eid in range(num_envs):
        sd_e = ts["scan_delta"][:, eid]
        ad_e = ts["action_delta"][:, eid]

        for t in range(10, num_steps):
            if reset_mask[t, eid]:
                continue

            for etype, arr, thr, cd in [
                ("scan_discontinuity", sd_e, scan_thr, cooldown),
                ("action_correction", ad_e, action_thr, 10),
            ]:
                if arr[t] > thr:
                    last_t = last_evt.get((etype, eid), -999)
                    if (t - last_t) >= cd:
                        events.append({
                            "type": etype, "t": t, "env_id": eid,
                            "strength": float(arr[t]),
                        })
                        last_evt[(etype, eid)] = t

    print(f"  Total external events: {len(events)}")
    for etype in ["scan_discontinuity", "action_correction"]:
        n = sum(1 for e in events if e["type"] == etype)
        print(f"    {etype}: {n}")

    return events


# ================================================================
# Per-event classification: transition / precommitted / no-commit
# ================================================================
def classify_events(events, ts, resets, alpha_high=0.8, lookback=10,
                    lookahead=50, sustain=5):
    """
    For each external event, classify into:
      A. transition  — α was low/mid before, rises above alpha_high after,
                        sustained ≥ `sustain` steps. local t_commit = first crossing.
      B. precommitted — α was already > alpha_high for ≥ `lookback` steps before event.
      C. no-commit   — α does not reach sustained high within `lookahead` steps.

    Also compute local performance metrics in [t_event, t_event + lookahead].
    """
    num_steps, num_envs = ts["alpha"].shape

    reset_set = set()
    for (step, eid) in resets:
        for s in range(max(0, step - 3), min(num_steps, step + 3)):
            reset_set.add((s, eid))

    # Adaptive alpha_high threshold
    all_alpha = ts["alpha"].flatten()
    p80 = np.percentile(all_alpha, 80)
    p95 = np.percentile(all_alpha, 95)

    if p95 > 0.995:
        alpha_high = 0.999   # plateau regime
    else:
        alpha_high = max(0.8, p80)

    # alpha_low: must see genuinely reactive steps before event
    alpha_low = min(0.5, np.percentile(all_alpha, 20))
    print(f"\n[Classify] alpha_high={alpha_high:.4f}, alpha_low={alpha_low:.4f}")

    classified = []

    for evt in events:
        t_evt = evt["t"]
        eid = evt["env_id"]

        # Check bounds
        if t_evt - lookback < 0 or t_evt + lookahead >= num_steps:
            continue

        # Check for resets in the window
        has_reset = any((s, eid) in reset_set
                        for s in range(t_evt - lookback, t_evt + lookahead))
        if has_reset:
            continue

        alpha_before = ts["alpha"][t_evt - lookback:t_evt, eid]
        alpha_after = ts["alpha"][t_evt:t_evt + lookahead, eid]
        ad_after = ts["action_delta"][t_evt:t_evt + lookahead, eid]

        # Check if PRE-COMMITTED: α was above alpha_high for ≥80% of lookback
        frac_high_before = (alpha_before >= alpha_high).mean()
        if frac_high_before >= 0.8:
            classified.append({
                **evt, "category": "precommitted",
                "t_commit": None,
                "delta_t": None,
                "mean_ad_after": float(ad_after.mean()),
                "mean_alpha_after": float(alpha_after.mean()),
            })
            continue

        # Look for TRANSITION: must have genuinely reactive steps before event
        # (at least 3 steps below alpha_low), then α rises and sustains above alpha_high
        n_low_before = (alpha_before <= alpha_low).sum()
        t_commit_local = None
        if n_low_before >= 3:
            for s in range(len(alpha_after) - sustain):
                if alpha_after[s] >= alpha_high:
                    if (alpha_after[s:s + sustain] >= alpha_high).all():
                        t_commit_local = t_evt + s
                        break

        if t_commit_local is not None:
            classified.append({
                **evt, "category": "transition",
                "t_commit": t_commit_local,
                "delta_t": t_commit_local - t_evt,
                "mean_ad_after": float(ad_after.mean()),
                "mean_alpha_after": float(alpha_after.mean()),
            })
        else:
            classified.append({
                **evt, "category": "no-commit",
                "t_commit": None,
                "delta_t": None,
                "mean_ad_after": float(ad_after.mean()),
                "mean_alpha_after": float(alpha_after.mean()),
            })

    # Print summary
    cats = defaultdict(list)
    for c in classified:
        cats[c["category"]].append(c)

    print(f"\n  Event classification (N={len(classified)}):")
    for cat in ["transition", "precommitted", "no-commit"]:
        n = len(cats[cat])
        pct = 100 * n / max(1, len(classified))
        print(f"    {cat:15s}: {n:5d} ({pct:.1f}%)")

    return classified, cats, alpha_high, alpha_low


# ================================================================
# Experiment 1: Event-local S(τ) aligned to local t_commit
# ================================================================
def exp1_sensitivity(policy, ts, cats, resets, W=30, eps_values=(0.05, 0.1, 0.2, 0.5)):
    """
    Dual-alignment S(τ): for each TRANSITION event, compute perturbation
    sensitivity aligned to BOTH t_commit and t_event.
    - commit-aligned: τ relative to t_commit
    - event-aligned:  τ relative to t_event
    Only uses windows with no resets.
    """
    transitions = cats.get("transition", [])
    num_steps = ts["alpha"].shape[0]
    num_envs = ts["alpha"].shape[1]
    scan_dim = getattr(policy, 'scan_input_dim', 187)

    # Build per-env reset set for fast lookup
    reset_steps = defaultdict(set)
    for (step, eid) in resets:
        for s in range(max(0, step - 5), min(num_steps, step + 6)):
            reset_steps[eid].add(s)

    # Filter transitions: both windows must be clean
    valid = []
    for e in transitions:
        tc = e["t_commit"]
        te = e["t"]
        eid = e["env_id"]
        if tc is None:
            continue
        # Both commit-aligned and event-aligned windows must fit
        if tc - W < 0 or tc + W >= num_steps:
            continue
        if te - W < 0 or te + W >= num_steps:
            continue
        # Check no reset in either window
        all_steps = set(range(tc - W, tc + W + 1)) | set(range(te - W, te + W + 1))
        if any(s in reset_steps[eid] for s in all_steps):
            continue
        valid.append(e)
    print(f"\n[Exp 1] {len(valid)} transition events with clean dual windows (W={W})")

    if len(valid) < 3:
        print("  Not enough transitions — skipping Exp 1.")
        return None

    tau_range = np.arange(-W, W + 1)
    n_tau = len(tau_range)

    # Commit-aligned arrays
    S_commit = {eps: np.zeros((n_tau, len(valid))) for eps in eps_values}
    alpha_commit = np.zeros((n_tau, len(valid)))

    # Event-aligned arrays
    S_event = {eps: np.zeros((n_tau, len(valid))) for eps in eps_values}
    alpha_event = np.zeros((n_tau, len(valid)))

    device = next(policy.parameters()).device

    def _perturb_at(obs_all, z_acc_all, eid, t_abs):
        """Run clean + perturbed forward at one timestep, return {eps: ||da||}"""
        obs = obs_all[t_abs].to(device)
        obs_single = obs[eid:eid + 1]
        z_init = z_acc_all[t_abs]
        z_single = z_init[eid:eid + 1].to(device) if z_init is not None else None

        a_clean, _, _ = forward_with_scan_pulse(
            policy, obs_single, z_single, scan_noise=None)

        result = {}
        for eps in eps_values:
            noise = _fixed_norm_noise(
                (1, scan_dim), eps, obs_single.device, obs_single.dtype)
            a_pert, _, _ = forward_with_scan_pulse(
                policy, obs_single, z_single, scan_noise=noise)
            result[eps] = (a_clean - a_pert).norm(dim=-1).item()
        return result

    # Collect all unique (t_abs, eid) pairs to avoid redundant computation
    # Build a mapping: (t_abs, eid) -> {eps: value}
    query_map = {}  # (t_abs, eid) -> needed
    for vi, evt in enumerate(valid):
        tc = evt["t_commit"]
        te = evt["t"]
        eid = evt["env_id"]
        for tau in tau_range:
            query_map[(tc + tau, eid)] = None
            query_map[(te + tau, eid)] = None

    # Compute perturbations for all unique queries
    print(f"  Computing {len(query_map)} unique perturbation queries...")
    done = 0
    with torch.inference_mode():
        for (t_abs, eid), _ in query_map.items():
            query_map[(t_abs, eid)] = _perturb_at(ts["obs"], ts["z_acc"], eid, t_abs)
            done += 1
            if done % 2000 == 0:
                print(f"    {done}/{len(query_map)}")

    # Fill arrays from cache
    for vi, evt in enumerate(valid):
        tc = evt["t_commit"]
        te = evt["t"]
        eid = evt["env_id"]
        for ti, tau in enumerate(tau_range):
            # Commit-aligned
            alpha_commit[ti, vi] = ts["alpha"][tc + tau, eid]
            vals_c = query_map[(tc + tau, eid)]
            for eps in eps_values:
                S_commit[eps][ti, vi] = vals_c[eps]
            # Event-aligned
            alpha_event[ti, vi] = ts["alpha"][te + tau, eid]
            vals_e = query_map[(te + tau, eid)]
            for eps in eps_values:
                S_event[eps][ti, vi] = vals_e[eps]

    # Print results for both alignments
    results = {"tau": tau_range, "n_events": len(valid)}

    for label, S_dict, alpha_arr in [
        ("commit", S_commit, alpha_commit),
        ("event", S_event, alpha_event),
    ]:
        print(f"\n{'='*65}")
        print(f"  EXP 1: {label.upper()}-Aligned Sensitivity S(τ)")
        print(f"{'='*65}")
        sub = {}
        for eps in eps_values:
            s_mean = S_dict[eps].mean(axis=1)
            s_std = S_dict[eps].std(axis=1)
            sub[eps] = {"mean": s_mean, "std": s_std}

            pre = s_mean[:W].mean()
            post = s_mean[W + 1:].mean()
            at_zero = s_mean[W]
            ratio = pre / post if post > 1e-8 else float('inf')
            print(f"  ε={eps:.2f}: S(τ<0)={pre:.6f}, S(τ=0)={at_zero:.6f}, "
                  f"S(τ>0)={post:.6f}, pre/post={ratio:.1f}x")

        sub["alpha_mean"] = alpha_arr.mean(axis=1)
        sub["alpha_std"] = alpha_arr.std(axis=1)
        results[label] = sub

    return results


# ================================================================
# Experiment 2: Commitment-time variability
# ================================================================
def exp2_variability(cats):
    transitions = cats.get("transition", [])
    if not transitions:
        print("\n[Exp 2] No transition events — skipping.")
        return None

    # Δt per event type
    results = {}
    print(f"\n{'='*65}")
    print(f"  EXP 2: Commitment-Time Variability (Δt = t_commit − t_event)")
    print(f"{'='*65}")

    by_type = defaultdict(list)
    for e in transitions:
        by_type[e["type"]].append(e["delta_t"])

    for etype, dts in by_type.items():
        dt_arr = np.array(dts)
        results[etype] = dt_arr
        print(f"  {etype}: N={len(dt_arr)}, "
              f"mean={dt_arr.mean():.1f}, std={dt_arr.std():.1f}, "
              f"median={np.median(dt_arr):.1f}, "
              f"range=[{dt_arr.min()}, {dt_arr.max()}]")

    # Overall
    all_dt = np.array([e["delta_t"] for e in transitions])
    results["all"] = all_dt
    print(f"  ALL:   N={len(all_dt)}, "
          f"mean={all_dt.mean():.1f}, std={all_dt.std():.1f}, "
          f"CV={all_dt.std() / max(all_dt.mean(), 1e-6):.2f}")

    return results


# ================================================================
# Experiment 3: Event outcome categories
# ================================================================
def exp3_categories(classified, cats):
    if not classified:
        print("\n[Exp 3] No classified events — skipping.")
        return None

    print(f"\n{'='*65}")
    print(f"  EXP 3: Event Outcome Categories")
    print(f"{'='*65}")

    results = {}
    for cat_name in ["transition", "precommitted", "no-commit"]:
        evts = cats.get(cat_name, [])
        if not evts:
            results[cat_name] = {"n": 0}
            continue

        mean_ad = np.mean([e["mean_ad_after"] for e in evts])
        mean_alpha = np.mean([e["mean_alpha_after"] for e in evts])
        mean_strength = np.mean([e["strength"] for e in evts])
        results[cat_name] = {
            "n": len(evts),
            "mean_action_jitter": mean_ad,
            "mean_alpha": mean_alpha,
            "mean_event_strength": mean_strength,
        }
        print(f"  {cat_name:15s}: N={len(evts):5d}, "
              f"action_jitter={mean_ad:.4f}, "
              f"mean_α={mean_alpha:.4f}, "
              f"event_strength={mean_strength:.4f}")

    # 3a: Stronger events → more transition?
    print(f"\n  [3a] Event strength by category:")
    for cat_name in ["transition", "precommitted", "no-commit"]:
        evts = cats.get(cat_name, [])
        if evts:
            strengths = [e["strength"] for e in evts]
            print(f"    {cat_name:15s}: "
                  f"mean_strength={np.mean(strengths):.4f}, "
                  f"median={np.median(strengths):.4f}")

    return results


# ================================================================
# Plotting
# ================================================================
def plot_exp1(results, output_dir, terrain_type, difficulty):
    if results is None:
        return
    tau = results["tau"]
    W = (len(tau) - 1) // 2

    # Pick one representative ε for the dual-alignment plot
    commit_sub = results.get("commit", {})
    event_sub = results.get("event", {})
    eps_values = sorted([k for k in commit_sub if isinstance(k, float)])

    if not eps_values:
        return

    # ======== Figure 1: Dual-alignment comparison (single ε) ========
    eps_ref = eps_values[min(1, len(eps_values) - 1)]  # prefer ε=0.1

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), height_ratios=[3, 3, 1],
                              sharex=True)

    # Panel A: Commit-aligned S(τ)
    ax = axes[0]
    for i, eps in enumerate(eps_values):
        mean = commit_sub[eps]["mean"]
        c = ["#4ECDC4", "#3498db", "#e74c3c", "#9b59b6"][i % 4]
        ax.plot(tau, mean, color=c, linewidth=2, label=f"ε={eps}")
    ax.axvline(0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.axvspan(tau[0], 0, alpha=0.04, color='red')
    ax.axvspan(0, tau[-1], alpha=0.04, color='green')
    ax.set_ylabel("S(τ)", fontsize=12)
    ax.set_title(f"A. COMMIT-Aligned — {terrain_type} d={difficulty:.2f}\n"
                 f"(n={results['n_events']}, aligned to t_commit)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel B: Event-aligned S(τ)
    ax = axes[1]
    for i, eps in enumerate(eps_values):
        mean = event_sub[eps]["mean"]
        c = ["#4ECDC4", "#3498db", "#e74c3c", "#9b59b6"][i % 4]
        ax.plot(tau, mean, color=c, linewidth=2, label=f"ε={eps}")
    ax.axvline(0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.axvspan(tau[0], 0, alpha=0.04, color='#FFF3CD')
    ax.axvspan(0, tau[-1], alpha=0.04, color='#D4EDDA')
    ax.set_ylabel("S(τ)", fontsize=12)
    ax.set_title(f"B. EVENT-Aligned — same events, aligned to t_event",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel C: α overlay (commit-aligned)
    ax2 = axes[2]
    a_mean = commit_sub["alpha_mean"]
    a_std = commit_sub["alpha_std"]
    ax2.plot(tau, a_mean, color="#e67e22", linewidth=2, label="commit-aligned")
    ax2.fill_between(tau, a_mean - a_std, a_mean + a_std,
                      alpha=0.15, color="#e67e22")
    # Also show event-aligned α
    ae_mean = event_sub["alpha_mean"]
    ae_std = event_sub["alpha_std"]
    ax2.plot(tau, ae_mean, color="#8e44ad", linewidth=2, linestyle='--',
             label="event-aligned")
    ax2.fill_between(tau, ae_mean - ae_std, ae_mean + ae_std,
                      alpha=0.10, color="#8e44ad")
    ax2.axvline(0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax2.set_xlabel("τ (steps)", fontsize=12)
    ax2.set_ylabel("α", fontsize=12)
    ax2.set_ylim(-0.05, 1.05)
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    p = os.path.join(output_dir, "sensitivity_around_commit.png")
    plt.savefig(p, dpi=150)
    plt.close()
    print(f"[SAVED] {p}")


def plot_exp2(results, output_dir, terrain_type, difficulty):
    if results is None:
        return

    # All Δt histogram + per-type subplots
    types_with_data = [k for k in results if k != "all" and len(results[k]) > 0]
    n_plots = 1 + len(types_with_data)
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4.5), squeeze=False)

    # Overall
    ax = axes[0, 0]
    all_dt = results["all"]
    ax.hist(all_dt, bins=30, density=True, alpha=0.7, color="#3498db", edgecolor="white")
    ax.axvline(all_dt.mean(), color='red', linestyle='--', linewidth=1.5)
    ax.axvline(0, color='black', linestyle=':', linewidth=1, alpha=0.5)
    ax.set_xlabel("Δt = t_commit − t_event")
    ax.set_ylabel("Density")
    ax.set_title(f"All (N={len(all_dt)}, μ={all_dt.mean():.1f}, σ={all_dt.std():.1f})",
                 fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.3)

    # Per type
    for i, etype in enumerate(types_with_data):
        ax = axes[0, i + 1]
        dt = results[etype]
        ax.hist(dt, bins=25, density=True, alpha=0.7, color="#e74c3c", edgecolor="white")
        ax.axvline(dt.mean(), color='black', linestyle='--', linewidth=1.5)
        ax.set_xlabel("Δt")
        ax.set_title(f"{etype}\n(N={len(dt)}, μ={dt.mean():.1f}, σ={dt.std():.1f})",
                     fontsize=9, fontweight="bold")
        ax.grid(True, alpha=0.3)

    plt.suptitle(f"Commitment-Time Variability — {terrain_type} d={difficulty:.2f}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    p = os.path.join(output_dir, "commit_time_variability.png")
    plt.savefig(p, dpi=150)
    plt.close()
    print(f"[SAVED] {p}")


def plot_exp3(results, output_dir, terrain_type, difficulty):
    if results is None:
        return

    cats_with_data = [c for c in ["transition", "precommitted", "no-commit"]
                      if results.get(c, {}).get("n", 0) > 0]
    if not cats_with_data:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    cat_colors = {"transition": "#27ae60", "precommitted": "#f39c12", "no-commit": "#e74c3c"}

    # 1) Proportion pie
    ax = axes[0]
    sizes = [results[c]["n"] for c in cats_with_data]
    colors = [cat_colors[c] for c in cats_with_data]
    ax.pie(sizes, labels=cats_with_data, colors=colors, autopct='%1.1f%%',
           startangle=90, textprops={'fontsize': 10})
    ax.set_title("Event Categories", fontsize=11, fontweight="bold")

    # 2) Action jitter comparison
    ax = axes[1]
    vals = [results[c]["mean_action_jitter"] for c in cats_with_data]
    bars = ax.bar(cats_with_data, vals, color=colors, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.02,
                f"{val:.3f}", ha='center', fontsize=9, fontweight='bold')
    ax.set_ylabel("Mean ||Δaction|| (jitter)")
    ax.set_title("Action Jitter", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3, axis='y')

    # 3) Event strength comparison
    ax = axes[2]
    vals = [results[c]["mean_event_strength"] for c in cats_with_data]
    bars = ax.bar(cats_with_data, vals, color=colors, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.02,
                f"{val:.3f}", ha='center', fontsize=9, fontweight='bold')
    ax.set_ylabel("Mean event strength")
    ax.set_title("Stronger → Transition?", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle(f"Event Outcome Categories — {terrain_type} d={difficulty:.2f}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    p = os.path.join(output_dir, "event_outcome_categories.png")
    plt.savefig(p, dpi=150)
    plt.close()
    print(f"[SAVED] {p}")


# ================================================================
# Main
# ================================================================
def main():
    terrain_type = args_cli.terrain_type
    difficulty = max(0.0, min(1.0, args_cli.difficulty))
    W = args_cli.W

    print(f"\n{'='*65}")
    print(f"  nTc COMMITMENT ANALYSIS (Event-Local)")
    print(f"  Terrain: {terrain_type} | Difficulty: {difficulty:.2f} | W={W}")
    print(f"{'='*65}")

    if terrain_type not in TERRAIN_TYPE_CFGS:
        raise ValueError(f"Unknown terrain type: {terrain_type}")

    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric, entry_point_key="play_env_cfg_entry_point",
    )

    if hasattr(env_cfg, 'curriculum'):
        env_cfg.curriculum = None

    if hasattr(env_cfg, 'scene') and hasattr(env_cfg.scene, 'terrain'):
        tcfg = env_cfg.scene.terrain
        tcfg.max_init_terrain_level = None
        from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
        tcfg.terrain_generator = TerrainGeneratorCfg(
            size=(16.0, 16.0), border_width=20.0,
            num_rows=8, num_cols=8,
            horizontal_scale=0.1, vertical_scale=0.005, slope_threshold=0.75,
            use_cache=False, curriculum=True,
            difficulty_range=(difficulty, difficulty),
            sub_terrains=_build_sub_terrains(terrain_type),
        )

    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run,
                                          agent_cfg.load_checkpoint)

    env = gym.make(args_cli.task, cfg=env_cfg)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"\n[INFO] Loading: {resume_path}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)

    policy = runner.alg.policy
    policy.eval()
    if hasattr(policy, 'init_neuro_states'):
        policy.init_neuro_states(env.unwrapped.num_envs, agent_cfg.device)

    output_dir = os.path.join(args_cli.output_dir, terrain_type)
    os.makedirs(output_dir, exist_ok=True)

    # ========================================
    # Phase 1: Collect rollout
    # ========================================
    print(f"\n[Phase 1] Collecting {args_cli.steps} steps "
          f"across {env.unwrapped.num_envs} envs...")
    t0 = time.time()
    ts, resets = collect_rollout(env, policy, args_cli.steps)
    print(f"  Done in {time.time() - t0:.1f}s. Resets: {len(resets)}")

    # α diagnostics
    all_alpha = ts["alpha"].flatten()
    print(f"\n[α diagnostics] min={all_alpha.min():.6f}, max={all_alpha.max():.6f}, "
          f"mean={all_alpha.mean():.4f}, std={all_alpha.std():.4f}")
    for p in [1, 5, 10, 20, 50, 80, 90, 95, 99]:
        print(f"  P{p:>2} = {np.percentile(all_alpha, p):.6f}")

    fig_h, ax_h = plt.subplots(figsize=(8, 4))
    ax_h.hist(all_alpha, bins=100, density=True, alpha=0.7, color="#3498db")
    ax_h.set_xlabel("α"); ax_h.set_ylabel("Density")
    ax_h.set_title(f"α Distribution — {terrain_type} d={difficulty:.2f}")
    ax_h.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, "alpha_histogram.png"), dpi=150)
    plt.close()

    # ========================================
    # Phase 2: Detect events
    # ========================================
    print(f"\n[Phase 2] Detecting external events...")
    all_events = detect_external_events(ts, resets)

    # ========================================
    # Phase 3-5: Run per event type + combined
    # ========================================
    event_types = ["scan_discontinuity", "action_correction"]
    run_configs = []
    for etype in event_types:
        subset = [e for e in all_events if e["type"] == etype]
        if subset:
            run_configs.append((etype, subset))
    run_configs.append(("all_events", all_events))

    for run_label, events_subset in run_configs:
        run_dir = os.path.join(output_dir, run_label)
        os.makedirs(run_dir, exist_ok=True)

        print(f"\n{'='*65}")
        print(f"  === {run_label.upper()} ({len(events_subset)} events) ===")
        print(f"{'='*65}")

        classified, cats, alpha_high, alpha_low = classify_events(
            events_subset, ts, resets)

        print(f"\n  Exp 1: Post-commit sensitivity S(τ)...")
        res1 = exp1_sensitivity(policy, ts, cats, resets, W=W)
        plot_exp1(res1, run_dir, terrain_type, difficulty)

        print(f"\n  Exp 2: Commitment-time variability...")
        res2 = exp2_variability(cats)
        plot_exp2(res2, run_dir, terrain_type, difficulty)

        print(f"\n  Exp 3: Event outcome categories...")
        res3 = exp3_categories(classified, cats)
        plot_exp3(res3, run_dir, terrain_type, difficulty)

        print(f"  → {run_dir}/")

    print(f"\n{'='*65}")
    print(f"  All outputs → {output_dir}/")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
    simulation_app.close()
