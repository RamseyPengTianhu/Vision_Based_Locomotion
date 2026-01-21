
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step-Velocity Probe: plotting & metrics (single file).
- Single-file alignment check plot (cmd_pre vs base_vx, phase highlight)
- Multi-run overlay plot (baseline/action/mov)
- Quick metrics: Pause-FPR / Latency / Overshoot (until-settle)
- Actions: single-file trajectory (+ ||Δaction||_2), overlay, smoothness metrics

This script is robust to your current npz schema:
  step, cmd_vx_pre/cmd_vx_post/cmd_vx, base_vx_world/base_vx_yaw/base_vx,
  phase, alpha_env/alpha_cmd, actions

Usage examples:
  python scripts/rsl_rl/plot.py single  --npz logs/rsl_rl/data/baseline.npz --env 0
  python scripts/rsl_rl/plot.py overlay --baseline baseline.npz --action actions.npz --mov mov.npz --env 0
  python scripts/rsl_rl/plot.py metrics --baseline baseline.npz --action actions.npz --mov mov.npz --env 0
  python scripts/rsl_rl/plot.py metrics --baseline baseline.npz --action actions.npz --mov mov.npz --env 0 --split --csv step_metrics.csv
  python scripts/rsl_rl/plot.py action-single  --npz mov.npz --env 0 --joints 0 1 2 3 --norm
  python scripts/rsl_rl/plot.py action-overlay --baseline baseline.npz --action actions.npz --mov mov.npz --env 0 --pause-only
  python scripts/rsl_rl/plot.py action-metrics --baseline baseline.npz --action actions.npz --mov mov.npz --env 0
"""

import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Optional, Tuple, List


# ------------------------
# Common loaders & helpers
# ------------------------
def _load_arrays(path: str) -> Dict[str, np.ndarray]:
    d = np.load(path)
    return {k: d[k] for k in d.files}


def _select_step(D: Dict[str, np.ndarray]) -> np.ndarray:
    if "step" in D:
        return D["step"]
    T = len(next(iter(D.values())))
    return np.arange(T)


def _select_cmd(D: Dict[str, np.ndarray], env_idx: int) -> np.ndarray:
    """Prefer cmd_vx_pre -> cmd_vx_post -> cmd_vx (legacy)."""
    if "cmd_vx_pre" in D:
        return D["cmd_vx_pre"][:, env_idx]
    if "cmd_vx_post" in D:
        return D["cmd_vx_post"][:, env_idx]
    if "cmd_vx" in D:  # legacy
        return D["cmd_vx"][:, env_idx]
    raise KeyError("No 'cmd_vx_pre'/'cmd_vx_post'/'cmd_vx' in npz.")


def _select_vx(D: Dict[str, np.ndarray], env_idx: int) -> np.ndarray:
    """Prefer yaw-frame if present; else world; else legacy 'base_vx'."""
    if "base_vx_yaw" in D:
        return D["base_vx_yaw"][:, env_idx]
    if "base_vx_world" in D:
        return D["base_vx_world"][:, env_idx]
    if "base_vx" in D:  # legacy
        return D["base_vx"][:, env_idx]
    raise KeyError("No 'base_vx_yaw'/'base_vx_world'/'base_vx' in npz.")


def _select_phase(D: Dict[str, np.ndarray], env_idx: int) -> Optional[np.ndarray]:
    return D["phase"][:, env_idx] if "phase" in D else None


def _select_actions(D: Dict[str, np.ndarray], env_idx: int) -> np.ndarray:
    """Return [T, act_dim] from logged actions [T, B, act_dim]."""
    if "actions" not in D:
        raise KeyError("No 'actions' array in npz (log['actions']).")
    A = D["actions"]
    if A.ndim != 3:
        raise ValueError(f"'actions' must be [T, B, act_dim], got {A.shape}")
    return A[:, env_idx, :]


def _highlight_pause(ax: plt.Axes, step: np.ndarray, phase: Optional[np.ndarray]):
    """Shade regions where phase==1 (pause)."""
    if phase is None:
        return
    mask = (phase == 1)
    i = 0
    N = len(step)
    while i < N:
        if mask[i]:
            j = i
            while j < N and mask[j]:
                j += 1
            ax.axvspan(step[i], step[j - 1], color="k", alpha=0.06)
            i = j
        else:
            i += 1


# ------------------------
# Step detection & windows
# ------------------------
def _detect_step_indices(cmd: np.ndarray, th: float = 0.15, merge_win: int = 10) -> np.ndarray:
    """Detect step times where |Δcmd| >= th; merge near events within merge_win."""
    d = np.diff(cmd, prepend=cmd[0])
    idx = np.where(np.abs(d) >= th)[0]
    merged, last = [], -9999
    for i in idx:
        if i - last > merge_win:
            merged.append(i)
            last = i
    return np.array(merged, dtype=int)


def _pause_windows(cmd: np.ndarray, phase: Optional[np.ndarray], eps_cmd: float = 0.02) -> List[Tuple[int, int]]:
    """Return list of [a,b] pause intervals."""
    if phase is not None:
        pauses, i, N = [], 0, len(phase)
        while i < N:
            if phase[i] == 1:
                j = i
                while j < N and phase[j] == 1:
                    j += 1
                pauses.append((i, j - 1))
                i = j
            else:
                i += 1
        return pauses
    # fallback: |cmd| < eps_cmd
    mask = np.abs(cmd) < eps_cmd
    pauses, i, N = [], 0, len(mask)
    while i < N:
        if mask[i]:
            j = i
            while j < N and mask[j]:
                j += 1
            pauses.append((i, j - 1))
            i = j
        else:
            i += 1
    return pauses


# ------------------------
# Metrics primitives
# ------------------------
def _latency(cmd: np.ndarray, vel: np.ndarray, k: int,
             hit_ratio: float = 0.9, eps_cmd: float = 0.02, eps_vel: float = 0.03) -> float:
    """Latency (steps) from step k until velocity reaches 90% target (or <= eps_vel if target≈0)."""
    target = cmd[min(k + 1, len(cmd) - 1)]
    M = abs(target)
    cond = (lambda x: abs(x) <= eps_vel) if M < eps_cmd else (lambda x: abs(x) >= hit_ratio * M)
    for t in range(k, len(vel)):
        if cond(vel[t]):
            return float(t - k)
    return float("nan")


def _overshoot_until_settle(cmd: np.ndarray, vel: np.ndarray, k: int,
                            hit_ratio: float = 0.9, eps_cmd: float = 0.02, eps_vel: float = 0.03,
                            max_win: int = 300) -> float:
    """Overshoot measured until settling time (or max_win), not a fixed window."""
    target = cmd[min(k + 1, len(cmd) - 1)]
    M = abs(target)
    cond = (lambda x: abs(x) <= eps_vel) if M < eps_cmd else (lambda x: abs(x) >= hit_ratio * M)
    end = min(len(vel), k + max_win)
    t_settle = end
    for t in range(k, end):
        if cond(vel[t]):
            t_settle = t
            break
    gap = np.abs(vel[k:t_settle + 1]) - np.abs(cmd[k:t_settle + 1])
    return float(np.max(gap)) if len(gap) > 0 else float("nan")


def _pause_fpr(cmd: np.ndarray, vel: np.ndarray, phase: Optional[np.ndarray],
               eps_cmd: float = 0.02, eps_vel: float = 0.03) -> float:
    """False movement rate in pause windows."""
    pauses = _pause_windows(cmd, phase, eps_cmd=eps_cmd)
    vals = []
    for a, b in pauses:
        if b > a:
            vals.append(float(np.mean(np.abs(vel[a:b + 1]) > eps_vel)))
    return float(np.mean(vals)) if vals else float("nan")


# ------------------------
# 1) Single-file plot
# ------------------------
def plot_single(npz_path: str, env_idx: int):
    D = _load_arrays(npz_path)
    step = _select_step(D)
    cmd = _select_cmd(D, env_idx)
    vx = _select_vx(D, env_idx)
    phase = _select_phase(D, env_idx)
    ae = D["alpha_env"][:, env_idx] if "alpha_env" in D else None
    ac = D["alpha_cmd"][:, env_idx] if "alpha_cmd" in D else None

    fig, ax1 = plt.subplots(figsize=(12, 4))
    ax1.plot(step, cmd, "k--", lw=2, label="cmd_vx (pre)")
    ax1.plot(step, vx, color="#2F80ED", lw=1.8, label="base_vx")
    ax1.set_xlabel("step")
    ax1.set_ylabel("m/s")
    ax1.grid(ls="--", alpha=0.3)
    ax1.legend(loc="upper left")
    _highlight_pause(ax1, step, phase)

    if (ae is not None) or (ac is not None):
        ax2 = ax1.twinx()
        if ae is not None:
            ax2.plot(step, ae, color="#27AE60", alpha=0.85, label="alpha_env")
        if ac is not None:
            ax2.plot(step, ac, color="#9B51E0", alpha=0.85, label="alpha_cmd")
        ax2.set_ylim(0, 1.05)
        ax2.set_ylabel("alpha")
        ax2.legend(loc="upper right")

    plt.title(f"Step-Velocity Probe (env={env_idx})")
    plt.tight_layout()
    plt.show()


# ------------------------
# 2) Multi-run overlay plot
# ------------------------
def _load_for_overlay(path: str, env_idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    D = _load_arrays(path)
    return _select_step(D), _select_cmd(D, env_idx), _select_vx(D, env_idx), _select_phase(D, env_idx)


def plot_overlay(baseline_npz: str, action_npz: str, mov_npz: str, env_idx: int):
    runs = {
        "baseline": (baseline_npz, "#F2C94C"),
        "action": (action_npz, "#9B51E0"),
        "mov": (mov_npz, "#27AE60"),
    }
    s0, cmd0, _, ph0 = _load_for_overlay(baseline_npz, env_idx)

    plt.figure(figsize=(12, 4))
    plt.plot(s0, cmd0, "k--", lw=2, label="cmd_vx (pre)")
    for name, (p, color) in runs.items():
        s, _, vx, _ = _load_for_overlay(p, env_idx)
        plt.plot(s, vx, color=color, lw=1.8, label=name)
    _highlight_pause(plt.gca(), s0, ph0)

    plt.title(f"Step-Velocity Probe (env={env_idx})")
    plt.xlabel("step")
    plt.ylabel("m/s")
    plt.grid(ls="--", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ------------------------
# 3) Quick metrics (mean)
# ------------------------
def _step_type(cmd_prev: float, cmd_next: float, eps_cmd: float = 0.02) -> str:
    """Categorize step: to_zero / from_zero / reverse / increase / decrease."""
    p, n = cmd_prev, cmd_next
    if abs(n) < eps_cmd and abs(p) >= eps_cmd:
        return "to_zero"
    if abs(p) < eps_cmd and abs(n) >= eps_cmd:
        return "from_zero"
    if p * n < 0:
        return "reverse"
    return "increase" if abs(n) > abs(p) else "decrease"


def summarize_one(npz_path: str, env_idx: int,
                  eps_cmd: float = 0.02, eps_vel: float = 0.03,
                  hit_ratio: float = 0.9, th_dcmd: float = 0.15,
                  merge_win: int = 10, max_win: int = 300,
                  split: bool = False) -> Dict[str, float]:
    D = _load_arrays(npz_path)
    step = _select_step(D)
    cmd = _select_cmd(D, env_idx)
    vel = _select_vx(D, env_idx)
    phase = _select_phase(D, env_idx)

    K = _detect_step_indices(cmd, th=th_dcmd, merge_win=merge_win)

    # per-step metrics
    rows = []
    for k in K:
        lat = _latency(cmd, vel, k, hit_ratio=hit_ratio, eps_cmd=eps_cmd, eps_vel=eps_vel)
        ovr = _overshoot_until_settle(cmd, vel, k, hit_ratio=hit_ratio, eps_cmd=eps_cmd, eps_vel=eps_vel, max_win=max_win)
        stype = _step_type(cmd[max(k - 1, 0)], cmd[min(k + 1, len(cmd) - 1)], eps_cmd=eps_cmd)
        rows.append({"k": k, "lat": lat, "ovr": ovr, "type": stype})

    # aggregate
    out = {
        "n_steps": len(rows),
        "lat_mean": float(np.nanmean([r["lat"] for r in rows])) if rows else float("nan"),
        "ovr_mean": float(np.nanmean([r["ovr"] for r in rows])) if rows else float("nan"),
        "pause_fpr": _pause_fpr(cmd, vel, phase, eps_cmd=eps_cmd, eps_vel=eps_vel),
    }

    if split and rows:
        cats = ["to_zero", "from_zero", "reverse", "increase", "decrease"]
        for c in cats:
            sel = [r for r in rows if r["type"] == c]
            if sel:
                out[f"lat_mean/{c}"] = float(np.nanmean([r["lat"] for r in sel]))
                out[f"ovr_mean/{c}"] = float(np.nanmean([r["ovr"] for r in sel]))
            else:
                out[f"lat_mean/{c}"] = float("nan")
                out[f"ovr_mean/{c}"] = float("nan")

    return out


def print_metrics(baseline_npz: str, action_npz: str, mov_npz: str, env_idx: int,
                  eps_cmd: float, eps_vel: float, hit_ratio: float,
                  th_dcmd: float, merge_win: int, max_win: int,
                  split: bool = False, csv_path: Optional[str] = None):
    res = {
        "baseline": summarize_one(baseline_npz, env_idx, eps_cmd, eps_vel, hit_ratio, th_dcmd, merge_win, max_win, split),
        "action": summarize_one(action_npz, env_idx, eps_cmd, eps_vel, hit_ratio, th_dcmd, merge_win, max_win, split),
        "mov": summarize_one(mov_npz, env_idx, eps_cmd, eps_vel, hit_ratio, th_dcmd, merge_win, max_win, split),
    }

    print("\n=== Step-Velocity Probe Metrics (env = {}) ===".format(env_idx))
    print("{:>10} | {:>6} | {:>10} | {:>10} | {:>10}".format("run", "n_step", "lat_mean", "ovr_mean", "pause_fpr"))
    print("-" * 58)
    for k in ["baseline", "action", "mov"]:
        r = res[k]
        print("{:>10} | {:>6} | {:>10.2f} | {:>10.3f} | {:>10.3f}".format(
            k, r["n_steps"], r["lat_mean"], r["ovr_mean"], r["pause_fpr"]
        ))

    if split:
        print("\n-- by step type (lat_mean / ovr_mean) --")
        cats = ["to_zero", "from_zero", "reverse", "increase", "decrease"]
        for c in cats:
            line = [c]
            for k in ["baseline", "action", "mov"]:
                r = res[k]
                lm = r.get(f"lat_mean/{c}", float("nan"))
                om = r.get(f"ovr_mean/{c}", float("nan"))
                line.append(f"{k}: {lm:.2f}/{om:.3f}")
            print("  {:>10} : {}".format(line[0], " | ".join(line[1:])))

    if csv_path:
        # Export per-run summary as CSV (wide format)
        keys = sorted({kk for r in res.values() for kk in r.keys()})
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run"] + keys)
            for k in ["baseline", "action", "mov"]:
                row = [k] + [res[k].get(kk, float("nan")) for kk in keys]
                w.writerow(row)
        print(f"\n[INFO] metrics saved to CSV: {csv_path}")


# ------------------------
# 4) Action plots & metrics
# ------------------------
def _delta_action(A: np.ndarray) -> np.ndarray:
    return np.diff(A, axis=0)  # [T-1, act_dim]


def _pause_pair_mask(phase: np.ndarray) -> Optional[np.ndarray]:
    if phase is None:
        return None
    p = (phase == 1).astype(bool)
    return p[1:] & p[:-1]


def plot_action_single(npz_path: str, env_idx: int, joints: Optional[List[int]], show_norm: bool):
    D = _load_arrays(npz_path)
    step = _select_step(D)
    phase = _select_phase(D, env_idx)
    A = _select_actions(D, env_idx)            # [T, act_dim]
    dA = _delta_action(A)                      # [T-1, act_dim]
    tA, tdA = step, step[1:]

    act_dim = A.shape[1]
    sel = joints if (joints and len(joints) > 0) else list(range(min(6, act_dim)))
    sel = [j for j in sel if 0 <= j < act_dim]
    if not sel:
        raise ValueError(f"No valid joint indices in {joints}, act_dim={act_dim}")

    nrow = 2 if show_norm else 1
    fig, axes = plt.subplots(nrow, 1, figsize=(12, 3.5 * nrow), sharex=False)
    if nrow == 1:
        axes = [axes]

    ax = axes[0]
    for j in sel:
        ax.plot(tA, A[:, j], lw=1.2, label=f"joint {j}")
    ax.set_ylabel("action (joint target)")
    ax.set_title(f"Actions (env={env_idx})")
    ax.grid(ls="--", alpha=0.3)
    ax.legend(ncol=min(3, len(sel)))
    _highlight_pause(ax, step, phase)

    if show_norm:
        ax2 = axes[1]
        norm = np.linalg.norm(dA, axis=1)  # [T-1]
        ax2.plot(tdA, norm, color="#EB5757", lw=1.4, label="||Δaction||_2")
        ax2.set_xlabel("step")
        ax2.set_ylabel("L2 norm")
        ax2.grid(ls="--", alpha=0.3)
        ax2.legend(loc="upper right")
        _highlight_pause(ax2, tdA, phase[1:] if phase is not None else None)

    plt.tight_layout()
    plt.show()


def plot_action_overlay(baseline_npz: str, action_npz: str, mov_npz: str, env_idx: int, pause_only: bool):
    runs = {
        "baseline": (baseline_npz, "#F2C94C"),
        "action": (action_npz, "#9B51E0"),
        "mov": (mov_npz, "#27AE60"),
    }
    plt.figure(figsize=(12, 4))
    for name, (path, color) in runs.items():
        D = _load_arrays(path)
        st = _select_step(D)
        ph = _select_phase(D, env_idx)
        A = _select_actions(D, env_idx)
        dA = _delta_action(A)
        tdA = st[1:]
        norm = np.linalg.norm(dA, axis=1)
        if pause_only and ph is not None:
            mask = _pause_pair_mask(ph)
            norm = np.where(mask, norm, np.nan)
        plt.plot(tdA, norm, color=color, lw=1.4, label=name)
    plt.title(f"Δaction L2 overlay (env={env_idx})" + (" [pause only]" if pause_only else ""))
    plt.xlabel("step")
    plt.ylabel("||Δaction||_2")
    plt.grid(ls="--", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def _smoothness_stats(npz_path: str, env_idx: int, pause_only: bool) -> Dict[str, float]:
    D = _load_arrays(npz_path)
    st = _select_step(D)
    ph = _select_phase(D, env_idx)
    A = _select_actions(D, env_idx)
    dA = _delta_action(A)
    if pause_only and ph is not None:
        mask = _pause_pair_mask(ph)
        dA = dA[mask]
    if dA.size == 0:
        sm = float("nan")
    else:
        sm = float(np.mean(np.sum(dA * dA, axis=1)))  # E[||Δa||^2]
    return {"smoothness": sm}


def print_action_metrics(baseline_npz: str, action_npz: str, mov_npz: str, env_idx: int, pause_only: bool):
    res = {}
    for name, path in {"baseline": baseline_npz, "action": action_npz, "mov": mov_npz}.items():
        res[name] = _smoothness_stats(path, env_idx, pause_only=pause_only)

    print("\n=== Action Smoothness (env = {}, {} ) ===".format(
        env_idx, "pause only" if pause_only else "full sequence"))
    print("{:>10} | {:>22}".format("run", "smoothness (E||Δa||^2)"))
    print("-" * 38)
    for k in ["baseline", "action", "mov"]:
        v = res[k]["smoothness"]
        print("{:>10} | {:>22.6f}".format(k, v if not np.isnan(v) else float("nan")))


# ------------------------
# CLI
# ------------------------
def main():
    p = argparse.ArgumentParser(description="Step-Velocity Probe plotting & metrics")
    sub = p.add_subparsers(dest="cmd", required=True)

    # single-file plot
    ps = sub.add_parser("single", help="single-file alignment check plot")
    ps.add_argument("--npz", type=str, required=True, help="path to npz file")
    ps.add_argument("--env", type=int, default=0, help="env index to visualize")

    # overlay plot
    po = sub.add_parser("overlay", help="overlay plot of baseline/action/mov")
    po.add_argument("--baseline", type=str, required=True)
    po.add_argument("--action", type=str, required=True)
    po.add_argument("--mov", type=str, required=True)
    po.add_argument("--env", type=int, default=0)

    # metrics
    pm = sub.add_parser("metrics", help="quick metrics for baseline/action/mov")
    pm.add_argument("--baseline", type=str, required=True)
    pm.add_argument("--action", type=str, required=True)
    pm.add_argument("--mov", type=str, required=True)
    pm.add_argument("--env", type=int, default=0)
    # thresholds / params
    pm.add_argument("--eps-cmd", type=float, default=0.02)
    pm.add_argument("--eps-vel", type=float, default=0.03)
    pm.add_argument("--hit-ratio", type=float, default=0.9)
    pm.add_argument("--th-dcmd", type=float, default=0.15)
    pm.add_argument("--merge-win", type=int, default=10)
    pm.add_argument("--max-win", type=int, default=300)
    pm.add_argument("--split", action="store_true", help="report per-step-type means")
    pm.add_argument("--csv", type=str, default=None, help="export summary CSV")

    # action-single
    pa = sub.add_parser("action-single", help="plot actions for a single run")
    pa.add_argument("--npz", type=str, required=True)
    pa.add_argument("--env", type=int, default=0)
    pa.add_argument("--joints", type=int, nargs="*", default=None, help="joint indices to plot")
    pa.add_argument("--norm", action="store_true", help="also plot ||Δaction||_2")

    # action-overlay
    poa = sub.add_parser("action-overlay", help="overlay Δaction L2 for baseline/action/mov")
    poa.add_argument("--baseline", type=str, required=True)
    poa.add_argument("--action", type=str, required=True)
    poa.add_argument("--mov", type=str, required=True)
    poa.add_argument("--env", type=int, default=0)
    poa.add_argument("--pause-only", action="store_true", help="plot only in pause windows")

    # action-metrics
    pam = sub.add_parser("action-metrics", help="print smoothness metrics for baseline/action/mov")
    pam.add_argument("--baseline", type=str, required=True)
    pam.add_argument("--action", type=str, required=True)
    pam.add_argument("--mov", type=str, required=True)
    pam.add_argument("--env", type=int, default=0)
    pam.add_argument("--pause-only", action="store_true", help="metrics only in pause windows")

    args = p.parse_args()

    if args.cmd == "single":
        plot_single(args.npz, args.env)
    elif args.cmd == "overlay":
        plot_overlay(args.baseline, args.action, args.mov, args.env)
    elif args.cmd == "metrics":
        print_metrics(args.baseline, args.action, args.mov, args.env,
                      eps_cmd=args.eps_cmd, eps_vel=args.eps_vel, hit_ratio=args.hit_ratio,
                      th_dcmd=args.th_dcmd, merge_win=args.merge_win, max_win=args.max_win,
                      split=args.split, csv_path=args.csv)
    elif args.cmd == "action-single":
        plot_action_single(args.npz, args.env, args.joints, args.norm)
    elif args.cmd == "action-overlay":
        plot_action_overlay(args.baseline, args.action, args.mov, args.env, args.pause_only)
    elif args.cmd == "action-metrics":
        print_action_metrics(args.baseline, args.action, args.mov, args.env, args.pause_only)
    else:
        raise ValueError("Unknown subcommand")


if __name__ == "__main__":
    main()
