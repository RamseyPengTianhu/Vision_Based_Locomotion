#!/usr/bin/env python3
"""
Aggregate cross-difficulty results from terrain_timeseries.py runs.

Reads all summary_*.csv files from logs/terrain_timeseries/<terrain>/
and produces comparison plots across difficulty levels.

Usage:
    python scripts/rsl_rl/aggregate_terrain_results.py
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = "logs/terrain_timeseries"
OUTPUT_DIR = os.path.join(RESULTS_DIR, "aggregate")


def load_all_results():
    """Load all summary CSVs into a list of dicts."""
    results = []
    for terrain_dir in sorted(os.listdir(RESULTS_DIR)):
        terrain_path = os.path.join(RESULTS_DIR, terrain_dir)
        if not os.path.isdir(terrain_path) or terrain_dir == "aggregate":
            continue
        for fname in sorted(os.listdir(terrain_path)):
            if fname.startswith("summary_") and fname.endswith(".csv"):
                fpath = os.path.join(terrain_path, fname)
                with open(fpath, "r") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        # Convert numeric fields
                        for key in row:
                            try:
                                row[key] = float(row[key])
                            except (ValueError, TypeError):
                                pass
                        results.append(row)
    return results


def main():
    results = load_all_results()
    if not results:
        print("[ERROR] No summary CSV files found in", RESULTS_DIR)
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Group by terrain type
    terrains = sorted(set(r["terrain_type"] for r in results))
    print(f"Found {len(results)} results across {len(terrains)} terrain types: {terrains}")

    # Print summary table
    print(f"\n{'='*90}")
    print(f"  {'Terrain':<20} {'Diff':>5} {'α':>7} {'±':>6} {'sw/1k':>7} {'α_occ':>7} {'bout':>7} {'shift':>7} {'fall%':>7} {'len':>6}")
    print(f"  {'-'*85}")
    for terrain in terrains:
        t_results = sorted([r for r in results if r["terrain_type"] == terrain],
                           key=lambda r: r["difficulty"])
        for r in t_results:
            print(f"  {terrain:<20} {r['difficulty']:>5.2f} "
                  f"{r['mean_alpha']:>7.4f} {r['std_alpha']:>6.4f} "
                  f"{r['switch_rate']:>7.2f} {r['alpha_occ']:>7.4f} "
                  f"{r['mean_bout']:>7.1f} {r['commit_shift']:>7.4f} "
                  f"{r['fall_rate_pct']:>6.1f}% {r['mean_ep_len']:>6.0f}")

    # ================================================================
    # Plot 1: α vs difficulty (one line per terrain)
    # ================================================================
    colors = plt.cm.Set1(np.linspace(0, 1, max(len(terrains), 3)))
    metrics = [
        ("mean_alpha", "std_alpha", "Mean α", "Higher = more committed"),
        ("switch_rate", "std_switch_rate", "Switch rate (/1k steps)", "Higher = more reopening"),
        ("alpha_occ", "std_alpha_occ", "High-α occupancy", "Higher = more time committed"),
        ("commit_shift", "std_commit_shift", "Commit shift ||Δm||", "Higher = larger gating corrections"),
        ("fall_rate_pct", None, "Fall rate (%)", "Higher = harder to survive"),
        ("mean_ep_len", "std_ep_len", "Episode length", "Lower = faster termination"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    axes = axes.flatten()
    for ax_idx, (metric, std_metric, ylabel, subtitle) in enumerate(metrics):
        ax = axes[ax_idx]
        for t_idx, terrain in enumerate(terrains):
            t_results = sorted([r for r in results if r["terrain_type"] == terrain],
                               key=lambda r: r["difficulty"])
            x = [r["difficulty"] for r in t_results]
            y = [r[metric] for r in t_results]
            ax.plot(x, y, marker='o', linewidth=2, markersize=7,
                    color=colors[t_idx], label=terrain)
            if std_metric and std_metric in t_results[0]:
                yerr = [r[std_metric] for r in t_results]
                ax.fill_between(x,
                                [yi - ei for yi, ei in zip(y, yerr)],
                                [yi + ei for yi, ei in zip(y, yerr)],
                                alpha=0.1, color=colors[t_idx])
        ax.set_xlabel("Difficulty", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(subtitle, fontsize=10, style='italic', color='gray')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.suptitle("Commitment Dynamics vs Terrain Difficulty\n(ActorCriticNeuro Theory Validation)",
                 fontsize=15, fontweight="bold")
    plt.tight_layout()
    fig_path = os.path.join(OUTPUT_DIR, "commitment_vs_difficulty.png")
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"\n[SAVED] {fig_path}")

    # ================================================================
    # Plot 2: Theory validation summary
    # ================================================================
    fig, axes = plt.subplots(1, len(terrains), figsize=(6 * len(terrains), 5))
    if len(terrains) == 1:
        axes = [axes]
    for t_idx, terrain in enumerate(terrains):
        ax = axes[t_idx]
        t_results = sorted([r for r in results if r["terrain_type"] == terrain],
                           key=lambda r: r["difficulty"])
        x = [r["difficulty"] for r in t_results]
        alpha = [r["mean_alpha"] for r in t_results]
        switch = [r["switch_rate"] for r in t_results]

        ax.plot(x, alpha, marker='s', linewidth=2, markersize=8,
                color="#FF6B6B", label="Mean α")
        ax2 = ax.twinx()
        ax2.plot(x, switch, marker='^', linewidth=2, markersize=8,
                 color="#4ECDC4", label="Switch rate")
        ax.set_xlabel("Difficulty", fontsize=11)
        ax.set_ylabel("Mean α", color="#FF6B6B", fontsize=11)
        ax2.set_ylabel("Switch rate (/1k)", color="#4ECDC4", fontsize=11)
        ax.set_title(terrain, fontsize=13, fontweight="bold")
        ax.grid(True, alpha=0.3)

        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=9)

    plt.suptitle("Theory: Easy → high α sustained, Hard → more switching",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    theory_path = os.path.join(OUTPUT_DIR, "theory_validation.png")
    plt.savefig(theory_path, dpi=150)
    plt.close()
    print(f"[SAVED] {theory_path}")

    print(f"\nAll aggregate outputs → {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
