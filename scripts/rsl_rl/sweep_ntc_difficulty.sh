#!/bin/bash
# Sweep nTc commitment timing across terrain types × difficulty levels
# Usage: bash scripts/rsl_rl/sweep_ntc_difficulty.sh

CKPT="logs/rsl_rl/neuro_teacher/2026-03-23_22-23-03_theory_stage3_structural/model_28498.pt"
TASK="Unitree-G1-29dof-Neuro-Teacher"
NUM_ENVS=100
STEPS=3000
W=30

TERRAINS="pyramid_stairs boxes hf_pyramid_slope"
DIFFICULTIES="0.00 0.25 0.50 0.75 1.00"

LOG_DIR="logs/event_aligned_sweep"
mkdir -p "$LOG_DIR"

echo "======================================"
echo "  nTc Difficulty Sweep"
echo "  Terrains: $TERRAINS"
echo "  Difficulties: $DIFFICULTIES"
echo "======================================"

for terrain in $TERRAINS; do
  for diff in $DIFFICULTIES; do
    label="${terrain}_d${diff}"
    out_dir="$LOG_DIR/d${diff}"
    logfile="$LOG_DIR/${label}.log"
    mkdir -p "$out_dir"

    echo ""
    echo ">>> Running: $terrain d=$diff ..."

    python scripts/rsl_rl/event_aligned_analysis.py \
      --task "$TASK" \
      --checkpoint "$CKPT" \
      --terrain_type "$terrain" \
      --difficulty "$diff" \
      --num_envs "$NUM_ENVS" \
      --steps "$STEPS" \
      --W "$W" \
      --headless \
      --output_dir "$out_dir" \
      2>&1 | tee "$logfile"

    echo ">>> Done: $label"
  done
done

echo ""
echo "======================================"
echo "  All runs complete. Generating summary..."
echo "======================================"

# Parse all logs into a CSV summary
python3 << 'PYEOF'
import re, os, glob

log_dir = "logs/event_aligned_sweep"
csv_file = os.path.join(log_dir, "sweep_results.csv")

rows = []
for logfile in sorted(glob.glob(os.path.join(log_dir, "*.log"))):
    fname = os.path.basename(logfile).replace(".log", "")
    # parse terrain_d0.50 -> terrain, 0.50
    m = re.match(r"(.+)_d([\d.]+)", fname)
    if not m:
        continue
    terrain, difficulty = m.group(1), m.group(2)

    with open(logfile) as f:
        text = f.read()

    # Find ALL_EVENTS section's Exp 2 stats
    # Look for: ALL:   N=..., mean=..., std=..., CV=...
    # in the ALL_EVENTS block
    all_events_section = text.split("ALL_EVENTS")[-1] if "ALL_EVENTS" in text else text

    m_dt = re.search(r"ALL:\s+N=(\d+),\s+mean=([\d.]+),\s+std=([\d.]+),\s+CV=([\d.]+)", all_events_section)
    if m_dt:
        n_trans = m_dt.group(1)
        mean_dt = m_dt.group(2)
        std_dt = m_dt.group(3)
        cv = m_dt.group(4)
    else:
        n_trans = mean_dt = std_dt = cv = ""

    # Event classification (from ALL_EVENTS section)
    m_tr = re.findall(r"transition\s+:\s+(\d+)\s+\(([\d.]+)%\)", all_events_section)
    m_pre = re.findall(r"precommitted\s+:\s+(\d+)\s+\(([\d.]+)%\)", all_events_section)
    m_nc = re.findall(r"no-commit\s+:\s+(\d+)\s+\(([\d.]+)%\)", all_events_section)

    # Take the last match (from ALL_EVENTS section)
    n_transition = m_tr[-1][0] if m_tr else ""
    pct_transition = m_tr[-1][1] if m_tr else ""
    n_precommitted = m_pre[-1][0] if m_pre else ""
    pct_precommitted = m_pre[-1][1] if m_pre else ""
    n_nocommit = m_nc[-1][0] if m_nc else ""
    pct_nocommit = m_nc[-1][1] if m_nc else ""

    # Mean alpha
    m_alpha = re.search(r"mean=([\d.]+),\s+std=([\d.]+)", text.split("[α diagnostics]")[-1][:200]) if "[α diagnostics]" in text else None
    mean_alpha = m_alpha.group(1) if m_alpha else ""

    rows.append({
        "terrain": terrain, "difficulty": difficulty,
        "mean_alpha": mean_alpha,
        "n_transition": n_transition, "pct_transition": pct_transition,
        "n_precommitted": n_precommitted, "pct_precommitted": pct_precommitted,
        "n_nocommit": n_nocommit, "pct_nocommit": pct_nocommit,
        "mean_dt": mean_dt, "std_dt": std_dt, "cv": cv,
    })

# Write CSV
cols = ["terrain", "difficulty", "mean_alpha",
        "n_transition", "pct_transition",
        "n_precommitted", "pct_precommitted",
        "n_nocommit", "pct_nocommit",
        "mean_dt", "std_dt", "cv"]

with open(csv_file, "w") as f:
    f.write(",".join(cols) + "\n")
    for r in rows:
        f.write(",".join(str(r.get(c, "")) for c in cols) + "\n")

print(f"\n{'='*65}")
print(f"  SWEEP SUMMARY")
print(f"{'='*65}")
print(f"{'terrain':<16} {'diff':>5} {'mean_α':>7} {'trans%':>7} {'precom%':>8} {'nocom%':>7} {'Δt_mean':>8} {'CV':>5}")
print("-" * 75)
for r in rows:
    print(f"{r['terrain']:<16} {r['difficulty']:>5} {r['mean_alpha']:>7} "
          f"{r['pct_transition']:>6}% {r['pct_precommitted']:>7}% {r['pct_nocommit']:>6}% "
          f"{r['mean_dt']:>8} {r['cv']:>5}")

print(f"\nCSV: {csv_file}")
PYEOF

echo ""
echo "======================================"
echo "  Sweep complete!"
echo "  Results: $LOG_DIR/sweep_results.csv"
echo "======================================"
