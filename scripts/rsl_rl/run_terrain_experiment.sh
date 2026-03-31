#!/bin/bash
# ============================================================
# Batch Terrain-Adaptive Commitment Experiment
# ============================================================
# Tests 7 difficulty levels × multiple terrain types.
# Each run produces α time-series, metric distributions, and
# summary statistics in logs/terrain_timeseries/<terrain_type>/
#
# Usage:
#   bash scripts/rsl_rl/run_terrain_experiment.sh <CHECKPOINT_PATH>
#
# Example:
#   bash scripts/rsl_rl/run_terrain_experiment.sh \
#     logs/rsl_rl/neuro_teacher/2026-03-23_22-23-03_theory_stage3_structural/model_28498.pt
# ============================================================

set -e

CKPT="${1:?Usage: $0 <checkpoint_path>}"
TASK="Unitree-G1-29dof-Neuro-Teacher"
NUM_ENVS=100
STEPS=3000

# 7 difficulty levels: easy → hard
DIFFICULTIES=(0.0 0.15 0.3 0.5 0.7 0.85 1.0)

# Terrain types to test (pyramid_stairs auto-includes inv variant)
TERRAINS=("pyramid_stairs" "boxes" "hf_pyramid_slope")

echo "============================================================"
echo "  TERRAIN-ADAPTIVE COMMITMENT EXPERIMENT"
echo "  Checkpoint: $CKPT"
echo "  Difficulties: ${DIFFICULTIES[*]}"
echo "  Terrains: ${TERRAINS[*]}"
echo "  Envs: $NUM_ENVS | Steps: $STEPS"
echo "============================================================"

for TERRAIN in "${TERRAINS[@]}"; do
    for DIFF in "${DIFFICULTIES[@]}"; do
        echo ""
        echo ">>> Running: terrain=$TERRAIN  difficulty=$DIFF"
        echo "-----------------------------------------------------------"
        python scripts/rsl_rl/terrain_timeseries.py \
            --task "$TASK" \
            --checkpoint "$CKPT" \
            --terrain_type "$TERRAIN" \
            --difficulty "$DIFF" \
            --num_envs "$NUM_ENVS" \
            --steps "$STEPS" \
            --headless
        echo "<<< Done: terrain=$TERRAIN  difficulty=$DIFF"
    done
done

echo ""
echo "============================================================"
echo "  ALL EXPERIMENTS COMPLETE"
echo "  Results in: logs/terrain_timeseries/<terrain_type>/"
echo "============================================================"
echo ""
echo "Next: run the aggregation script to produce cross-difficulty plots:"
echo "  python scripts/rsl_rl/aggregate_terrain_results.py"
