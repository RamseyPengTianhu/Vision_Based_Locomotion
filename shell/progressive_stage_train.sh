#!/usr/bin/env bash
#
# Progressive Neuro Stage Training (Stage 2 → 3 → 4)
#
# Resumes from Stage 1 checkpoint and trains through all remaining stages.
# Each stage auto-modifies NEURO_STAGE in rsl_rl_ppo_cfg.py before launching.
#
# Usage:
#   bash shell/progressive_stage_train.sh
#

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
CFG_FILE="${REPO_ROOT}/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/agents/rsl_rl_ppo_cfg.py"
EXPERIMENT_DIR="${REPO_ROOT}/logs/rsl_rl/neuro_teacher"
TASK="Unitree-G1-29dof-Neuro-Teacher"
MAX_ITER=7500

# Stage 1 checkpoint (base for all subsequent stages)
STAGE1_RUN="2026-04-04_23-52-52_stage1_learned_commitment"
STAGE1_CKPT="model_15000.pt"

cd "${REPO_ROOT}"

# Helper: set NEURO_STAGE in config
set_stage() {
    local stage=$1
    sed -i "s/^NEURO_STAGE = [0-9]*/NEURO_STAGE = ${stage}/" "${CFG_FILE}"
    echo "  → Set NEURO_STAGE = ${stage} in rsl_rl_ppo_cfg.py"
}

# Helper: set max_iterations in config
set_max_iter() {
    local iters=$1
    sed -i "s/max_iterations = [0-9]*/max_iterations = ${iters}/" "${CFG_FILE}"
    echo "  → Set max_iterations = ${iters}"
}

# Helper: find latest run dir matching a pattern
find_latest_run() {
    local pattern=$1
    ls -td "${EXPERIMENT_DIR}"/*${pattern}* 2>/dev/null | head -n 1 | xargs -r basename
}

# Helper: find latest checkpoint in a run directory
find_latest_ckpt() {
    local run_dir=$1
    ls -t "${EXPERIMENT_DIR}/${run_dir}"/model_*.pt 2>/dev/null | head -n 1 | xargs -r basename
}

# ── Stage 2: Structural losses ──────────────────────────────────────
echo ""
echo "════════════════════════════════════════════════════════════════"
echo " Stage 2: Structural losses (L_orth + L_tau + L_gate_ent)"
echo " Resuming from: ${STAGE1_RUN}/${STAGE1_CKPT}"
echo "════════════════════════════════════════════════════════════════"

set_stage 2
set_max_iter ${MAX_ITER}

python scripts/rsl_rl/train.py --headless \
    --task "${TASK}" \
    --run_name stage2_structural \
    --resume \
    --load_run "${STAGE1_RUN}" \
    --checkpoint "${STAGE1_CKPT}"

# Resolve Stage 2 checkpoint
STAGE2_RUN="$(find_latest_run stage2_structural)"
STAGE2_CKPT="$(find_latest_ckpt "${STAGE2_RUN}")"

if [[ -z "${STAGE2_RUN}" || -z "${STAGE2_CKPT}" ]]; then
    echo "ERROR: Failed to resolve Stage 2 checkpoint"
    exit 1
fi
echo "  → Stage 2 done: ${STAGE2_RUN}/${STAGE2_CKPT}"

# ── Stage 3: Persistent z_acc + learnable temperature ───────────────
echo ""
echo "════════════════════════════════════════════════════════════════"
echo " Stage 3: Persistent z_acc + learnable temperature"
echo " Resuming from: ${STAGE2_RUN}/${STAGE2_CKPT}"
echo "════════════════════════════════════════════════════════════════"

set_stage 3
set_max_iter ${MAX_ITER}

python scripts/rsl_rl/train.py --headless \
    --task "${TASK}" \
    --run_name stage3_persistent_zacc \
    --resume \
    --load_run "${STAGE2_RUN}" \
    --checkpoint "${STAGE2_CKPT}"

# Resolve Stage 3 checkpoint
STAGE3_RUN="$(find_latest_run stage3_persistent_zacc)"
STAGE3_CKPT="$(find_latest_ckpt "${STAGE3_RUN}")"

if [[ -z "${STAGE3_RUN}" || -z "${STAGE3_CKPT}" ]]; then
    echo "ERROR: Failed to resolve Stage 3 checkpoint"
    exit 1
fi
echo "  → Stage 3 done: ${STAGE3_RUN}/${STAGE3_CKPT}"

# ── Stage 4: z_acc collapse (soft, coef=0.5) ────────────────────────
echo ""
echo "════════════════════════════════════════════════════════════════"
echo " Stage 4: z_acc collapse (soft continuous, coef=0.5)"
echo " Resuming from: ${STAGE3_RUN}/${STAGE3_CKPT}"
echo "════════════════════════════════════════════════════════════════"

set_stage 4
set_max_iter ${MAX_ITER}

python scripts/rsl_rl/train.py --headless \
    --task "${TASK}" \
    --run_name stage4_zacc_collapse \
    --resume \
    --load_run "${STAGE3_RUN}" \
    --checkpoint "${STAGE3_CKPT}"

echo ""
echo "════════════════════════════════════════════════════════════════"
echo " All stages complete!"
echo "════════════════════════════════════════════════════════════════"
