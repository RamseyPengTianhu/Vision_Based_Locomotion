#!/usr/bin/env bash
# Continue from Stage 2 (PPONeuro) → Stage 3 → Stage 4
set -euo pipefail
cd /home/tianhup/unitree_rl_lab

CFG="source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/agents/rsl_rl_ppo_cfg.py"
TASK="Unitree-G1-29dof-Neuro-Teacher"
DIR="logs/rsl_rl/neuro_teacher"
DEVICE="${1:---device cuda:0}"

# Stage 2 PPONeuro checkpoint
S2_RUN="2026-04-05_13-17-31_stage2_structural_pponeuro"
S2_CKPT="model_22499.pt"

# ── Stage 3: persistent z_acc only (NO learnable temp) ──
echo "═══ Stage 3: persistent z_acc ═══"
sed -i 's/^NEURO_STAGE = [0-9]*/NEURO_STAGE = 3/' "$CFG"
sed -i 's/max_iterations = [0-9]*/max_iterations = 7500/' "$CFG"

python scripts/rsl_rl/train.py --headless ${DEVICE} \
    --task "$TASK" --run_name stage3_persistent_zacc \
    --resume --load_run "$S2_RUN" --checkpoint "$S2_CKPT"

S3_RUN="$(ls -td ${DIR}/*stage3_persistent_zacc* | head -1 | xargs basename)"
S3_CKPT="$(ls -t ${DIR}/${S3_RUN}/model_*.pt | head -1 | xargs basename)"
echo "  → Stage 3: ${S3_RUN}/${S3_CKPT}"

# ── Stage 4: collapse + learnable temperature ──
echo "═══ Stage 4: z_acc collapse + learnable temp ═══"
sed -i 's/^NEURO_STAGE = [0-9]*/NEURO_STAGE = 4/' "$CFG"
sed -i 's/max_iterations = [0-9]*/max_iterations = 7500/' "$CFG"

python scripts/rsl_rl/train.py --headless ${DEVICE} \
    --task "$TASK" --run_name stage4_zacc_collapse \
    --resume --load_run "$S3_RUN" --checkpoint "$S3_CKPT"

echo "═══ All done! ═══"
