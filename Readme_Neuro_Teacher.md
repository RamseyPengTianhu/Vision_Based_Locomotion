# Neuro Teacher — Theory-First Architecture Guide

> Nature 2024 preparation/execution causal separation + 2025 commitment regime shift

## 1. 架构 (ActorCriticNeuro)

```
Input: [proprio_hist (H×99), scan_hist (H×187)]

for t in 1..H:
    z_t       = height_encoder(scan_t)            # 地形编码
    h_t       = fusion_mlp([proprio_t, z_t])      # 融合嵌入
    n_t       = proj_null(h_t)                    # 64d 准备态（evidence）
    m_raw_t   = proj_mov(h_t)                     # 128d 运动意图
    q_t       = q_proj(n_t)                       # evidence sample
    z_acc     = (1-β)·z_acc + β·q_t              # 证据累积器
    α_t       = σ(gate(z_acc) / temperature)      # commitment level
    m_auto_t  = mov_auto(m_commit_{t-1})          # 自主运动续延
    m_commit  = (1-α)·m_raw + α·m_auto           # committed motor

Output: action = actor_exec([proprio_flat, m_commit])
```

### 信号流与理论映射

| 模块 | 维度 | 2024 理论映射 |
|------|------|-------------|
| `proj_null → n_t` | 64 | Preparatory / null-space dynamics |
| `proj_mov → m_raw` | 128 | Instantaneous movement intent |
| `z_acc` (persistent) | 64 | Evidence accumulator → commitment decision |
| `meta_gate → α` | 1 | Commitment variable (0=reactive, 1=committed) |
| `mov_auto` | 128→128 | Autonomous motor continuation |
| `actor_exec` | feat→29 | Final motor execution |
| `collapse_coef` | scalar | Evidence reset after commitment (Stage 4) |

### 关键参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `gate_temperature` | 1.0 | Gate sigmoid 温度 |
| `tau_target` | 0.2 | z_acc 目标时间常数 (秒) |
| `persistent_z_acc` | False | 跨步 z_acc 累积 (Stage 3+) |
| `collapse_coef` | 0.0 | α-gated z_acc 衰减 (Stage 4) |
| `force_alpha` | None | 强制 α 值 (消融用) |

---

## 2. 训练阶段

| Stage | 核心特性 | Loss | Config |
|-------|---------|------|--------|
| 0 | Baseline (force_α=0，纯 m_raw) | PPO only | `NEURO_STAGE=0` |
| 1 | Learned commitment (gate 自学) | PPO only | `NEURO_STAGE=1` |
| 2 | +Structural losses | +L_orth +L_tau +L_gate_ent | `NEURO_STAGE=2` |
| 3 | +Persistent z_acc | 同 Stage 2 | `NEURO_STAGE=3` |
| 4 | +z_acc collapse | 同 Stage 2 + collapse | `NEURO_STAGE=4` |

配置文件：`source/.../agents/rsl_rl_ppo_cfg.py` → 修改 `NEURO_STAGE`

### 训练命令

```bash
# Stage 0 — 从零
python scripts/rsl_rl/train.py --headless \
  --task Unitree-G1-29dof-Neuro-Teacher \
  --run_name theory_stage0_baseline

# Stage N — resume from Stage N-1
python scripts/rsl_rl/train.py --headless \
  --task Unitree-G1-29dof-Neuro-Teacher \
  --run_name theory_stageN_xxx \
  --resume --load_run <PREV_RUN_DIR> --checkpoint model_XXXX.pt
```

### 推理

```bash
python scripts/rsl_rl/play.py \
  --task Unitree-G1-29dof-Neuro-Teacher --num_envs 1

# 设定 checkpoint
python scripts/rsl_rl/play.py \
  --task Unitree-G1-29dof-Neuro-Teacher --num_envs 1 \
  --checkpoint <path/to/model.pt>
```

---

## 3. 消融测试 (play_ablation.py)

```bash
CKPT="logs/rsl_rl/neuro_teacher/<RUN_DIR>/model_XXXX.pt"

# 2025 核心：flat vs rough × α 对照
for TERRAIN in flat rough; do
  for ABL in normal force_alpha_0 force_alpha_1; do
    python scripts/rsl_rl/play_ablation.py --task Unitree-G1-29dof-Neuro-Teacher \
      --ablation $ABL --terrain $TERRAIN --checkpoint $CKPT --num_envs 1000 --headless
  done
done

# 2024 因果：zero_null / zero_commit / zero_potent
for ABL in zero_null zero_commit zero_potent_alpha0; do
  python scripts/rsl_rl/play_ablation.py --task Unitree-G1-29dof-Neuro-Teacher \
    --ablation $ABL --terrain rough --checkpoint $CKPT --num_envs 1000 --headless
done
```

### Gate 统计指标

| 指标 | 含义 | 预期 (rough) |
|------|------|-------------|
| mean_alpha | 平均 commitment | 0.8~0.95 |
| alpha_std | gate 波动 | > 0.1 |
| switch_count | 高/低切换次数/ep | > 5 |
| first_commit_t | 首次高 commit 时间 | < 10 steps |
| hi_commit_dwell | 高 commit 持续步数 | > 100 |
| commit_shift | ‖m_commit - m_raw‖ | > 10 |

---

## 4. 因果分离分析 (causal_analysis.py)

```bash
python scripts/rsl_rl/causal_analysis.py \
  --task Unitree-G1-29dof-Neuro-Teacher \
  --checkpoint $CKPT --num_envs 200 --steps 500 --headless
```

输出三大分析：

1. **4-point Perturbation Chain** — n_t → q_t → z_acc → feat 敏感度
2. **PCA Visualization** — n_t vs m_raw 潜空间分离图
3. **正交性指标** — PCA cos, Linear CKA, Ridge R², Functional Probe (谁预测 α)

---

## 5. 代码结构

```
rsl_rl/modules/actor_critic_neuro.py   ← 核心架构
rsl_rl/algorithms/ppo_neuro.py         ← PPO + neuro losses
rsl_rl/storage/rollout_storage.py      ← z_acc_prev buffer
scripts/rsl_rl/play_ablation.py        ← 消融推理
scripts/rsl_rl/causal_analysis.py      ← 因果分离分析
scripts/rsl_rl/terrain_timeseries.py   ← 地形×难度 commitment 分析
scripts/rsl_rl/aggregate_terrain_results.py ← 跨难度结果汇总
scripts/rsl_rl/run_terrain_experiment.sh   ← 批量实验脚本
source/.../agents/rsl_rl_ppo_cfg.py    ← Stage config
source/.../rough_env_neuro_cfg.py      ← 环境配置
```

---

## 5. 地形自适应 Commitment 分析 (terrain_timeseries.py)

固定地形类型，系统变化难度，测量 α 随难度的变化趋势。

### 单次测试

```bash
python scripts/rsl_rl/terrain_timeseries.py \
  --task Unitree-G1-29dof-Neuro-Teacher \
  --checkpoint $CKPT \
  --terrain_type pyramid_stairs \
  --difficulty 0.5 \
  --num_envs 100 --steps 3000 --headless
```

**参数**：
| 参数 | 说明 |
|------|------|
| `--terrain_type` | `pyramid_stairs`, `boxes`, `hf_pyramid_slope` 等 |
| `--difficulty` | 0.0 (最简单) ~ 1.0 (最难) |
| `--num_envs` | 并行环境数 |
| `--steps` | 采集步数 |

### 批量实验（7 难度 × 3 地形 = 21 组）

```bash
bash scripts/rsl_rl/run_terrain_experiment.sh $CKPT
```

### 汇总结果

```bash
python scripts/rsl_rl/aggregate_terrain_results.py
```

输出 `logs/terrain_timeseries/aggregate/commitment_vs_difficulty.png`

---

## 6. nTc Commitment 分析 (event_aligned_analysis.py)

Event-local commitment timing 分析。在事件（scan_discontinuity / action_correction）发生时，测量 commitment timing（Δt = t_commit − t_event）和 sensitivity drop。

### 单次测试

```bash
CKPT="logs/rsl_rl/neuro_teacher/2026-03-23_22-23-03_theory_stage3_structural/model_28498.pt"

python scripts/rsl_rl/event_aligned_analysis.py \
  --task Unitree-G1-29dof-Neuro-Teacher \
  --checkpoint $CKPT \
  --terrain_type pyramid_stairs \
  --difficulty 0.5 \
  --num_envs 100 --steps 3000 --W 30 --headless
```

**输出**：
1. **Exp 1**: Commit-aligned vs Event-aligned sensitivity S(τ) — 验证 shielding 是否 internally timed
2. **Exp 2**: Δt variability (CV) — 验证 commitment timing 不是 time-locked
3. **Exp 3**: Event outcome categories (transition / precommitted / no-commit)

### 跨地形×难度 nTc Sweep

```bash
# 3 地形 × 5 难度 = 15 组，自动汇总 CSV
bash scripts/rsl_rl/sweep_ntc_difficulty.sh
```

输出 `logs/event_aligned_sweep/sweep_results.csv`

**参数**（在脚本内修改）：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `TERRAINS` | pyramid_stairs boxes hf_pyramid_slope | 地形类型 |
| `DIFFICULTIES` | 0.00 0.25 0.50 0.75 1.00 | 难度等级 |
| `NUM_ENVS` | 100 | 并行环境数 |
| `STEPS` | 3000 | 每组采集步数 |
| `W` | 30 | sensitivity 窗口半宽 |

---

## 6.5 鲁棒性评估 (eval_neuro_compare.py)

多模型 × 多噪声等级对比评估。自动扫描噪声强度梯度，输出退化曲线和跌倒统计。

> **注意**：obs 布局为 by-term（`flatten_history_dim=True`），scan 区域从 index 495 开始。

### 完整评估（含噪声梯度）

```bash
# Stage 3/4/5 vs Baseline，200 envs × 1000 steps
python scripts/rsl_rl/eval_neuro_compare.py --headless --device cuda:1 \
  --neuro_ckpts "Stage3:<STAGE3_CKPT>,Stage4:<STAGE4_CKPT>,Stage5:<STAGE5_CKPT>" \
  --teacher_ckpt <BASELINE_CKPT> \
  --num_envs 200 --eval_steps 1000 --fixed_vx 1.0
```

### 快速单模型评估

```bash
python scripts/rsl_rl/eval_neuro_compare.py --headless --device cuda:1 \
  --neuro_ckpts "Stage3:<STAGE3_CKPT>" \
  --teacher_ckpt <BASELINE_CKPT> \
  --num_envs 50 --eval_steps 500 --fixed_vx 1.0
```

**自动测试项**：
| Challenge | 说明 |
|-----------|------|
| Ch1 | 正常条件 (vx=1.0) |
| Ch2 | 单帧 spike 噪声 |
| Ch3 × 5 | 持续噪声 std=[0.1, 0.3, 0.5, 1.0, 2.0] |
| Ch4 × 5 | Scan dropout p=[0.1, 0.3, 0.5, 0.7, 0.9] |
| Ch5 | 指令阶跃响应 (0→1.0) |
| Ch6 | 噪声恢复 (clean→noisy→clean) |

**输出**：`logs/rsl_rl/neuro_teacher/eval_comparison/comparison_<timestamp>.json`

---

## 6.6 噪声可视化 Demo (play_noise_demo.py)

7 阶段确定性挑战序列，输出带标注的视频：

```bash
# Neuro Stage3
python scripts/rsl_rl/play_noise_demo.py --headless --device cuda:1 --num_envs 2 \
  --checkpoint <STAGE3_CKPT> \
  --policy_type neuro --label "Stage3_Neuro" --dropout_prob 0.7 --seed 42


python scripts/rsl_rl/play_noise_demo.py --headless --device cuda:0 --num_envs 2 \
  --checkpoint logs/rsl_rl/neuro_teacher/2026-04-06_01-37-11_stage3_zacc_fixed/model_29998.pt \
  --policy_type neuro --label "Stage3_Neuro" --dropout_prob 0.7

# Teacher Baseline（同 seed 保证对比公平）
python scripts/rsl_rl/play_noise_demo.py --headless --device cuda:1 --num_envs 2 \
  --checkpoint <BASELINE_CKPT> \
  --policy_type teacher --label "Baseline" --dropout_prob 0.7 --seed 42


python scripts/rsl_rl/play_noise_demo.py --headless --device cuda:0 --num_envs 2 \
  --checkpoint logs/rsl_rl/g1_rough/2026-04-06_19-07-05_baseline/model_29999.pt \
  --policy_type teacher --label "Baseline" --dropout_prob 0.7
```

**输出**：`logs/rsl_rl/neuro_teacher/noise_demo/<label>.mp4`

### 合并对比视频

```bash
ffmpeg -i logs/rsl_rl/neuro_teacher/noise_demo/Stage3_Neuro.mp4 \
       -i logs/rsl_rl/neuro_teacher/noise_demo/Baseline.mp4 \
       -filter_complex hstack \
       logs/rsl_rl/neuro_teacher/noise_demo/comparison.mp4
```

---

## 7. 代码结构

```
rsl_rl/modules/actor_critic_neuro.py   ← 核心架构
rsl_rl/algorithms/ppo_neuro.py         ← PPO + neuro losses
rsl_rl/storage/rollout_storage.py      ← z_acc_prev buffer
scripts/rsl_rl/eval_neuro_compare.py   ← 鲁棒性评估（噪声梯度）
scripts/rsl_rl/play_noise_demo.py      ← 噪声可视化 demo
scripts/rsl_rl/play_ablation.py        ← 消融推理
scripts/rsl_rl/causal_analysis.py      ← 因果分离分析
scripts/rsl_rl/terrain_timeseries.py   ← 地形×难度 commitment 分析
scripts/rsl_rl/event_aligned_analysis.py ← nTc event-local commitment 分析
scripts/rsl_rl/sweep_ntc_difficulty.sh   ← 跨地形×难度 nTc sweep
scripts/rsl_rl/aggregate_terrain_results.py ← 跨难度结果汇总
scripts/rsl_rl/run_terrain_experiment.sh   ← 批量 α 实验脚本
source/.../agents/rsl_rl_ppo_cfg.py    ← Stage config
source/.../rough_env_neuro_cfg.py      ← 环境配置
```

---

## 8. TensorBoard

```bash
tensorboard --logdir logs/rsl_rl/ --port 6009
```

关注指标：`mean_commitment`, `commitment_std`, `beta`, `tau_hat`, `orth_loss`, `mean_z_acc_norm`

---

## 9. 导出 PDF

```bash
# 实验报告
pandoc Experiment_Report_Neuro.md -o Experiment_Report_Neuro.pdf \
  --pdf-engine=xelatex \
  -V mainfont="Noto Sans CJK SC" \
  -V geometry:margin=1in \
  --resource-path=.
```
