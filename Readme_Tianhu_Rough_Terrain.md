# Distiilation
python scripts/rsl_rl/train.py   --task=Isaac-Velocity-Rough-G1-Play-v0-Distillation   --num_envs=75   --headless   --enable_cameras   --experiment_name=unitree_g1_29dof_velocity   --run_name=distill_2025-09-18   --load_run=2025-08-24_14-19-08   --checkpoint=model_17499.pt

python scripts/rsl_rl/play.py   --task=Isaac-Velocity-Rough-G1-Play-v0-Distillation_1   --num_envs=1   --enable_cameras 
python scripts/rsl_rl/play.py   --task=Isaac-Velocity-Rough-G1-Play-v0-Distillation_1   --num_envs=1  --enable_cameras --checkpoint=/home/tianhup/Desktop/unitree_rl_lab/logs/rsl_rl/unitree_g1_29dof_velocity/2025-09-27_16-21-07_distill_2025-09-18/model_4600.pt

python scripts/rsl_rl/play.py   --task=Isaac-Velocity-Rough-G1-Play-v0-Distillation_1   --num_envs=1  --enable_cameras --checkpoint=/home/tianhup/Desktop/unitree_rl_lab/logs/rsl_rl/unitree_g1_29dof_velocity/2025-11-05_14-40-15_distill_2025-09-18/model_5600.pt
python scripts/rsl_rl/play.py 
  --task=Isaac-Velocity-Rough-G1-Play-v0-Distillation_1   --num_envs=1 


for 5090 training

stage 1: 
Use UNITREE_G1_29DOF_MINIMAL_CFG
python scripts/rsl_rl/train.py --headless --task Unitree-G1-29dof-Rough
Phase 2
Use ROBOT_CFG + Phase2 Reward
python scripts/rsl_rl/train.py   --task=Unitree-G1-29dof-Rough   --headless   --experiment_name=unitree_g1_29dof_rough   --run_name=g1_rough   --load_run=2025-11-29_21-12-18   --checkpoint=model_19999.pt   --resume
python scripts/rsl_rl/train.py   --task=Unitree-G1-29dof-Rough   --headless   --experiment_name=unitree_g1_29dof_rough   --run_name=g1_rough   --load_run=2026-02-18_03-04-54   --checkpoint=model_5500.pt   --resume
python scripts/rsl_rl/train.py   --task=Unitree-G1-29dof-Rough   --headless   --experiment_name=unitree_g1_29dof_rough   --run_name=g1_rough   --load_run=2026-02-18_12-09-45_g1_rough   --checkpoint=model_7000.pt   --resume
python scripts/rsl_rl/train.py   --task=Unitree-G1-29dof-Rough   --headless   --experiment_name=unitree_g1_29dof_rough   --run_name=g1_rough   --load_run=2026-02-18_13-25-25_g1_rough   --checkpoint=model_15700.pt   --resume
python scripts/rsl_rl/train.py   --task=Unitree-G1-29dof-Rough   --headless   --experiment_name=unitree_g1_29dof_rough   --run_name=g1_rough   --load_run=2026-02-17_01-42-02_g1_rough   --checkpoint=model_20000.pt   --resume
python scripts/rsl_rl/train.py   --task=Unitree-G1-29dof-Rough   --headless   --experiment_name=unitree_g1_29dof_rough   --run_name=g1_rough   --load_run=2026-02-17_10-12-53_g1_rough   --checkpoint=model_21000.pt   --resume
python scripts/rsl_rl/train.py   --task=Unitree-G1-29dof-Rough   --headless   --experiment_name=unitree_g1_29dof_rough   --run_name=g1_rough   --load_run=2026-01-16_16-46-17   --checkpoint=model_6200.pt   --resume
python scripts/rsl_rl/play.py   --task=Unitree-G1-29dof-Rough   --headless   --experiment_name=unitree_g1_29dof_rough   --run_name=g1_rough   --load_run=2025-11-27_20-12-56   --checkpoint=model_9999.pt

Play
python scripts/rsl_rl/play.py --task Unitree-G1-29dof-Rough

python scripts/rsl_rl/play.py   --task=task Unitree-G1-29dof-Rough   --num_envs=1 --checkpoint=/home/tianhup/unitree_rl_lab/logs/rsl_rl/g1_rough/2026-01-06_13-52-57_g1_rough/model_14300.pt
Phase 3
Distillation 

for vision based distllation(Depth camera)
python scripts/rsl_rl/train.py   --task=Unitree-G1-29dof-Rough-Distill   --num_envs=50   --headless   --enable_cameras   --experiment_name=g1_rough_distillation   --run_name=g1_rough_distillation_vision  --load_run=2026-01-17_06-59-48_g1_rough   --checkpoint=model_22700.pt
python scripts/rsl_rl/train.py   --task=Unitree-G1-29dof-Rough-Distill   --num_envs=50   --headless   --enable_cameras   --experiment_name=g1_rough_distillation   --run_name=g1_rough_distillation_vision  --load_run=2026-01-19_17-14-59_g1_rough   --checkpoint=model_23700.pt

for Neuro-inspired Staged MVP vision based distillation (Depth camera)

注意：整个训练流程统一由 `rsl_rl_distill_cfg.py` 中的 `mvp_stage` 控制 (0~4)。不再使用 `phase` 参数。每次跑下一个阶段时，记得修改 config 中的 `mvp_stage`。

Stage 0: 纯视觉表征预训练 (cfg: mvp_stage=0)
python scripts/rsl_rl/train.py   --task=Unitree-G1-29dof-Rough-Distill   --num_envs=25 --headless  --enable_cameras  --experiment_name=schemeB_stage0   --run_name=vision_pretrain  --load_run=2026-02-18_18-06-13_g1_rough   --checkpoint=model_23750.pt

Stage 1: 纯BC 动作克隆 (cfg: mvp_stage=1)  ← 从 Stage 0 的 checkpoint resume
python scripts/rsl_rl/train.py   --task=Unitree-G1-29dof-Rough-Distill   --num_envs=25 --headless  --enable_cameras  --experiment_name=schemeB_stage1   --run_name=bc_clone  --load_run=2026-03-09_02-34-59_vision_pretrain   --checkpoint=model_9000.pt

==================================================
⚠️ [Diagnostic] Stage 1 临时旁路诊断模式 (只取 m_t 绕过内部状态机)
==================================================
如果你发现上面的正规 Stage 1 无法收敛，跑这个对照组。
目前代码中已经硬编码了 `self.use_stage1_simple = True`。
并且**视觉网络已解冻**，直接从 Teacher 权重开始端到端蒸馏，不使用 Stage 0 预训练权重。
在终端直接运行即可：
python scripts/rsl_rl/train.py --task=Unitree-G1-29dof-Rough-Distill --num_envs=25 --headless --enable_cameras --experiment_name=schemeB_diagnostic --run_name=stage1_bypass_f_auto_end2end --load_run=2026-02-18_18-06-13_g1_rough --checkpoint=model_23750.pt
==================================================

Stage 2: +空间正交解耦与时间演化 (cfg: mvp_stage=2)  ← 从 Stage 1 的 checkpoint resume
python scripts/rsl_rl/train.py   --task=Unitree-G1-29dof-Rough-Distill   --num_envs=25 --headless  --enable_cameras  --experiment_name=schemeB_stage2   --run_name=orth_tau  --load_run=<STAGE1_RUN_DIR>   --checkpoint=model_XXXX.pt

Stage 3: +安全门控 (cfg: mvp_stage=3)  ← 从 Stage 2 的 checkpoint resume
python scripts/rsl_rl/train.py   --task=Unitree-G1-29dof-Rough-Distill   --num_envs=25 --headless  --enable_cameras  --experiment_name=schemeB_stage3   --run_name=safety_gate  --load_run=<STAGE2_RUN_DIR>   --checkpoint=model_XXXX.pt

Stage 4: +双分支盲区承诺门控 (cfg: mvp_stage=4)  ← 从 Stage 3 的 checkpoint resume
python scripts/rsl_rl/train.py   --task=Unitree-G1-29dof-Rough-Distill   --num_envs=25 --headless  --enable_cameras  --experiment_name=schemeB_stage4   --run_name=commit_gate  --load_run=<STAGE3_RUN_DIR>   --checkpoint=model_XXXX.pt

for Blind walking distllation
python scripts/rsl_rl/train.py   --task=Unitree-G1-29dof-Rough-Distill   --num_envs=1000 --headless  --experiment_name=g1_rough_distillation   --run_name=g1_rough_distillation_blind  --load_run=2026-01-17_06-59-48_g1_rough   --checkpoint=model_22700.pt
python scripts/rsl_rl/train.py   --task=Unitree-G1-29dof-Rough-Distill   --num_envs=1000 --headless  --experiment_name=g1_rough_distillation   --run_name=g1_rough_distillation_blind  --load_run=2026-02-18_18-06-13_g1_rough   --checkpoint=model_23750.pt



Play
python scripts/rsl_rl/play.py --task Unitree-G1-29dof-Rough-Distill
python scripts/rsl_rl/play.py --task=Unitree-G1-29dof-Rough-Distill_Play   --num_envs=1 
python scripts/rsl_rl/play.py --task=Unitree-G1-29dof-Rough-Distill_Play   --num_envs=1 --enable_cameras

python scripts/rsl_rl/train_v1.py   --task=Unitree-G1-29dof-Rough-Distill   --num_envs=1000   --headless   --experiment_name=g1_rough   --run_name=student_blind_v1   --load_run=2025-11-28_04-10-25_g1_rough   --checkpoint=model_23500.pt

/home/tianhup/unitree_rl_lab/logs/rsl_rl/g1_rough/2025-11-30_10-55-06/model_15000.pt

tensorboard --logdir logs/rsl_rl/g1_rough` --port 6009

# Unitree RL Lab — G1 Sim2Real 部署指南

本项目支持在 **Mujoco 仿真** 与 **Unitree G1 真机** 上部署并运行策略（policy）。  
本文提供从编译到运行的完整步骤、按键说明、策略切换方法与常见网络问题排查。

---

## 目录
- [准备与编译](#准备与编译)
- [快速开始](#快速开始)
  - [在 Mujoco 中部署](#在-mujoco-中部署)
  - [在 Unitree G1 真机上部署](#在-unitree-g1-真机上部署)
- [运行界面按键](#运行界面按键)
- [切换/更新策略](#切换更新策略)
- [（可选）导出部署配置 `deploy.yaml`](#可选导出部署配置-deployyaml)
- [网络接口与问题排查](#网络接口与问题排查)
- [安全注意事项](#安全注意事项)

---

## 准备与编译

确保训练环境（Isaac Lab/策略训练脚本）可正常运行，并已拉取本仓库代码。

编译真机/仿真控制端：
```bash
cd unitree_rl_lab/deploy/robots/g1
mkdir -p build && cd build
cmake ..
make -j
```
如果是加入深度相机
```bash
cmake .. \
  -DENABLE_REALSENSE_DEPTH=ON \
  -DCMAKE_TOOLCHAIN_FILE=/home/tianhup/Desktop/vcpkg/scripts/buildsystems/vcpkg.cmake \
  -DVCPKG_TARGET_TRIPLET=x64-linux
make -j
```

> 若已编译成功，可直接跳过本节。

---

## 快速开始

### 在 Mujoco 中部署

**终端 A — 启动仿真器**
```bash
cd unitree_mujoco/simulate/build
./unitree_mujoco
```

**终端 B — 启动控制器（使用回环网卡）**
```bash
cd unitree_rl_lab/deploy/robots/g1/build
./g1_ctrl --network lo
```

> 说明：仿真场景下使用 `lo`（loopback）即可。

---

### 在 Unitree G1 真机上部署

> **上机前务必确认：**
> 1. 机器人板载控制程序**已关闭**（避免控制冲突）。  
> 2. 上位机与机器人通过**有线直连**，并在**同一网段**（必要时为上位机配置静态 IP）。  
> 3. 选择正确的**有线网卡名**（如 `eno2`、`enp3s0` 等，见下文“网络接口与问题排查”）。

启动控制器：
```bash
cd unitree_rl_lab/deploy/robots/g1/build
./g1_ctrl --network eno2
# 如需管理员权限：
# sudo ./g1_ctrl --network eno2
```

---

## 运行界面按键

在 `g1_ctrl` 的终端界面中：

- **`s`**：进入/保持 **Fixed Stand**（固定站立）模式  
- **`v`**：**部署并运行策略（policy）**  
- **`q`**：退出界面

---

## 切换/更新策略

编辑部署侧 `config.yaml`，将 `policy_dir:` 指向你的新策略目录，然后重新运行 `g1_ctrl`：

```yaml
# config.yaml
policy_dir: /path/to/your/policy_dir
```

> 如果新策略需要**新增观测**，请在部署侧的 `observation.h` 中实现对应观测项并**重新编译**。

---

## （可选）导出部署配置 `deploy.yaml`

训练端可导出包含关节映射、控制/观测参数等的部署配置，以在真机侧保持一致。示例（根据你的项目结构调整导入路径）：

```python
# 在你的训练/评估脚本中
from your_module import export_deploy_cfg  # 替换为实际路径

# env: ManagerBasedRLEnv 实例
# log_dir: 你的日志目录
export_deploy_cfg(env, log_dir)

# 将在 {log_dir}/params/deploy.yaml 生成部署配置（关节映射、PD参数、观测配置等）
```

将生成的 `deploy.yaml` 放到部署端程序期望读取的位置（若有固定查找路径请保持一致）。

---

## 网络接口与问题排查

**查看本机可用网卡名：**
```bash
ip -o link show | awk -F': ' '{print $2}' | cut -d'@' -f1
```
典型输出：
```
lo
eno2
wlp0s20f3
docker0
...
```
选择其中的**有线网卡**作为参数传给 `--network`（示例：`--network eno2`）。

**常见错误与修复：**

- 报错：`<iface>: does not match an available interface.`  
  **原因**：传入的网卡名不存在或拼写错误。  
  **处理**：用上面命令确认网卡名，替换为正确的接口。

- 报错：与 DDS/CycloneDDS 相关（如 `Failed to create domain`）  
  **常见原因**：网卡/网络配置异常、权限不足、防火墙限制或同网段不匹配。  
  **处理建议**：  
  1) 确保选择的是**真实可用的有线网卡**；  
  2) 尝试使用 `sudo` 运行；  
  3) 关闭防火墙或放通相关端口；  
  4) 确保与机器人在**同一网段**；  
  5) 确认机器人板载控制程序**已关闭**，避免冲突。

---

## 安全注意事项

- 初次上机请在空旷、安全区域进行，并准备好**急停**与**保护措施**。  
- 建议先进入 **Fixed Stand** 模式观察关节稳定性，再切换到策略运行。  
- 更新策略/观测/控制参数后，务必**重新编译**并以**低速、小幅度**逐步验证。

---

如需扩展观测或动作空间，请在部署端相应源码（如 `observation.h`、动作配置）中实现并重新编译

Vision Based Locomotion Policy Deployment
Step1 
启用机器人深度相机先进入G1 onboard computer

```bash

/home/unitree/realsense_ws/start_realsense.sh
```

Step2 
启动Ros2 Message Bridge
```bash

cd ~/workspaces/depth_bridge_ros2/build 
./depth_bridge_ros2 --ros-args -p topic:=/camera/depth/image_rect_raw -p shm:=/depth_shm0
```
 Vision-Based Locomotion Policy Deployment

This guide explains how to deploy the vision-based locomotion policy on the **Unitree G1 onboard computer**.

---

## Step 1. Enable Depth Camera

Run the RealSense startup script:

```bash
/home/unitree/realsense_ws/start_realsense.sh
```
Verify that the depth topic is available:
```bash

ros2 topic list | grep camera/depth
```
## Step 2. Start ROS2 ↔︎ Shared Memory Bridge

Navigate to the bridge build directory and launch the bridge:
```bash

cd ~/workspaces/depth_bridge_ros2/build
./depth_bridge_ros2 --ros-args \
    -p topic:=/camera/depth/image_rect_raw \
    -p shm:=/depth_shm0
```


env -i PATH="/usr/bin:/bin" LD_LIBRARY_PATH="/usr/local/lib:$ONNXRUNTIME_CAPI" CYCLONEDDS_URI="file://$HOME/cyclonedds_no_shm.xml" ./g1_ctrl --network eno2