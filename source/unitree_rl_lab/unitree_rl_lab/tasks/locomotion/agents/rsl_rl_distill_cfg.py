# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg, RslRlDistillationStudentTeacherCfg, RslRlDistillationAlgorithmCfg


# @configclass
# class G1RoughDistillRunnerCfg(RslRlOnPolicyRunnerCfg):
#     num_steps_per_env = 24                      # rollout horizon
#     max_iterations = 30000                      # distillation 收敛更快，可以少点
#     save_interval = 50
#     experiment_name = "g1_rough"        # 和 teacher 分开
#     empirical_normalization = False

#     # ---- StudentTeacher Policy ----
#     policy = RslRlDistillationStudentTeacherCfg(
#         class_name="StudentTeacherBlind",   # ★ 你要创建的目标网络
#         # class_name="StudentTeacher",   # ★ 你要创建的目标网络
#         init_noise_std=0.5,
#         student_hidden_dims=[512, 256, 128],
#         teacher_hidden_dims=[512, 256, 128],
#         activation="elu",

#     )

#     # ---- Distillation algorithm ----
#     algorithm = RslRlDistillationAlgorithmCfg(
#         class_name="Distillation",
#         num_learning_epochs=5,
#         gradient_length=32,
#         learning_rate=5.0e-4,
#         max_grad_norm=1.0,
#         # loss_type="mse",                         # MSE z_s vs z_t ; a_s vs a_t
#     )



# @configclass
# class G1RoughDistillRunnerCfg(RslRlOnPolicyRunnerCfg):
#     num_steps_per_env = 24
#     max_iterations = 10000
#     save_interval = 50
#     experiment_name = "g1_rough"          # 要与老师训练时的 experiment 目录一致
#     empirical_normalization = False

#     policy = RslRlDistillationStudentTeacherCfg(
#         # class_name="StudentTeacher",
#         class_name="StudentTeacherBlind",
#         # class_name="StudentTeacherVisual",          # ★ 用新类

#         init_noise_std=0.5,          # 建议初期减小一点，稳定分布
#         student_hidden_dims=[512, 256, 128],
#         teacher_hidden_dims=[512, 256, 128],
#         activation="elu",


#         # # # 视觉参数
#         # # # ---- 视觉定位 ----
#         # # NOTE: depth_slice calculation with history_length=5
#         # # Frame = 96 (proprio) + 3072 (depth) = 3168
#         # # History = 5 frames. Total = 3168 * 5 = 15840
#         # # We want the LAST depth frame (time t):
#         # # Start = 4 * 3168 + 96 = 12672 + 96 = 12768
#         # # End   = 12768 + 3072 = 15840
#         # depth_slice=[96, 3168],         # 从 obs 中切出 depth_flat 的位置
#         # # depth_slice=[12768, 15840], # [12768, 12768 + 3072]

#         # # depth_slice=[12768, 15840],     # [12768, 15840]
#         # image_shape=[1, 48, 64],        # 单帧尺寸 (C,H,W)
#         # # depth_slice=[96, 672],         # 从 obs 中切出 depth_flat 的位置
#         # # image_shape=[1, 18, 32],       # 单帧尺寸 (C,H,W) - 对应 NoisyGroupedRayCasterCamera
#         # history_K=1,                    # ★ 这里控制拼多少帧 latent
#         # visual_latent_size=128,
#         # visual_kwargs=dict(
#         #     channels=[16, 32, 32],
#         #     kernel_sizes=[5, 3, 3],
#         #     strides=[2, 2, 1],
#         #     hidden_sizes=[128],
#         # ),

#     )

#     algorithm = RslRlDistillationAlgorithmCfg(
#         class_name="Distillation",
#         num_learning_epochs=5,
#         gradient_length=32,
#         learning_rate=5.0e-4,
#         max_grad_norm=1.0,
#         mvp_stage = 0,  # 0=纯BC, 1=+orth+tau, 2=+jac+entropy, 3=+dual-branch commitment

#         # 如果你当前 RslRlDistillationAlgorithmCfg 没有 loss_type 字段，就别加；
#         # Distillation 里默认 loss_type="mse"
#         # loss_type="mse",
#     )



@configclass
class G1RoughDistillRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 50
    experiment_name = "g1_rough"  # 必须与 Teacher 实验名一致，才能 load_run
    empirical_normalization = False

    # ---------------------------------------------------------
    # 1. 算法配置 (控制训练阶段)
    # ---------------------------------------------------------
    algorithm = RslRlDistillationAlgorithmCfg(

        class_name = "Distillation", # 使用我们新写的支持 Two-Stage 的算法类
        
        # ★★★ 关键控制开关 ★★★
        # Phase 1: 感知预训练 (Train: Encoder/GRU/Pred, Freeze: Actor)
        # Phase 2: 动作蒸馏   (Train: Actor, Freeze: Encoder/GRU)
        
        learning_rate = 5e-4,
        num_learning_epochs = 5,
        gradient_length = 32, # 缩小一点，节省显存
        mvp_stage = 2,  # -1=纯Blind Wakling BC, 0=纯BC, 1=+orth+tau, 2=+jac+entropy, 3=+dual-branch commitment
        safe_ckpt_path="/home/tianhup/unitree_rl_lab/logs/rsl_rl/g1_rough/2026-03-12_01-05-02_blind_walking/model_5500.pt",
    )

    # ---------------------------------------------------------
    # 2. 策略网络配置 (Student 模型结构)
    # ---------------------------------------------------------
    policy = RslRlDistillationStudentTeacherCfg(
        class_name="StudentVisualPolicy",
        # class_name="StudentTeacherBlind",


        init_noise_std=0.5,
        student_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[512, 256, 128],
        activation="elu",

        # ---- Observation layout ----
        # Per-term history layout: [term1×K, term2×K, ..., depth×K]
        # K=1 现在, 未来可改 history_K
        depth_slice=[96, 3168],         # fallback (proprio_total=96, depth=3072)
        image_shape=[1, 48, 64],
        history_K=1,

        # ---- Term-aware auto-slicing (推荐) ----
        # 必须与 PolicyStudentCfg 中 term 定义顺序和维度一致
        # base_ang_vel(3) + projected_gravity(3) + velocity_commands(3)
        # + joint_pos_rel(29) + joint_vel_rel(29) + last_action(29)
        # + forward_depth(48*64=3072)
        # Total per step = 96 + 3072 = 3168
        term_dims={
            "base_ang_vel": 3,
            "projected_gravity": 3,
            "velocity_commands": 3,
            "joint_pos_rel": 29,
            "joint_vel_rel": 29,
            "last_action": 29,
            "forward_depth": 3072,
        },
        command_term="velocity_commands",

        # ---- CNN / visual ----
        visual_latent_size=128,
        visual_kwargs=dict(
            channels=[16, 32, 32],
            kernel_sizes=[5, 3, 3],
            strides=[2, 2, 1],
            hidden_sizes=[128],
        ),

        # ---- Reconstruction ----
        use_height_reconstruction=True,
        teacher_height_dim=187,
    )