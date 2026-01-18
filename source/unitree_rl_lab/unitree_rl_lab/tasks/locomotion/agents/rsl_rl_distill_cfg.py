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



@configclass
class G1RoughDistillRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 50
    experiment_name = "g1_rough"          # 要与老师训练时的 experiment 目录一致
    empirical_normalization = False

    policy = RslRlDistillationStudentTeacherCfg(
        # class_name="StudentTeacher",
        class_name="StudentTeacherBlind",
        # class_name="StudentTeacherVisual",          # ★ 用新类

        init_noise_std=0.5,          # 建议初期减小一点，稳定分布
        student_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[512, 256, 128],
        activation="elu",


        # # 视觉参数
        # # ---- 视觉定位 ----
        # depth_slice=[96, 3168],         # 从 obs 中切出 depth_flat 的位置
        # image_shape=[1, 48, 64],        # 单帧尺寸 (C,H,W)
        # history_K=5,                    # ★ 这里控制拼多少帧 latent
        # visual_latent_size=128,
        # visual_kwargs=dict(
        #     channels=[16, 32, 32],
        #     kernel_sizes=[5, 3, 3],
        #     strides=[2, 2, 1],
        #     hidden_sizes=[128],
        # ),

    )

    algorithm = RslRlDistillationAlgorithmCfg(
        class_name="Distillation",
        num_learning_epochs=5,
        gradient_length=32,
        learning_rate=5.0e-4,
        max_grad_norm=1.0,
        # 如果你当前 RslRlDistillationAlgorithmCfg 没有 loss_type 字段，就别加；
        # Distillation 里默认 loss_type="mse"
        # loss_type="mse",
    )