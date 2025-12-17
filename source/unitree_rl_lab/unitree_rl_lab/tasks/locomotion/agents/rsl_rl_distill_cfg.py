# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg, RslRlDistillationStudentTeacherCfg, RslRlDistillationAlgorithmCfg


@configclass
class G1RoughDistillRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24                      # rollout horizon
    max_iterations = 30000                      # distillation 收敛更快，可以少点
    save_interval = 50
    experiment_name = "g1_rough"        # 和 teacher 分开
    empirical_normalization = False

    # ---- StudentTeacher Policy ----
    policy = RslRlDistillationStudentTeacherCfg(
        class_name="StudentTeacherBlind",   # ★ 你要创建的目标网络
        # class_name="StudentTeacher",   # ★ 你要创建的目标网络
        init_noise_std=0.5,
        student_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[512, 256, 128],
        activation="elu",

    )

    # ---- Distillation algorithm ----
    algorithm = RslRlDistillationAlgorithmCfg(
        class_name="Distillation",
        num_learning_epochs=5,
        gradient_length=32,
        learning_rate=5.0e-4,
        max_grad_norm=1.0,
        # loss_type="mse",                         # MSE z_s vs z_t ; a_s vs a_t
    )