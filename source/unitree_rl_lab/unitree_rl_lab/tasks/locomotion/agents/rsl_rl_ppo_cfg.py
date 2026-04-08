# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

# Inject custom rsl_rl classes (ActorCriticTeacher, ActorCriticNeuro, PPONeuro, etc.)
# into rsl_rl namespace so on_policy_runner's eval() can resolve them.
import unitree_rl_lab.rsl_rl_ext  # noqa: F401


@configclass
class BasePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 7500
    save_interval = 100
    experiment_name = ""  # same as task name
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


from isaaclab_rl.rsl_rl import RslRlPPONeuroAlgorithmCfg

@configclass
class NeuroPpoActorCriticCfg(RslRlPpoActorCriticCfg):
    class_name = "ActorCriticNeuro"
    scan_input_dim: int = 187
    history_len: int = 5
    safe_ckpt_path: str = ""
    action_readout_mode: str = "m"  # "m" | "s"
    force_alpha: float | None = None  # None = learned, 0.0 = baseline
    persistent_z_acc: bool = False  # True = cross-step z_acc accumulation
    collapse_coef: float = 0.0  # 0.0 = no collapse, >0 = soft continuous z_acc decay
    learnable_temperature: bool = False  # True = w_temp is nn.Parameter (Stage 3+)

@configclass
class StudentNeuroPpoActorCriticCfg(RslRlPpoActorCriticCfg):
    class_name = "StudentTeacherNeuro"
    history_K: int = 5
    scan_input_dim: int = 187
    command_term: str = "velocity_commands"
    safe_ckpt_path: str = ""

# ── Staged training switch ──────────────────────────────────────────
# Stage 0: baseline — force_alpha=0 (pure m_raw, no commitment)
# Stage 1: learned commitment (no structural losses)
# Stage 2: add L_orth + L_tau + L_gate_ent (resume from Stage 1)
# Stage 3: persistent z_acc — cross-step evidence accumulation (resume from Stage 2)
# Stage 4: z_acc collapse — evidence decay after commitment (resume from Stage 3)
NEURO_STAGE = 5
_STAGE_CFG = {
    0: dict(orth_coef=0.0,  cov_coef=0.0,  orth_warmup_iters=0,  learning_rate=1e-3,
            tau_coef=0.0, gate_entropy_coef=0.0, force_alpha=0.0, persistent_z_acc=False,
            collapse_coef=0.0),
    1: dict(orth_coef=0.0,  cov_coef=0.0,  orth_warmup_iters=0,  learning_rate=1e-3,
            tau_coef=0.0, gate_entropy_coef=0.0, force_alpha=None, persistent_z_acc=False,
            collapse_coef=0.0),
    2: dict(orth_coef=0.01, cov_coef=0.001, orth_warmup_iters=500, learning_rate=3e-4,
            tau_coef=1.0, gate_entropy_coef=0.01, force_alpha=None, persistent_z_acc=False,
            collapse_coef=0.0),
    3: dict(orth_coef=0.01, cov_coef=0.001, orth_warmup_iters=0,   learning_rate=3e-4,
            tau_coef=1.0, gate_entropy_coef=0.01, force_alpha=None, persistent_z_acc=True,
            collapse_coef=0.0, learnable_temperature=False),
    4: dict(orth_coef=0.01, cov_coef=0.001, orth_warmup_iters=0,   learning_rate=3e-4,
            tau_coef=1.0, gate_entropy_coef=0.01, force_alpha=None, persistent_z_acc=True,
            collapse_coef=0.1, learnable_temperature=False),
    5: dict(orth_coef=0.01, cov_coef=0.001, orth_warmup_iters=0,   learning_rate=3e-4,
            tau_coef=1.0, gate_entropy_coef=0.01, force_alpha=None, persistent_z_acc=True,
            collapse_coef=0.1, learnable_temperature=True),
}
_sc = _STAGE_CFG[NEURO_STAGE]

@configclass
class NeuroPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 7500
    save_interval = 100
    experiment_name = "neuro_teacher"
    # experiment_name = "ActorCriticTeacher"
    empirical_normalization = False
    policy = NeuroPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        scan_input_dim=187,
        history_len=5,
        action_readout_mode="m",
        force_alpha=_sc["force_alpha"],
        persistent_z_acc=_sc["persistent_z_acc"],
        collapse_coef=_sc["collapse_coef"],
        learnable_temperature=_sc.get("learnable_temperature", False),
        safe_ckpt_path="/home/tianhup/unitree_rl_lab/logs/rsl_rl/g1_rough/2026-03-12_01-05-02_blind_walking/model_5500.pt",
    )
    algorithm = RslRlPPONeuroAlgorithmCfg(
        class_name="PPONeuro",
        # class_name="PPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=_sc["learning_rate"],
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        orth_coef=_sc["orth_coef"],
        orth_warmup_iters=_sc["orth_warmup_iters"],
        cov_coef=_sc["cov_coef"],
        tau_coef=_sc["tau_coef"],
        gate_entropy_coef=_sc["gate_entropy_coef"],
    )

@configclass
class StudentNeuroPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 7500
    save_interval = 100
    experiment_name = "neuro_student"
    empirical_normalization = False
    policy = StudentNeuroPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        scan_input_dim=187,
        history_K=5,
        command_term="velocity_commands",
        safe_ckpt_path="/home/tianhup/unitree_rl_lab/logs/rsl_rl/g1_rough/2026-03-12_01-05-02_blind_walking/model_5500.pt",
    )
    algorithm = RslRlPPONeuroAlgorithmCfg(
        class_name="PPONeuro",  # switch to "PPO" to disable structural losses
        # class_name="PPO",  # switch to "PPO" to disable structural losses
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        orth_coef=0.,
        tau_coef=0.0,
        gate_entropy_coef=0.0,
    )
@configclass
class TeacherPpoActorCriticCfg(RslRlPpoActorCriticCfg):
    class_name = "ActorCriticTeacher"
    proprio_input_dim: int = 99
    scan_input_dim: int = 187
    history_len: int = 5

@configclass
class G1RoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 7500
    save_interval = 50
    experiment_name = "g1_rough"
    empirical_normalization = False
    policy = TeacherPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        proprio_input_dim=99,
        scan_input_dim=187,
        history_len=5,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        # class_name='PPO',
        # class_name='PPO_PD',
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
