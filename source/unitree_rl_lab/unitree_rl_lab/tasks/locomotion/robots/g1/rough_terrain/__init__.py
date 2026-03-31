import gymnasium as gym



gym.register(
    id="Unitree-G1-29dof-Rough",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:LocomotionVelocityRoughEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.rough_env_cfg:LocomotionVelocityRoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:G1RoughPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-29dof-Rough-Distill",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":  f"{__name__}.rough_env_distillation_cfg:G1RoughEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.rough_env_distillation_cfg:G1RoughEnvCfg_PLAY",

        # ★ 使用 Distillation Runner，而不是 PPO Runner
        "rsl_rl_cfg_entry_point": (
            "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_distill_cfg:G1RoughDistillRunnerCfg"
        ),
    },
)

gym.register(
    id="Unitree-G1-29dof-Rough-Distill_Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_distillation_cfg:G1RoughEnvCfg_PLAY",
        "play_env_cfg_entry_point": f"{__name__}.rough_env_distillation_cfg:G1RoughEnvCfg_PLAY",

        "rsl_rl_cfg_entry_point": (
            "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_distill_cfg:G1RoughDistillRunnerCfg"
        ),
    },
)

gym.register(
    id="Unitree-G1-29dof-Neuro-Teacher",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_neuro_cfg:LocomotionVelocityRoughEnvNeuroCfg",
        "play_env_cfg_entry_point": f"{__name__}.rough_env_neuro_cfg:LocomotionVelocityRoughEnvNeuroCfg_PLAY",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:NeuroPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-29dof-Neuro-Student",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_neuro_cfg:LocomotionVelocityRoughEnvNeuroCfg",
        "play_env_cfg_entry_point": f"{__name__}.rough_env_neuro_cfg:LocomotionVelocityRoughEnvNeuroCfg_PLAY",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:StudentNeuroPPORunnerCfg",
    },
)