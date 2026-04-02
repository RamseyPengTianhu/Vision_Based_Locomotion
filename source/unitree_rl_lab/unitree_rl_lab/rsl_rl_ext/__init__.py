# -----------------------------------------------------------------------------
# rsl_rl_ext — Project-local extensions for rsl_rl
# -----------------------------------------------------------------------------
# Importing this package injects custom classes into the rsl_rl namespace
# so that eval("ActorCriticTeacher") etc. in OnPolicyRunner resolves correctly.
# No modifications to the pip-installed rsl_rl are needed.
# -----------------------------------------------------------------------------

from .modules.actor_critic_teacher import ActorCriticTeacher
from .modules.actor_critic_neuro import ActorCriticNeuro
from .modules.student_teacher_neuro import StudentTeacherNeuro
from .modules.student_teacher_visual import StudentTeacherVisual
from .modules.student_teacher_blind import StudentTeacherBlind
from .modules.student_visual_policy import StudentVisualPolicy
from .algorithms.ppo_neuro import PPONeuro

# ---- Monkey-patch: inject into rsl_rl namespaces ----
import rsl_rl.modules
import rsl_rl.algorithms

# Modules — so eval("ClassName") works inside on_policy_runner.py
rsl_rl.modules.ActorCriticTeacher = ActorCriticTeacher
rsl_rl.modules.ActorCriticNeuro = ActorCriticNeuro
rsl_rl.modules.StudentTeacherNeuro = StudentTeacherNeuro
rsl_rl.modules.StudentTeacherVisual = StudentTeacherVisual
rsl_rl.modules.StudentTeacherBlind = StudentTeacherBlind
rsl_rl.modules.StudentVisualPolicy = StudentVisualPolicy

# Algorithms
rsl_rl.algorithms.PPONeuro = PPONeuro

# Also inject into the runner module's global namespace so eval() resolves
import rsl_rl.runners.on_policy_runner as _runner_mod
_runner_mod.ActorCriticTeacher = ActorCriticTeacher
_runner_mod.ActorCriticNeuro = ActorCriticNeuro
_runner_mod.StudentTeacherNeuro = StudentTeacherNeuro
_runner_mod.StudentTeacherVisual = StudentTeacherVisual
_runner_mod.StudentTeacherBlind = StudentTeacherBlind
_runner_mod.StudentVisualPolicy = StudentVisualPolicy
_runner_mod.PPONeuro = PPONeuro


# ---- Monkey-patch: PPO key stripping ----
# When using RslRlPPONeuroAlgorithmCfg with class_name="PPO",
# the neuro-specific keys must be stripped before PPO.__init__
_orig_runner_init = _runner_mod.OnPolicyRunner.__init__


def _patched_runner_init(self, env, train_cfg, *args, **kwargs):
    """Wraps the original __init__ to strip PPONeuro keys when using PPO."""
    _cfg = train_cfg if isinstance(train_cfg, dict) else train_cfg.to_dict()
    alg_cfg = _cfg.get("algorithm", {})
    class_name = alg_cfg.get("class_name", "PPO")

    # If using standard PPO but config has neuro keys, strip them
    if class_name == "PPO":
        for _k in ("orth_coef", "cov_coef", "tau_coef",
                    "gate_entropy_coef", "orth_warmup_iters"):
            alg_cfg.pop(_k, None)

    _orig_runner_init(self, env, train_cfg, *args, **kwargs)


_runner_mod.OnPolicyRunner.__init__ = _patched_runner_init


__all__ = [
    "ActorCriticTeacher",
    "ActorCriticNeuro",
    "StudentTeacherNeuro",
    "StudentTeacherVisual",
    "StudentTeacherBlind",
    "StudentVisualPolicy",
    "PPONeuro",
]
