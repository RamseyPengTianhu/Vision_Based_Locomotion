
# rsl_rl/algorithms/distillation_algorithm.py
# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from rsl_rl.storage import RolloutStorage


class Distillation:
    """
    Multi-mode Distillation supporting both simple BC and mentor architecture.

    Phase 0: Simple BC distillation (legacy mode)
      - No freeze/unfreeze; trains everything
      - Loss: Huber BC + optional KL + recon + latent align
      - Works with StudentTeacher / StudentTeacherRecurrent / StudentVisualPolicy

    Phase 1: Visual representation / map reconstruction (mentor arch)
      - Train: cnn, img_to_latent, rnn, vis_proj, visual_predictor, reconstruct_head
      - Freeze: everything else
      - Loss: L_align + L_recon + L_smooth

    Phase 2: Orthogonal distillation on no-residual backbone (Nature 2024)
      - Train: film_net, fusion_mlp, proj_null, proj_mov, student, f_in, std
      - Freeze: cnn, img_to_latent, rnn, vis_proj, q_proj, w_beta,
               meta_gate, meta_commit, f_auto, actor_safe
      - Loss: L_BC + L_KL + L_orth + L_cov

    Phase 3: Control distillation + gate learning (mentor arch)
      - Train: student(actor_exec), actor_safe, std, meta_gate
      - Freeze: vision pipeline; optionally fine-tune structure modules
      - Loss: BC + gate_align + sparsity + hys + insens + L_orth + L_jac + L_tau

    Phase 4: Joint structural + control (Phase 2+3 combined, mentor arch)
      - Train: all non-vision modules
      - Freeze: vision pipeline
      - Loss: all Phase 2 + Phase 3 losses
    """

    def __init__(
        self,
        policy,
        num_learning_epochs=1,
        gradient_length=15,
        learning_rate=1e-3,
        max_grad_norm=None,
        loss_type="mse",
        device="cpu",
        multi_gpu_cfg: dict | None = None,
        # --- Phase control ---
        phase: int = 0,                  # 0=simple BC, 1-4=mentor arch
        # --- Neuro-inspired losses (Phase 2) ---
        align_loss_type: str = "bce",    # "bce" or "mse"
        lambda_s: float = 0.01,          # sparsity on alpha (mean)
        lambda_e: float = 0.002,         # entropy push away from 0.5
        lambda_a: float = 1.0,           # gate align with uncertainty
        lambda_h: float = 0.05,          # hysteresis reopen penalty
        lambda_i: float = 0.1,           # insensitivity
        # --- schedules / thresholds ---
        warmup_updates: int = 200,
        commit_tau: float = 0.1,         # alpha < tau => "committed"
        # --- perturbation config ---
        insens_mode: str = "noise",
        insens_noise_std: float = 0.1,
        insens_delay_k: int = 2,
        # --- uncertainty normalization ---
        u_clip: float = 3.0,
        # --- teacher scan dim ---
        teacher_height_dim: int = 187,
        # --- mentor architecture losses ---
        lambda_orth: float = 20.0,       # ||W_null @ W_mov^T||_F^2
        lambda_jac: float = 0.001,       # ||da/dz_acc||_F^2
        lambda_tau: float = 0.01,        # (tau_hat - tau_target)^2
        re_orth_period: int = 1000,       # re-orthogonalise every N updates
        jac_subsample: int = 16,         # batch subsample for L_jac
        lambda_cov: float = 0.01,        # ||Cov(n,m)||_F^2 (Phase 2)
        p3_finetune_structure: bool = False,  # Phase3: fine-tune film/fusion/proj/q/w_beta
        # --- Paper-aligned losses (Phase 4) ---
        lambda_smooth: float = 0.1,       # ||a_t - a_{t-1}||^2 (action smoothness)
        last_action_dim: int = 29,        # DOF for slicing last_action from obs
        # --- MVP staged training (Phase 4) ---
        mvp_stage: int = 0,               # 0=pure BC, 1=+orth+tau, 2=+jac+entropy, 3=+dual-branch
        lambda_ins_commit: float = 0.1,   # L_ins_commit (commitment insensitivity)
        lambda_ent_commit: float = 0.002, # L_ent_commit (commitment entropy)
        lambda_usage: float = 0.01,       # L_usage (alpha_commit mean targeting)
        rho_target_start: float = 0.8,    # usage schedule start
        rho_target_end: float = 0.3,      # usage schedule end
        rho_anneal_steps: int = 5000,     # linear anneal steps
        safe_ckpt_path: str = "",          # path to pre-trained blind policy checkpoint for actor_safe
    ):
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        self.policy = policy
        self.policy.to(self.device)
        self.storage = None

        # Optimizer: frozen params won't get grads anyway
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)

        self.transition = RolloutStorage.Transition()
        self.last_hidden_states = None  # tuple(h, m) for Visual policy

        self.num_learning_epochs = num_learning_epochs
        self.gradient_length = gradient_length
        self.learning_rate = learning_rate
        self.max_grad_norm = max_grad_norm

        self.phase = phase

        self.align_loss_type = align_loss_type.lower()
        assert self.align_loss_type in ["bce", "mse"], "align_loss_type must be 'bce' or 'mse'"

        self.lambda_s = float(lambda_s)
        self.lambda_e = float(lambda_e)
        self.lambda_a = float(lambda_a)
        self.lambda_h = float(lambda_h)
        self.lambda_i = float(lambda_i)

        self.warmup_updates = int(warmup_updates)
        self.commit_tau = float(commit_tau)

        self.insens_mode = insens_mode
        self.insens_noise_std = float(insens_noise_std)
        self.insens_delay_k = int(insens_delay_k)

        self.u_clip = float(u_clip)
        self.teacher_height_dim = int(teacher_height_dim)
        self.lambda_orth = float(lambda_orth)
        self.lambda_jac = float(lambda_jac)
        self.lambda_tau = float(lambda_tau)
        self.re_orth_period = int(re_orth_period)
        self.jac_subsample = int(jac_subsample)
        self.lambda_cov = float(lambda_cov)
        self.p3_finetune_structure = bool(p3_finetune_structure)
        self.lambda_smooth = float(lambda_smooth)
        self.last_action_dim = int(last_action_dim)

        # MVP staged training
        self.mvp_stage = int(mvp_stage)
        self.lambda_ins_commit = float(lambda_ins_commit)
        self.lambda_ent_commit = float(lambda_ent_commit)
        self.lambda_usage = float(lambda_usage)
        self.rho_target_start = float(rho_target_start)
        self.rho_target_end = float(rho_target_end)
        self.rho_anneal_steps = int(rho_anneal_steps)

        self.num_updates = 0
        self.rnd = None  # OnPolicyRunner compatibility

        # hysteresis state (best-effort; see notes)
        self.prev_gate = None
        
        # Diagnostic bypass configuration
        # User requested to hardcode this instead of using env var during debugging
        self.use_stage1_simple = False
        self.use_stage1_mlp_state = False
        self.use_stage1_no_residual = True
        self.use_full_bootstrap = False
        self.use_stage24_env_gate = True  # Nature'24 z_acc-only gate
        
        if hasattr(self.policy, "use_stage1_simple"):
            self.policy.use_stage1_simple = self.use_stage1_simple
        if hasattr(self.policy, "use_stage1_mlp_state"):
            self.policy.use_stage1_mlp_state = self.use_stage1_mlp_state
        if hasattr(self.policy, "use_stage1_no_residual"):
            self.policy.use_stage1_no_residual = self.use_stage1_no_residual
        if hasattr(self.policy, "use_full_bootstrap"):
            self.policy.use_full_bootstrap = self.use_full_bootstrap
        if hasattr(self.policy, "use_stage24_env_gate"):
            self.policy.use_stage24_env_gate = self.use_stage24_env_gate

        # Load pre-trained blind policy into actor_safe
        self.safe_ckpt_path = safe_ckpt_path
        if safe_ckpt_path and hasattr(self.policy, "load_actor_safe_from_blind_ckpt"):
            self.policy.load_actor_safe_from_blind_ckpt(safe_ckpt_path)

        print(f"[Distillation] Initialized Staged Distillation Pipeline")
        print(f"  -> MVP Stage: {self.mvp_stage}")
        if getattr(self, "use_stage1_simple", False):
            print("  -> DIAGNOSTIC BYPASS ENABLED: Skipping f_auto and f_in completely (direct m_t -> s_t)")
        if getattr(self, "use_stage1_mlp_state", False):
            print("  -> DIAGNOSTIC BYPASS ENABLED: Replacing f_auto/GRU accumulator with a simple MLP")
        if getattr(self, "use_stage1_no_residual", False):
            print("  -> DIAGNOSTIC BYPASS ENABLED: Replacing f_auto/GRU with a simple MLP")
        if getattr(self, "use_full_bootstrap", False):
            print("  -> DIAGNOSTIC BYPASS ENABLED: Replacing f_auto/GRU with a simple MLP")
        if self.mvp_stage == 0:
            print("  -> Stage 0: Visual representation / map reconstruction (old Phase 1)")
            print("  -> Training: Vision CNN/GRU/vis_proj + reconstruct")
            print("  -> Frozen: actors, gate, FiLM, fusion, proj, accumulator")
        elif self.mvp_stage == 1:
            print("  -> Stage 1: Pure BC + KL (old Phase 4 Stage 0)")
            print("  -> Training: structure + actors + gate")
            print("  -> Frozen: vision pipeline")
        elif self.mvp_stage == 2:
            print("  -> Stage 2: Orthogonal distillation on no-residual backbone (Nature 2024)")
            print(f"  -> L_orth={self.lambda_orth}, L_cov={self.lambda_cov}")
            print("  -> Training: film_net, fusion_mlp, proj_null, proj_mov, student, f_in, std")
            print("  -> Frozen: cnn, img_to_latent, rnn, vis_proj, q_proj, w_beta, meta_gate, meta_commit, f_auto, actor_safe")
        elif self.mvp_stage == 3:
            print("  -> Stage 3: + Gate Jac + Entropy (old Phase 4 Stage 2)")
            print(f"  -> L_jac={self.lambda_jac}")
        elif self.mvp_stage == 4:
            print("  -> Stage 4: + Dual-branch commitment (old Phase 4 Stage 3)")
            print(f"  -> L_ins_commit={self.lambda_ins_commit}, L_usage={self.lambda_usage}")
        if self.mvp_stage == 1 and self.use_full_bootstrap:
            print("  -> Stage 1 FULL BOOTSTRAP: full main branch with fixed-open gates")
            print("  -> Training: vision + film/fusion + proj_mov + f_in + student")
            print("  -> Frozen: proj_null, q_proj, w_beta, f_auto, actor_safe, meta_gate, meta_commit")

    def init_storage(self, training_type, num_envs, num_transitions_per_env, student_obs_shape, teacher_obs_shape, actions_shape):
        self.storage = RolloutStorage(
            training_type, num_envs, num_transitions_per_env,
            student_obs_shape, teacher_obs_shape, actions_shape,
            None, self.device,
        )

    def act(self, obs, teacher_obs):
        # student action (for logging)
        a_student = self.policy.act(obs)

        # teacher action
        with torch.no_grad():
            a_teacher = self.policy.evaluate(teacher_obs)

        # record transition
        self.transition.actions = a_student.detach()
        self.transition.privileged_actions = a_teacher.detach()
        self.transition.observations = obs
        self.transition.privileged_observations = teacher_obs

        # who drives env: Stage 0 uses teacher (data collection), Stage 1-4 use student (closed loop)
        if self.mvp_stage >= 1:
            return a_student.detach()
        else:
            return a_teacher.detach()

    def process_env_step(self, rewards, dones, infos):
        self.transition.rewards = rewards
        self.transition.dones = dones
        self.storage.add_transitions(self.transition)
        self.transition.clear()

        # reset policy states on dones
        self.policy.reset(dones)

        # reset hysteresis best-effort
        if dones.any():
            self.prev_gate = None

    def update(self):
        if self.mvp_stage == -1:
            return self.update_baseline()
        elif self.mvp_stage == 0:
            return self._update_stage0()
        else:
            return self._update_stage_n()

    # =========================================================================
    # Helpers
    # =========================================================================
    @staticmethod
    def _robust_u_to_u01(u: torch.Tensor, clip: float = 3.0) -> torch.Tensor:
        """
        Robustly normalize per-sample uncertainty u to [0,1] using median/MAD.
        Returns a detached target in [0,1].
        """
        # u: [B,1]
        u_med = u.median()
        u_mad = (u - u_med).abs().median().clamp_min(1e-6)
        u_norm = ((u - u_med) / (3.0 * u_mad)).clamp(-clip, clip)
        u01 = ((u_norm + clip) / (2.0 * clip)).detach()
        return u01

    def _perturb_obs_for_insens(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Perturb only visual part of obs for sensory insensitivity.
        Preferred: policy.perturb_visual_obs().
        """
        if hasattr(self.policy, "perturb_visual_obs") and callable(getattr(self.policy, "perturb_visual_obs")):
            return self.policy.perturb_visual_obs(
                obs,
                mode=self.insens_mode,
                std=self.insens_noise_std,
                delay_k=self.insens_delay_k,
            )
        return obs  # no-op if unavailable

    @staticmethod
    def _clone_hidden_tuple(hidden_states):
        """Best-effort deep clone of (h,m) or other tensor/tuple structures."""
        if hidden_states is None:
            return None
        if isinstance(hidden_states, tuple) or isinstance(hidden_states, list):
            out = []
            for x in hidden_states:
                if x is None:
                    out.append(None)
                else:
                    out.append(x.clone())
            return tuple(out)
        # tensor
        return hidden_states.clone()



    # =========================================================================
    # STAGE 0: Visual representation / map reconstruction (old Phase 1)
    # =========================================================================
    def _update_stage0(self):
        self.num_updates += 1

        # -------- freeze EVERYTHING except vision encoder --------
        for name in ["student", "actor_safe", "meta_gate", "meta_commit",
                      "film_net", "fusion_mlp",
                      "proj_null", "proj_mov", "q_proj",
                      "f_auto", "f_in"]:
            if hasattr(self.policy, name):
                getattr(self.policy, name).requires_grad_(False)
        if hasattr(self.policy, "std"):
            try:
                self.policy.std.requires_grad_(False)
            except Exception:
                pass
        if hasattr(self.policy, "w_beta"):
            self.policy.w_beta.requires_grad_(False)

        # -------- unfreeze vision encoder + predictor + reconstruct --------
        for name in ["cnn", "img_to_latent", "rnn", "vis_proj"]:
            if hasattr(self.policy, name):
                getattr(self.policy, name).requires_grad_(True)
        if getattr(self.policy, "reconstruct_head", None) is not None:
            self.policy.reconstruct_head.requires_grad_(True)

        # loss weights (no orth/tau in Phase1)
        align_coef = 5.0
        recon_coef = 2.0
        smooth_coef = 0.0

        mean_align, mean_recon, mean_smooth = 0.0, 0.0, 0.0
        loss_accum = 0.0
        cnt = 0
        prev_h_vis = None

        for epoch in range(self.num_learning_epochs):
            self.policy.reset(hidden_states=self.last_hidden_states)
            self.policy.detach_hidden_states()
            prev_h_vis = None

            for obs, teacher_obs, _, privileged_actions, dones in self.storage.generator():
                batch_size = obs.shape[0]

                # curriculum dropout (disabled; uncomment to re-enable)
                # mask_prob = min(0.5, 0.1 + 0.4 * float(self.num_updates) / 2000.0)
                # blind_mask = (torch.rand((batch_size, 1), device=self.device) > mask_prob).float()
                blind_mask = None

                # forward
                _, z_meas = self.policy.embed_with_gating(obs, blind_mask=blind_mask)

                # teacher target
                with torch.no_grad():
                    gt_scan = teacher_obs[..., -self.teacher_height_dim:]
                    z_target = self.policy.height_to_latent(gt_scan)

                # keep-evidence mask
                if blind_mask is not None:
                    keep = (blind_mask.view(-1) > 0.5)
                    keep_any = bool(keep.any().item())
                else:
                    keep = torch.ones(batch_size, dtype=torch.bool, device=self.device)
                    keep_any = True

                # alignment (kept samples only)
                if keep_any:
                    cos_sim = F.cosine_similarity(z_meas[keep], z_target[keep], dim=-1)
                    loss_align = (1.0 - cos_sim).mean()
                else:
                    loss_align = torch.tensor(0.0, device=self.device)

                # reconstruction (kept samples only)
                loss_recon = torch.tensor(0.0, device=self.device)
                if self.policy.reconstruct_head is not None and keep_any:
                    pred_scan = self.policy.reconstruct_head(z_meas[keep])
                    loss_recon = F.mse_loss(pred_scan, gt_scan[keep])

                # temporal smoothness on h_vis (all samples)
                loss_smooth = torch.tensor(0.0, device=self.device)
                h_vis = self.policy.last_h_vis
                if prev_h_vis is not None and h_vis.shape == prev_h_vis.shape:
                    loss_smooth = F.mse_loss(h_vis, prev_h_vis.detach())
                prev_h_vis = h_vis.detach()

                loss = (align_coef * loss_align + recon_coef * loss_recon
                        + smooth_coef * loss_smooth)

                loss_accum = loss_accum + loss
                mean_align += float(loss_align.item())
                mean_recon += float(loss_recon.item())
                mean_smooth += float(loss_smooth.item())
                cnt += 1

                if cnt % self.gradient_length == 0:
                    self.optimizer.zero_grad()
                    loss_accum.backward()
                    if self.is_multi_gpu:
                        self.reduce_parameters()
                    if self.max_grad_norm:
                        trainable_params = [p for p in self.policy.parameters() if p.requires_grad]
                        nn.utils.clip_grad_norm_(trainable_params, self.max_grad_norm)
                    self.optimizer.step()
                    self.policy.detach_hidden_states()
                    loss_accum = 0.0

                self.policy.reset(dones.view(-1))
                self.policy.detach_hidden_states(dones.view(-1))
                if dones.any():
                    prev_h_vis = None

        stats = {
            "stage0_align": mean_align / max(cnt, 1),
            "stage0_recon": mean_recon / max(cnt, 1),
            "stage0_smooth": mean_smooth / max(cnt, 1),
        }

        self.storage.clear()
        self.last_hidden_states = self.policy.get_hidden_states()
        self.policy.detach_hidden_states()
        return stats

    # =========================================================================
    # L_cov helper: batch decorrelation ||Cov(n, m)||_F^2
    # =========================================================================
    @staticmethod
    def _compute_l_cov(n_t: torch.Tensor, m_t: torch.Tensor) -> torch.Tensor:
        B = n_t.shape[0]
        if B < 2:
            return torch.tensor(0.0, device=n_t.device)
        n_c = n_t - n_t.mean(dim=0, keepdim=True)
        m_c = m_t - m_t.mean(dim=0, keepdim=True)
        cov = (n_c.transpose(0, 1) @ m_c) / (B - 1)
        return cov.pow(2).mean()
    # =========================================================================
    # STAGE 1-4: Joint structural + control (old Phase 4)
    # =========================================================================
    def _update_stage_n(self):
        self.num_updates += 1
        stage = self.mvp_stage

        # ----------------------------------------------------------
        # Stage1-simple diagnostic mode:
        # only active for stage == 1 when explicitly enabled
        # ----------------------------------------------------------
        use_simple = (stage == 1) and getattr(self, "use_stage1_simple", False)
        use_mlp_state = (stage == 1) and getattr(self, "use_stage1_mlp_state", False)
        use_no_residual = (stage in [1, 2]) and getattr(self, "use_stage1_no_residual", False)
        use_full_bootstrap = (stage == 1) and getattr(self, "use_full_bootstrap", False)

        n_stage1_modes = (
            int(use_simple)
            + int(use_mlp_state)
            + int(use_no_residual)
            + int(use_full_bootstrap)
        )
        if n_stage1_modes > 1:
            raise ValueError("Only one Stage-1 mode can be enabled at a time")

        diag_mode = use_simple or use_mlp_state or use_no_residual

        if hasattr(self.policy, "use_stage1_simple"):
            self.policy.use_stage1_simple = False
        if hasattr(self.policy, "use_stage1_mlp_state"):
            self.policy.use_stage1_mlp_state = False
        if hasattr(self.policy, "use_stage1_no_residual"):
            self.policy.use_stage1_no_residual = False

        if hasattr(self.policy, "use_stage1_simple"):
            self.policy.use_stage1_simple = use_simple
        if hasattr(self.policy, "use_stage1_mlp_state"):
            self.policy.use_stage1_mlp_state = use_mlp_state
        if hasattr(self.policy, "use_stage1_no_residual"):
            self.policy.use_stage1_no_residual = use_no_residual
        if hasattr(self.policy, "use_stage24_env_gate"):
            self.policy.use_stage24_env_gate = getattr(self, "use_stage24_env_gate", False)

        # ==========================================================
        # 1) parameter freeze / unfreeze
        # ==========================================================

        # First freeze everything conservatively, then selectively unfreeze
        all_named_modules = [
            "cnn", "img_to_latent", "rnn", "vis_proj", "reconstruct_head",
            "student", "film_net", "fusion_mlp",
            "proj_null", "proj_mov", "q_proj",
            "f_auto", "f_in",
            "actor_safe", "meta_gate", "meta_gate_zacc", "meta_commit",
            "diag_mov_to_s", "diag_mlp_state",
        ]
        for name in all_named_modules:
            mod = getattr(self.policy, name, None)
            if mod is not None:
                mod.requires_grad_(False)

        # std separately
        if hasattr(self.policy, "std"):
            try:
                self.policy.std.requires_grad_(False)
            except Exception:
                pass

        # w_beta separately
        if hasattr(self.policy, "w_beta"):
            self.policy.w_beta.requires_grad_(False)

        # ----------------------------
        # A) Stage-1 diagnostic modes
        # ----------------------------
        if diag_mode:
            # vision trainable only in Stage 1; Stage 2 keeps vision frozen
            if stage == 1:
                for name in ["cnn", "img_to_latent", "rnn", "vis_proj"]:
                    mod = getattr(self.policy, name, None)
                    if mod is not None:
                        mod.requires_grad_(True)

            # main execution path
            for name in ["student", "film_net", "fusion_mlp", "proj_mov"]:
                mod = getattr(self.policy, name, None)
                if mod is not None:
                    mod.requires_grad_(True)

            # diagnostic-specific path
            if use_simple:
                mod = getattr(self.policy, "diag_mov_to_s", None)
                if mod is not None:
                    mod.requires_grad_(True)

            if use_mlp_state:
                mod = getattr(self.policy, "diag_mlp_state", None)
                if mod is not None:
                    mod.requires_grad_(True)

            if use_no_residual:
                mod = getattr(self.policy, "f_in", None)
                if mod is not None:
                    mod.requires_grad_(True)

                # Nature'24 env gate: also unfreeze accumulator + z_acc-only gate
                if getattr(self, "use_stage24_env_gate", False):
                    for _name in ["meta_gate_zacc", "q_proj"]:
                        _mod = getattr(self.policy, _name, None)
                        if _mod is not None:
                            _mod.requires_grad_(True)
                    if hasattr(self.policy, "w_beta"):
                        self.policy.w_beta.requires_grad_(True)

                # Stage 2 on no-residual: also train orthogonal projections
                if stage == 2:
                    for _name in ["proj_null","proj_mov"]:
                        _mod = getattr(self.policy, _name, None)
                        if _mod is not None:
                            _mod.requires_grad_(True)

            if hasattr(self.policy, "std"):
                try:
                    self.policy.std.requires_grad_(True)
                except Exception:
                    pass

        # ----------------------------
        # B) Stage-1 full bootstrap
        # ----------------------------
        elif use_full_bootstrap:
            # keep vision trainable
            for name in ["cnn", "img_to_latent", "rnn", "vis_proj"]:
                mod = getattr(self.policy, name, None)
                if mod is not None:
                    mod.requires_grad_(True)

            # train only the main execution path inside FULL architecture
            for name in ["student", "film_net", "fusion_mlp", "proj_mov", "f_in"]:
                mod = getattr(self.policy, name, None)
                if mod is not None:
                    mod.requires_grad_(True)

            if hasattr(self.policy, "std"):
                try:
                    self.policy.std.requires_grad_(True)
                except Exception:
                    pass

            # keep explicitly frozen:
            # proj_null, q_proj, w_beta, f_auto, actor_safe, meta_gate, meta_commit

        # ----------------------------
        # C) Normal full Scheme-B stages
        # ----------------------------
        else:
            # later full stages: vision frozen by default
            for name in ["student", "film_net", "fusion_mlp", "proj_mov", "f_in"]:
                mod = getattr(self.policy, name, None)
                if mod is not None:
                    mod.requires_grad_(True)

            if hasattr(self.policy, "std"):
                try:
                    self.policy.std.requires_grad_(True)
                except Exception:
                    pass

            # stage >= 2 : Nature'24 structure
            if stage >= 2:
                for name in ["proj_null", "q_proj"]:
                    mod = getattr(self.policy, name, None)
                    if mod is not None:
                        mod.requires_grad_(True)

                if hasattr(self.policy, "w_beta"):
                    self.policy.w_beta.requires_grad_(True)

            # stage >= 3 : safety gate
            if stage >= 3:
                for name in ["actor_safe", "meta_gate"]:
                    mod = getattr(self.policy, name, None)
                    if mod is not None:
                        mod.requires_grad_(True)

            # stage >= 4 : commitment/autonomous path
            if stage >= 4:
                for name in ["meta_commit", "f_auto"]:
                    mod = getattr(self.policy, name, None)
                    if mod is not None:
                        mod.requires_grad_(True)

        # ==========================================================
        # 2) loss coefficients
        # ==========================================================
        kl_coef = 0.05
        teacher_sigma = 0.1

        orth_coef = self.lambda_orth if stage >= 2 else 0.0
        tau_coef = self.lambda_tau if stage >= 2 else 0.0
        jac_coef = 0.0
        entropy_coef = self.lambda_e if stage >= 3 else 0.0
        ins_commit_coef = 0.0
        ent_commit_coef = self.lambda_ent_commit if stage >= 4 else 0.0
        usage_coef = 0.0

        # legacy losses disabled
        sparsity_coef = 0.0
        align_coef = 0.0
        hys_coef = 0.0
        insens_coef = 0.0
        cov_coef = 0.0
        smooth_coef = 0.0

        # Stage-1 minimal modes: keep ONLY BC + KL
        # Stage-2 on no-residual: enable L_orth + L_cov for orthogonal distillation
        if diag_mode or use_full_bootstrap:
            if use_no_residual and stage == 2:
                orth_coef = self.lambda_orth
                cov_coef = self.lambda_cov
                tau_coef = 0.0
                entropy_coef = 0.0
                ent_commit_coef = 0.0
            else:
                orth_coef = 0.0
                tau_coef = 0.0
                entropy_coef = 0.0
                ent_commit_coef = 0.0

        if stage >= 4:
            progress = min(1.0, float(self.num_updates) / max(self.rho_anneal_steps, 1))
            rho_target = self.rho_target_start + (self.rho_target_end - self.rho_target_start) * progress
        else:
            rho_target = 0.5

        # ==========================================================
        # 3) stats
        # ==========================================================
        mean_action_loss = 0.0
        mean_kl_loss = 0.0
        mean_sparsity_loss = 0.0
        mean_entropy_loss = 0.0
        mean_hys_loss = 0.0
        mean_insens_loss = 0.0
        mean_orth_loss = 0.0
        mean_jac_loss = 0.0
        mean_tau_loss = 0.0
        mean_cov_loss = 0.0
        mean_smooth_loss = 0.0
        mean_gate_value = 0.0
        mean_commit_value = 0.0
        mean_ins_commit_loss = 0.0
        mean_ent_commit_loss = 0.0
        mean_usage_loss = 0.0

        loss_accum = 0.0
        cnt = 0

        for epoch in range(self.num_learning_epochs):
            self.policy.reset(hidden_states=getattr(self, "last_hidden_states", None))
            self.policy.detach_hidden_states()

            for obs, teacher_obs, _, privileged_actions, dones in self.storage.generator():
                # Noisy branch only needed when actually enabled
                need_noisy_branch = (stage >= 4) and (ins_commit_coef > 0.0 or usage_coef > 0.0)
                state_backup = self._clone_hidden_tuple(self.policy.get_hidden_states()) if need_noisy_branch else None

                # --------------------------------------------------
                # gate overrides by stage
                # --------------------------------------------------
                final_alpha_override = None
                final_alpha_commit_override = None

                if stage == 1:
                    # Stage-1: always force both gates open
                    final_alpha_override = torch.ones((obs.shape[0], 1), device=obs.device, dtype=obs.dtype)
                    final_alpha_commit_override = torch.ones((obs.shape[0], 1), device=obs.device, dtype=obs.dtype)
                elif stage == 2:
                    if use_no_residual and getattr(self, "use_stage24_env_gate", False):
                        final_alpha_override = None
                    else:
                        final_alpha_override = torch.ones((obs.shape[0], 1), device=obs.device, dtype=obs.dtype)

                    final_alpha_commit_override = torch.ones((obs.shape[0], 1), device=obs.device, dtype=obs.dtype)
                elif stage == 3:
                    # Stage-3: learn safety gate, keep commit gate open
                    final_alpha_commit_override = torch.ones((obs.shape[0], 1), device=obs.device, dtype=obs.dtype)

                # --------------------------------------------------
                # forward
                # --------------------------------------------------
                mu_s, z_meas = self.policy.embed_with_gating(
                    obs,
                    blind_mask=None,
                    final_alpha_override=final_alpha_override,
                    final_alpha_commit_override=final_alpha_commit_override,
                )

                gate_logit = self.policy.last_gate_logit
                alpha = self.policy.last_gate_value
                if alpha is not None and alpha.dim() == 1:
                    alpha = alpha.unsqueeze(-1)

                alpha_commit = getattr(self.policy, "last_alpha_commit", None)
                if alpha_commit is not None and alpha_commit.dim() == 1:
                    alpha_commit = alpha_commit.unsqueeze(-1)

                s_t_clean = getattr(self.policy, "last_s_t", None)
                a_exec_clean = getattr(self.policy, "last_mu_exec", None)

                mu_t = privileged_actions

                # --------------------------------------------------
                # BC loss
                # --------------------------------------------------
                # When env gate is active, distill exec branch alone
                # so the gate doesn't collapse toward the safe policy
                use_env_gate = getattr(self, "use_stage24_env_gate", False) and use_no_residual
                if use_env_gate and a_exec_clean is not None:
                    mu_bc = a_exec_clean  # BC on exec branch only
                else:
                    mu_bc = mu_s          # BC on mixed action (default)

                s = torch.tanh(mu_bc)
                t = torch.tanh(mu_t)
                behavior_loss = F.smooth_l1_loss(s, t)

                # Small mixed-action BC: gives gate gradient for switching
                loss_mixed_bc = torch.tensor(0.0, device=mu_s.device)
                mixed_bc_coef = 0.1 if use_env_gate else 0.0
                if mixed_bc_coef > 0.0:
                    s_mix = torch.tanh(mu_s)
                    loss_mixed_bc = F.smooth_l1_loss(s_mix, t)

                kl_loss = torch.tensor(0.0, device=mu_s.device)
                if kl_coef > 0.0 and hasattr(self.policy, "std"):
                    std_s = self.policy.std.expand_as(mu_bc).clamp_min(1e-6)
                    std_t = torch.full_like(std_s, teacher_sigma)
                    kl = torch.log(std_t / std_s) + (std_s**2 + (mu_bc - mu_t)**2) / (2.0 * std_t**2) - 0.5
                    kl_loss = kl.mean()

                # --------------------------------------------------
                # safety gate auxiliary losses
                # --------------------------------------------------
                if alpha is None:
                    alpha = torch.ones((obs.shape[0], 1), device=obs.device, dtype=obs.dtype)

                loss_sparsity = alpha.mean()
                loss_entropy = -(
                    alpha * torch.log(alpha + 1e-6)
                    + (1.0 - alpha) * torch.log(1.0 - alpha + 1e-6)
                ).mean()

                # hysteresis
                if (self.prev_gate is None) or (self.prev_gate.shape != alpha.shape):
                    self.prev_gate = alpha.detach()
                prev = self.prev_gate
                prev = torch.where(dones.view(-1, 1).bool(), alpha.detach(), prev)
                loss_hys = F.relu(alpha - prev).mean()
                self.prev_gate = alpha.detach()

                loss_insens = torch.tensor(0.0, device=mu_s.device)

                # --------------------------------------------------
                # structural losses
                # --------------------------------------------------
                loss_orth = torch.tensor(0.0, device=mu_s.device)
                if orth_coef > 0.0:
                    loss_orth = self.policy.compute_l_orth() if hasattr(self.policy, "compute_l_orth") else torch.tensor(0.0, device=mu_s.device)

                loss_tau = torch.tensor(0.0, device=mu_s.device)
                if tau_coef > 0.0:
                    loss_tau = self.policy.compute_l_tau() if hasattr(self.policy, "compute_l_tau") else torch.tensor(0.0, device=mu_s.device)

                n_t = self.policy.last_n_t
                m_t = self.policy.last_m_t
                loss_cov = torch.tensor(0.0, device=mu_s.device)
                if cov_coef > 0.0 and n_t is not None and m_t is not None:
                    loss_cov = self._compute_l_cov(n_t, m_t)

                # jacobian disabled in minimal pass
                loss_jac = torch.tensor(0.0, device=mu_s.device)

                # --------------------------------------------------
                # commitment losses
                # --------------------------------------------------
                loss_ins_commit = torch.tensor(0.0, device=mu_s.device)
                loss_ent_commit = torch.tensor(0.0, device=mu_s.device)
                loss_usage = torch.tensor(0.0, device=mu_s.device)

                if need_noisy_branch and state_backup is not None:
                    self.policy.reset(hidden_states=state_backup)
                    self.policy.detach_hidden_states()
                    obs_noisy = self.policy.perturb_visual_obs(obs, mode="zero")
                    mu_s_noisy, _ = self.policy.embed_with_gating(obs_noisy, blind_mask=None)
                    s_t_noisy = self.policy.last_s_t
                    a_exec_noisy = self.policy.last_mu_exec

                    if s_t_clean is not None and s_t_noisy is not None:
                        w_commit = alpha_commit.detach()
                        s_diff = (s_t_clean - s_t_noisy).pow(2).mean(dim=-1, keepdim=True)
                        a_diff = (a_exec_clean - a_exec_noisy).pow(2).mean(dim=-1, keepdim=True)
                        loss_ins_commit = (w_commit * (s_diff + a_diff)).mean()

                    loss_ent_commit = -(
                        alpha_commit * torch.log(alpha_commit + 1e-6)
                        + (1.0 - alpha_commit) * torch.log(1.0 - alpha_commit + 1e-6)
                    ).mean()

                    loss_usage = (alpha_commit.mean() - rho_target) ** 2

                    self.policy.reset(hidden_states=state_backup)
                    self.policy.detach_hidden_states()
                    self.policy.embed_with_gating(obs, blind_mask=None)

                elif ent_commit_coef > 0.0 and alpha_commit is not None:
                    loss_ent_commit = -(
                        alpha_commit * torch.log(alpha_commit + 1e-6)
                        + (1.0 - alpha_commit) * torch.log(1.0 - alpha_commit + 1e-6)
                    ).mean()

                loss_smooth = torch.tensor(0.0, device=mu_s.device)

                # --------------------------------------------------
                # total loss
                # --------------------------------------------------
                loss = (
                    behavior_loss
                    + mixed_bc_coef * loss_mixed_bc
                    + kl_coef * kl_loss
                    + orth_coef * loss_orth
                    + tau_coef * loss_tau
                    + jac_coef * loss_jac
                    + entropy_coef * loss_entropy
                    + ins_commit_coef * loss_ins_commit
                    + ent_commit_coef * loss_ent_commit
                    + usage_coef * loss_usage
                    + sparsity_coef * loss_sparsity
                    + hys_coef * loss_hys
                    + insens_coef * loss_insens
                    + cov_coef * loss_cov
                    + smooth_coef * loss_smooth
                )

                # --------------------------------------------------
                # accumulate + step
                # --------------------------------------------------
                loss_accum = loss_accum + loss

                mean_action_loss += float(behavior_loss.item())
                mean_kl_loss += float(kl_loss.item()) if kl_coef > 0.0 else 0.0
                mean_sparsity_loss += float(loss_sparsity.item())
                mean_entropy_loss += float(loss_entropy.item())
                mean_hys_loss += float(loss_hys.item())
                mean_insens_loss += float(loss_insens.item())
                mean_orth_loss += float(loss_orth.item())
                mean_jac_loss += float(loss_jac.item())
                mean_tau_loss += float(loss_tau.item())
                mean_cov_loss += float(loss_cov.item())
                mean_smooth_loss += float(loss_smooth.item())
                mean_gate_value += float(alpha.mean().item()) if alpha is not None else 0.0
                mean_commit_value += float(alpha_commit.mean().item()) if alpha_commit is not None else 0.0
                mean_ins_commit_loss += float(loss_ins_commit.item())
                mean_ent_commit_loss += float(loss_ent_commit.item())
                mean_usage_loss += float(loss_usage.item())
                cnt += 1

                if cnt % self.gradient_length == 0:
                    self.optimizer.zero_grad()
                    loss_accum.backward()
                    if self.is_multi_gpu:
                        self.reduce_parameters()
                    if self.max_grad_norm:
                        trainable_params = [p for p in self.policy.parameters() if p.requires_grad]
                        nn.utils.clip_grad_norm_(trainable_params, self.max_grad_norm)
                    self.optimizer.step()
                    self.policy.detach_hidden_states()
                    loss_accum = 0.0

                self.policy.reset(dones.view(-1))
                self.policy.detach_hidden_states(dones.view(-1))

        # --------------------------------------------------------------
        # periodic re-orthogonalisation
        # --------------------------------------------------------------
        allow_reorth = (not diag_mode) and (not use_full_bootstrap)  # normal full stages
        allow_reorth = allow_reorth or (use_no_residual and stage == 2)  # Stage 2 orthogonal distillation
        if allow_reorth and self.re_orth_period > 0 and self.num_updates % self.re_orth_period == 0:
            if hasattr(self.policy, "re_orthogonalise"):
                self.policy.re_orthogonalise()

        # --------------------------------------------------------------
        # diagnostics
        # --------------------------------------------------------------
        with torch.no_grad():
            if hasattr(self.policy, "w_beta"):
                beta_val = torch.sigmoid(self.policy.w_beta)
                beta_mean = beta_val.mean().item()
                tau_hat = -self.policy.dt / torch.log(1.0 - beta_val + 1e-8)
                tau_hat_mean = tau_hat.mean().item()
            else:
                beta_mean = 0.0
                tau_hat_mean = 0.0

        stats = {
            "stage_action_huber": mean_action_loss / max(cnt, 1),
            "stage_action_kl": mean_kl_loss / max(cnt, 1),
            "stage_gate_mean": mean_gate_value / max(cnt, 1),
            "stage_gate_sparsity": mean_sparsity_loss / max(cnt, 1),
            "stage_gate_entropy": mean_entropy_loss / max(cnt, 1),
            "stage_gate_hys": mean_hys_loss / max(cnt, 1),
            "stage_insens": mean_insens_loss / max(cnt, 1),
            "stage_orth": mean_orth_loss / max(cnt, 1),
            "stage_jac": mean_jac_loss / max(cnt, 1),
            "stage_tau": mean_tau_loss / max(cnt, 1),
            "stage_cov": mean_cov_loss / max(cnt, 1),
            "stage_smooth": mean_smooth_loss / max(cnt, 1),
            "stage_alpha_safe_mean": mean_gate_value / max(cnt, 1),
            "stage_alpha_commit_mean": mean_commit_value / max(cnt, 1),
            "stage_beta_mean": beta_mean,
            "stage_tau_hat_mean": tau_hat_mean,
            "stage_mvp_stage": float(stage),
            "stage_ins_commit": mean_ins_commit_loss / max(cnt, 1),
            "stage_ent_commit": mean_ent_commit_loss / max(cnt, 1),
            "stage_usage": mean_usage_loss / max(cnt, 1),
            "stage_rho_target": rho_target,
            "stage_use_simple": float(use_simple),
            "stage_use_mlp_state": float(use_mlp_state),
            "stage_use_no_residual": float(use_no_residual),
            "stage_use_full_bootstrap": float(use_full_bootstrap),
        }

        with torch.no_grad():
            if hasattr(self.policy, "proj_null"):
                pn_w = self.policy.proj_null.weight
                stats["stage_proj_null_wnorm"] = pn_w.norm().item()
                stats["stage_proj_null_gnorm"] = pn_w.grad.norm().item() if pn_w.grad is not None else 0.0
            if hasattr(self.policy, "proj_mov"):
                pm_w = self.policy.proj_mov.weight
                stats["stage_proj_mov_wnorm"] = pm_w.norm().item()
                stats["stage_proj_mov_gnorm"] = pm_w.grad.norm().item() if pm_w.grad is not None else 0.0
            if hasattr(self.policy, "last_s_t") and self.policy.last_s_t is not None:
                stats["stage_s_t_norm"] = self.policy.last_s_t.norm(dim=-1).mean().item()
            # n_t / m_t norms for orthogonal split monitoring
            n_t = getattr(self.policy, "last_n_t", None)
            m_t = getattr(self.policy, "last_m_t", None)
            if n_t is not None:
                stats["stage_n_t_norm"] = n_t.norm(dim=-1).mean().item()
            if m_t is not None:
                stats["stage_m_t_norm"] = m_t.norm(dim=-1).mean().item()
            for fname in ["f_auto", "f_in", "diag_mov_to_s", "diag_mlp_state"]:
                mod = getattr(self.policy, fname, None)
                if mod is not None:
                    gnorm = sum(p.grad.norm().item() for p in mod.parameters() if p.grad is not None)
                    stats[f"stage_{fname}_gnorm"] = gnorm

        self.storage.clear()
        self.last_hidden_states = self.policy.get_hidden_states()
        self.policy.detach_hidden_states()
        return stats


    def update_baseline(self):
        self.num_updates += 1

        # —— 小超参（先写死，稳了再搬到 __init__）——
        use_tanh_align = True
        kl_coef        = 0.05     # 0.02~0.05
        teacher_sigma  = 0.10     # 0.05~0.20
        recon_coef     = 0.20     # latent→height
        lat_align_coef = 0.00     # 先关；等你有 height_to_latent 再开

        mean_behavior, mean_kl, mean_recon, mean_lat_align = 0.0, 0.0, 0.0, 0.0
        loss_accum, cnt = 0.0, 0

        for epoch in range(self.num_learning_epochs):
            self.policy.reset(hidden_states=self.last_hidden_states)
            self.policy.detach_hidden_states()

            for obs, teacher_obs, _, privileged_actions, dones in self.storage.generator():
                # 1) 学生/老师均值（不采样）
                mu_s = self.policy.act_inference(obs)
                mu_t = privileged_actions

                # 2) 主行为损失：Huber + tanh 对齐
                if use_tanh_align:
                    s = torch.tanh(mu_s)
                    t = torch.tanh(mu_t)
                else:
                    s, t = mu_s, mu_t
                behavior = F.smooth_l1_loss(s, t)  # Huber

                # 3) 小 KL：N(mu_s, σ_s) || N(mu_t, σ_t)
                kl_loss = torch.tensor(0.0, device=mu_s.device)
                if kl_coef > 0.0:
                    std_s = self.policy.action_std.expand_as(mu_s).clamp_min(1e-6)
                    std_t = torch.full_like(std_s, teacher_sigma)
                    kl = torch.log(std_t / std_s) + (std_s**2 + (mu_s - mu_t)**2) / (2.0 * std_t**2) - 0.5
                    kl_loss = kl.mean()
                    behavior = behavior + kl_coef * kl_loss

                # 4) 辅助：latent -> 187-height 重建
                # recon_loss = torch.tensor(0.0, device=mu_s.device)
                # if recon_coef > 0.0 and getattr(self.policy, "reconstruct_head", None) is not None \
                # and getattr(self.policy, "last_visual_latent", None) is not None:
                #     teacher_heights = teacher_obs[..., -187:]
                #     pred_heights = self.policy.reconstruct_head(self.policy.last_visual_latent)
                #     recon_loss = F.mse_loss(pred_heights, teacher_heights)
                #     behavior = behavior + recon_coef * recon_loss


                # 4) 辅助：latent → 187-height 重建
                recon_loss = torch.tensor(0.0, device=mu_s.device)
                # === 统一获取 latent：支持 Visual / Blind ===
                latent = None
                if hasattr(self.policy, "last_visual_latent") and self.policy.last_visual_latent is not None:
                    latent = self.policy.last_visual_latent
                elif hasattr(self.policy, "last_latent") and self.policy.last_latent is not None:
                    latent = self.policy.last_latent

                if recon_coef > 0.0 and getattr(self.policy, "reconstruct_head", None) is not None and latent is not None:
                    teacher_heights = teacher_obs[..., -187:]  # 假设最后187维是height scan
                    pred_heights = self.policy.reconstruct_head(latent)
                    recon_loss = F.mse_loss(pred_heights, teacher_heights)
                    behavior = behavior + recon_coef * recon_loss

                # 5) （可选）height -> latent 对齐
                lat_align = torch.tensor(0.0, device=mu_s.device)
                if lat_align_coef > 0.0 and getattr(self.policy, "height_to_latent", None) is not None \
                and getattr(self.policy, "last_visual_latent", None) is not None:
                    with torch.no_grad():
                        tgt_latent = self.policy.height_to_latent(teacher_obs[..., -187:])
                    lat_align = F.mse_loss(self.policy.last_visual_latent, tgt_latent)
                    behavior = behavior + lat_align_coef * lat_align

                # 累积
                loss_accum = loss_accum + behavior
                mean_behavior += (behavior - kl_coef * kl_loss - recon_coef * recon_loss - lat_align_coef * lat_align).item()
                mean_kl      += kl_loss.item()
                mean_recon   += recon_loss.item()
                mean_lat_align += lat_align.item()
                cnt += 1

                # 梯度步
                if cnt % self.gradient_length == 0:
                    self.optimizer.zero_grad()
                    loss_accum.backward()
                    if self.is_multi_gpu:
                        self.reduce_parameters()
                    if self.max_grad_norm:
                        nn.utils.clip_grad_norm_(self.policy.student.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    self.policy.detach_hidden_states()
                    loss_accum = 0.0

                # 清理 dones 的隐状态
                self.policy.reset(dones.view(-1))
                self.policy.detach_hidden_states(dones.view(-1))

        # 统计
        mean_behavior /= max(cnt, 1)
        mean_kl       /= max(cnt, 1)
        mean_recon    /= max(cnt, 1)
        mean_lat_align/= max(cnt, 1)

        self.storage.clear()
        self.last_hidden_states = self.policy.get_hidden_states()
        self.policy.detach_hidden_states()

        return {"behavior": mean_behavior, "kl": mean_kl, "recon": mean_recon, "lat_align": mean_lat_align}
    # =========================================================================
    # Multi-GPU helpers
    # =========================================================================
    def broadcast_parameters(self):
        model_params = [self.policy.state_dict()]
        torch.distributed.broadcast_object_list(model_params, src=0)
        self.policy.load_state_dict(model_params[0])

    def reduce_parameters(self):
        grads = [param.grad.view(-1) for param in self.policy.parameters() if param.grad is not None]
        if len(grads) == 0:
            return
        all_grads = torch.cat(grads)
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size
        offset = 0
        for param in self.policy.parameters():
            if param.grad is not None:
                numel = param.numel()
                param.grad.data.copy_(all_grads[offset: offset + numel].view_as(param.grad.data))
                offset += numel