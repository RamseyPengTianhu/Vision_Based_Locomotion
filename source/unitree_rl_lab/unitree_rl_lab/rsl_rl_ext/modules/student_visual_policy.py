# rsl_rl/modules/student_visual_policy.py
# Mentor Architecture: vision-only GRU, orthogonal null/mov split,
# leaky evidence accumulator, dual-head action mixer.
from __future__ import annotations
from typing import Optional, Union, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from rsl_rl.modules import StudentTeacher
from .conv2d import Conv2dHeadModel


def _to_slice(s):
    if isinstance(s, slice):
        return s
    return slice(int(s[0]), int(s[1]))


def _to_shape(x):
    return int(x[0]), int(x[1]), int(x[2])


class StudentVisualPolicy(StudentTeacher):
    """
    Mentor-style architecture — Scheme B (separated safety/commitment gates).

    Data path:
        depth -> CNN -> z_meas -> [vision-only GRU] -> h_vis (128)
        concat(proprio_hist, h_vis) -> fusion_mlp -> h_t (fusion_dim)
        h_t -> proj_null -> n_t (d_null)   # null / preparatory
        h_t -> proj_mov  -> m_t (d_mov)    # movement / potent

    Accumulator (preparatory only):
        z_acc = (1-β)z_acc + β·q(n_t)      # leaky integrator

    Gates (Scheme B — separated):
        α_safe   = sigmoid(T * meta_gate([z_acc.detach(), m_t]))    # safety/mixer
        α_commit = sigmoid(T * meta_commit([z_acc.detach(), m_t]))  # commitment

    Autonomous potent state s_t:
        s_auto = s_prev + F_auto([s_prev, c_t])          # autonomous (no vision)
        s_in   = s_prev + F_in([s_prev, m_t, c_t])       # input-driven correction
        s_t    = (1-α_commit) * s_auto + α_commit * s_in

    Action mixer (no-shortcut: m_t NEVER enters π_exec):
        a_exec = actor_exec([proprio, s_t])  # exec only reads s_t
        a_safe = actor_safe(proprio)          # proprio-only fallback
        a = (1-α_safe) a_safe + α_safe a_exec
    """
    is_recurrent = True
    teacher_recurrent = False

    def __init__(
        self,
        num_student_obs: int,
        num_teacher_obs: int,
        num_actions: int,
        *,
        depth_slice: Union[slice, list, tuple],
        image_shape: Union[list, tuple],
        history_K: int = 5,
        # vision & temporal
        cnn_latent_size: int = 32,
        rnn_hidden_size: int = 512,
        visual_latent_size: int = 128,
        # fusion & split
        fusion_dim: int = 256,
        d_null: int = 64,
        d_mov: int = 128,
        z_acc_dim: int = 64,
        # teacher reconstruction/prediction
        use_height_reconstruction: bool = True,
        teacher_height_dim: int = 187,
        # CNN head config
        visual_kwargs: Optional[Dict] = None,
        # MLP configs
        student_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[512, 256, 128],
        safe_hidden_dims=[512, 256, 128],
        activation: str = "elu",
        init_noise_std: float = 0.05,
        # gate
        gate_temperature: float = 1.0,
        # term-aware slicing (recommended)
        # Ordered dict: {term_name: dim_per_step}
        # e.g. {"base_ang_vel":3, "projected_gravity":3, "velocity_commands":3,
        #        "joint_pos_rel":29, "joint_vel_rel":29, "last_action":29,
        #        "forward_depth":3072}
        # The LAST term must be the depth term.
        term_dims: Optional[Dict[str, int]] = None,
        command_term: str = "velocity_commands",  # which term is the command
        # timescale regularization
        dt: float = 0.02,           # control period (1/50 Hz)
        tau_target: float = 0.2,    # desired accumulator timescale (seconds)
        # Scheme B: autonomous potent state
        s_dim: int = 64,            # potent state dimension
        f_auto_hidden: int = 128,   # F_auto hidden size
        f_in_hidden: int = 128,     # F_in hidden size
        **kwargs,
    ):
        self._depth_slice_raw = _to_slice(depth_slice)
        C, H, W = _to_shape(image_shape)
        self._image_shape_single: Tuple[int, int, int] = (C, H, W)
        self.history_K = int(history_K)

        self.cnn_latent_size = int(cnn_latent_size)
        self.rnn_hidden_size = int(rnn_hidden_size)
        self.visual_latent_size = int(visual_latent_size)
        self.fusion_dim = int(fusion_dim)
        self.d_null = int(d_null)
        self.d_mov = int(d_mov)
        self.z_acc_dim = int(z_acc_dim)

        self.use_height_reconstruction = bool(use_height_reconstruction)
        self.teacher_height_dim = int(teacher_height_dim)
        self.gate_temperature = float(gate_temperature)
        self.dt = float(dt)
        self.tau_target = float(tau_target)
        self.s_dim = int(s_dim)

        # ---- Term-aware slicing (per-term history layout) ----
        # IsaacLab layout: [term1×K, term2×K, ..., depth×K]
        self._term_dims = term_dims  # may be None
        self._command_term = command_term
        self._term_slices: Dict[str, slice] = {}   # latest-frame slice per term
        self._term_slices_all: Dict[str, slice] = {}  # full K-frame slice per term

        if term_dims is not None:
            self._compute_term_slices(term_dims, self.history_K)
            depth_term_name = list(term_dims.keys())[-1]  # last term = depth
            depth_flat_dim = term_dims[depth_term_name]
            # Override depth_slice with auto-computed one (latest frame)
            self._depth_slice = self._term_slices[depth_term_name]
            self.command_dim = term_dims.get(command_term, 3)
        else:
            # Fallback: use raw depth_slice
            self._depth_slice = self._depth_slice_raw
            depth_flat_dim = self._depth_slice.stop - self._depth_slice.start
            self.command_dim = 3  # default

        self._depth_flat_dim = depth_flat_dim
        depth_total = self.history_K * depth_flat_dim
        proprio_total = num_student_obs - depth_total
        if proprio_total <= 0:
            raise ValueError(
                f"Invalid proprio_total={proprio_total}. "
                f"num_student_obs={num_student_obs}, depth_total={depth_total}."
            )
        self._proprio_total_dim = proprio_total
        self._depth_block_start = proprio_total
        self._proprio_dim = proprio_total // self.history_K

        print(f"[StudentVisualPolicy] Mentor architecture data layout:")
        print(f"  num_student_obs={num_student_obs}, history_K={self.history_K}")
        print(f"  proprio_dim={self._proprio_dim}/step, proprio_total={proprio_total}")
        print(f"  depth_dim={depth_flat_dim}/frame, depth_total={depth_total}")
        if term_dims:
            for name, sl in self._term_slices.items():
                print(f"  term '{name}': latest_slice=[{sl.start}:{sl.stop}]")
        print(f"  command_term='{command_term}', command_dim={self.command_dim}")

        # actor_exec (= self.student from parent) input: proprio_total + s_dim
        # Scheme B: exec reads [proprio, s_t], NOT [proprio, m_t]
        new_num_student_obs = proprio_total + self.s_dim

        super().__init__(
            num_student_obs=new_num_student_obs,
            num_teacher_obs=num_teacher_obs,
            num_actions=num_actions,
            student_hidden_dims=student_hidden_dims,
            teacher_hidden_dims=teacher_hidden_dims,
            activation=activation,
            init_noise_std=init_noise_std,
            **kwargs,
        )

        # ================================================================
        # 0) Diagnostic Layer (Temporary Bypass)
        # ================================================================
        self.use_stage1_simple = False
        self.use_stage1_mlp_state = False
        self.use_stage1_no_residual = False
        self.use_stage24_env_gate = False  # Nature'24 functional gate (z_acc-only)

        self.diag_mov_to_s = nn.Linear(self.d_mov, self.s_dim)
        with torch.no_grad():
            self.diag_mov_to_s.weight.mul_(0.01)
            self.diag_mov_to_s.bias.zero_()

        
        # MLP diagnostic path: m_t -> s_t
        self.diag_mlp_state = nn.Sequential(
            nn.Linear(self.d_mov, 128),
            nn.ELU(),
            nn.Linear(128, self.s_dim),
        )
        with torch.no_grad():
            # make the last layer small so the initial s_t is gentle
            self.diag_mlp_state[-1].weight.mul_(0.01)
            self.diag_mlp_state[-1].bias.zero_()

        # ================================================================
        # 1) Vision encoder: depth -> z_meas
        # ================================================================
        defaults = dict(
            channels=[16, 32, 32], kernel_sizes=[5, 3, 3],
            strides=[2, 2, 1], hidden_sizes=[128],
        )
        if visual_kwargs:
            defaults.update(visual_kwargs)

        self.cnn = Conv2dHeadModel(
            image_shape=(C, H, W),
            output_size=self.cnn_latent_size,
            **defaults,
        )
        self.img_to_latent = nn.Sequential(
            nn.Linear(self.cnn_latent_size, 128), nn.ELU(),
            nn.Linear(128, self.visual_latent_size), nn.Tanh(),
        )

        # ================================================================
        # 2) Vision-only GRU + output projection
        # ================================================================
        self.rnn = nn.GRU(
            input_size=self.visual_latent_size,
            hidden_size=self.rnn_hidden_size,
            batch_first=True,
        )
        self.vis_proj = nn.Sequential(
            nn.Linear(self.rnn_hidden_size, self.visual_latent_size),
            nn.Tanh(),
        )
        # ================================================================
        # 3) Visual predictor (uncertainty proxy)
        # ================================================================
        # self.visual_predictor = nn.Sequential(
        #     nn.Linear(self.rnn_hidden_size, 256), nn.ELU(),
        #     nn.Linear(256, self.visual_latent_size), nn.Tanh(),
        # )

        # ================================================================
        # 4) Reconstruction head (optional)
        # ================================================================
        self.reconstruct_head: nn.Module | None = (
            nn.Linear(self.visual_latent_size, self.teacher_height_dim)
            if self.use_height_reconstruction else None
        )

        # ================================================================
        # 5) Teacher latent encoder (frozen target)
        # ================================================================
        from rsl_rl.utils import resolve_nn_activation
        _act = resolve_nn_activation(activation)
        self.height_to_latent = nn.Sequential(
            nn.Linear(self.teacher_height_dim, 256), _act,
            nn.Linear(256, 128), _act,
            nn.Linear(128, self.visual_latent_size), nn.Tanh(),
        )
        for p in self.height_to_latent.parameters():
            p.requires_grad = False

        # ================================================================
        # 6) FiLM fusion: cmd -> (gamma, beta), x_base = [proprio, h_vis]
        #    x_film = gamma * x_base + beta, h_t = fusion_mlp(x_film)
        # ================================================================
        self._base_dim = proprio_total + self.visual_latent_size
        # FiLM generator: command -> (gamma, beta) for base feature
        self.film_net = nn.Sequential(
            nn.Linear(self.command_dim, 64), nn.ELU(),
            nn.Linear(64, 2 * self._base_dim),  # gamma + beta
        )
        # Initialize FiLM to identity: gamma=1, beta=0
        with torch.no_grad():
            self.film_net[-1].weight.zero_()
            self.film_net[-1].bias.zero_()
            self.film_net[-1].bias[:self._base_dim] = 1.0  # gamma init = 1
        # fusion_mlp takes film-modulated base feature
        self.fusion_mlp = nn.Sequential(
            nn.Linear(self._base_dim, self.fusion_dim),
            nn.ELU(),
            nn.Linear(self.fusion_dim, self.fusion_dim),
            nn.ELU(),
        )

        # ================================================================
        # 7) Orthogonal null/mov projections
        # ================================================================
        self.proj_null = nn.Linear(self.fusion_dim, self.d_null, bias=False)
        self.proj_mov = nn.Linear(self.fusion_dim, self.d_mov, bias=False)

        # ================================================================
        # 8) Leaky evidence accumulator
        # ================================================================
        self.q_proj = nn.Sequential(
            nn.Linear(self.d_null, self.z_acc_dim), nn.Tanh(),
        )
        self.w_beta = nn.Parameter(torch.zeros(self.z_acc_dim))  # sigmoid -> ~0.5

        # ================================================================
        # 9) Safety gate: α_safe = sigmoid(T * meta_gate([z_acc.detach(), m_t]))
        # ================================================================
        self.meta_gate = nn.Sequential(
            nn.Linear(self.z_acc_dim + self.d_mov, 64), nn.ELU(),
            nn.Linear(64, 1),
        )

        # Nature'24 functional gate: z_acc-only (no m_t)
        self.meta_gate_zacc = nn.Sequential(
            nn.Linear(self.z_acc_dim, 64), nn.ELU(),
            nn.Linear(64, 1),
        )

        # ================================================================
        # 9b) Commitment gate: α_commit (Scheme B)
        # ================================================================
        self.meta_commit = nn.Sequential(
            nn.Linear(self.z_acc_dim + self.d_mov, 64), nn.ELU(),
            nn.Linear(64, 1),
        )

        # ================================================================
        # 9c) F_auto: autonomous dynamics (NO visual / m_t input)
        #      s_next = s + F_auto([s, c_t])   (MLP residual)
        # ================================================================
        self.f_auto = nn.Sequential(
            nn.Linear(self.s_dim + self.command_dim, f_auto_hidden), nn.ELU(),
            nn.Linear(f_auto_hidden, self.s_dim),
        )
        # Init near-zero so initial s updates are small
        with torch.no_grad():
            self.f_auto[-1].weight.mul_(0.01)
            self.f_auto[-1].bias.zero_()

        # ================================================================
        # 9d) F_in: input-driven correction (injects m_t)
        #      s_next = s + F_in([s, m_t, c_t])   (MLP residual)
        # ================================================================
        self.f_in = nn.Sequential(
            nn.Linear(self.s_dim + self.d_mov + self.command_dim, f_in_hidden), nn.ELU(),
            nn.Linear(f_in_hidden, self.s_dim),
        )
        with torch.no_grad():
            self.f_in[-1].weight.mul_(0.01)
            self.f_in[-1].bias.zero_()

        # ================================================================
        # 10) Safe actor (proprio-only fallback)
        # ================================================================
        _act_cls = nn.ELU if activation == "elu" else nn.ReLU
        safe_layers = []
        in_d = proprio_total
        for hd in safe_hidden_dims:
            safe_layers += [nn.Linear(in_d, hd), _act_cls()]
            in_d = hd
        safe_layers.append(nn.Linear(in_d, num_actions))
        self.actor_safe = nn.Sequential(*safe_layers)

        # ================================================================
        # Runtime caches & buffers
        # ================================================================
        self._h: torch.Tensor | None = None       # GRU hidden [1,B,H]
        self._z_acc: torch.Tensor | None = None   # accumulator [B, z_acc_dim]
        self._s: torch.Tensor | None = None        # potent state [B, s_dim]
        self._s_prev: torch.Tensor | None = None   # previous s (for curvature)

        self.last_gate_logit: torch.Tensor | None = None
        self.last_gate_value: torch.Tensor | None = None  # α_safe (backward compat)
        self.last_alpha_safe: torch.Tensor | None = None
        self.last_alpha_commit: torch.Tensor | None = None
        self.last_commit_logit: torch.Tensor | None = None
        self.last_visual_latent: torch.Tensor | None = None
        self.last_visual_latent_used: torch.Tensor | None = None
        # self.last_predicted_latent: torch.Tensor | None = None
        self.last_h_vis: torch.Tensor | None = None
        self.last_h_t: torch.Tensor | None = None
        self.last_n_t: torch.Tensor | None = None
        self.last_m_t: torch.Tensor | None = None
        self.last_s_t: torch.Tensor | None = None
        self.last_mu_exec: torch.Tensor | None = None
        self.last_mu_safe: torch.Tensor | None = None
        self.last_mu_mixed: torch.Tensor | None = None

        print(f"[StudentVisualPolicy] Scheme B Mentor arch initialized:")
        print(f"  Vision GRU: in={self.visual_latent_size}, hidden={self.rnn_hidden_size}")
        print(f"  FiLM fusion: cmd_dim={self.command_dim} -> base({self._base_dim}) -> {self.fusion_dim}")
        print(f"  Null/Mov split: d_null={self.d_null}, d_mov={self.d_mov}")
        print(f"  Accumulator: z_acc_dim={self.z_acc_dim}")
        print(f"  Potent state: s_dim={self.s_dim}")
        print(f"  Gate temp={self.gate_temperature}")
        print(f"  actor_exec input={new_num_student_obs} ([proprio, s_t])")
        print(f"  actor_safe input={proprio_total}")

    # ================================================================
    # Hidden state management
    # ================================================================
    def _ensure_h_ready(self, N: int, device, dtype):
        if (self._h is None) or (self._h.shape[1] != N):
            self._h = torch.zeros((1, N, self.rnn_hidden_size), device=device, dtype=dtype)

    def _ensure_z_acc_ready(self, N: int, device, dtype):
        if (self._z_acc is None) or (self._z_acc.shape[0] != N):
            self._z_acc = torch.zeros((N, self.z_acc_dim), device=device, dtype=dtype)

    def _ensure_s_ready(self, N: int, device, dtype):
        if (self._s is None) or (self._s.shape[0] != N):
            self._s = torch.zeros((N, self.s_dim), device=device, dtype=dtype)
            self._s_prev = torch.zeros((N, self.s_dim), device=device, dtype=dtype)

    def get_hidden_states(self):
        return (self._h, self._z_acc, self._s)

    def detach_hidden_states(self, dones=None):
        if self._h is not None:
            self._h = self._h.detach()
        if self._z_acc is not None:
            self._z_acc = self._z_acc.detach()
        if self._s is not None:
            self._s = self._s.detach()
        if self._s_prev is not None:
            self._s_prev = self._s_prev.detach()

    def reset(self, dones=None, hidden_states=None):
        if hidden_states is not None:
            # Support both 2-tuple (legacy) and 3-tuple (Scheme B)
            if len(hidden_states) == 3:
                h, z_acc, s = hidden_states
            else:
                h, z_acc = hidden_states
                s = None
            self._h = None if h is None else h.clone()
            self._z_acc = None if z_acc is None else z_acc.clone()
            if s is not None:
                self._s = s.clone()
                self._s_prev = s.clone()
            return
        if (self._h is None) and (self._z_acc is None) and (self._s is None):
            return
        if dones is None:
            if self._h is not None:
                self._h = torch.zeros_like(self._h)
            if self._z_acc is not None:
                self._z_acc = torch.zeros_like(self._z_acc)
            if self._s is not None:
                self._s = torch.zeros_like(self._s)
                self._s_prev = torch.zeros_like(self._s_prev)
            return
        # per-env reset
        if self._h is not None:
            d = dones.view(-1).to(dtype=torch.bool, device=self._h.device)
            if d.numel() == self._h.shape[1]:
                new_h = self._h.clone()
                new_h[:, d, :] = 0.0
                self._h = new_h
        if self._z_acc is not None:
            d = dones.view(-1).to(dtype=torch.bool, device=self._z_acc.device)
            if d.numel() == self._z_acc.shape[0]:
                new_z = self._z_acc.clone()
                new_z[d, :] = 0.0
                self._z_acc = new_z
        if self._s is not None:
            d = dones.view(-1).to(dtype=torch.bool, device=self._s.device)
            if d.numel() == self._s.shape[0]:
                new_s = self._s.clone()
                new_s[d, :] = 0.0
                self._s = new_s
                new_sp = self._s_prev.clone()
                new_sp[d, :] = 0.0
                self._s_prev = new_sp

    # ================================================================
    # Term-aware slicing (per-term history layout)
    # ================================================================
    def _compute_term_slices(self, term_dims: Dict[str, int], K: int):
        """
        Compute obs_flat slices for each term under per-term history layout.
        IsaacLab layout: [term1×K, term2×K, ..., termN×K]
        Each term block has K contiguous copies; latest frame is the LAST one.
        """
        offset = 0
        for name, dim in term_dims.items():
            block_size = dim * K
            # Full block: all K frames
            self._term_slices_all[name] = slice(offset, offset + block_size)
            # Latest frame: last dim-sized chunk in the block
            latest_start = offset + (K - 1) * dim
            self._term_slices[name] = slice(latest_start, latest_start + dim)
            offset += block_size

    def extract_command(self, obs_flat: torch.Tensor) -> torch.Tensor:
        """
        Extract latest-frame command vector from obs_flat.
        If term_dims was provided, uses auto-computed slice.
        Otherwise returns zeros (safe fallback for FiLM identity init).
        Applies tanh clipping for numerical stability.
        """
        if self._command_term in self._term_slices:
            c_t = obs_flat[:, self._term_slices[self._command_term]]  # [B, cmd_dim]
        else:
            B = obs_flat.shape[0]
            c_t = torch.zeros(B, self.command_dim,
                              device=obs_flat.device, dtype=obs_flat.dtype)
        return torch.tanh(c_t)  # clip to [-1,1]

    # ================================================================
    # Perturbation helper
    # ================================================================
    def perturb_visual_obs(self, obs: torch.Tensor, mode: str = "noise",
                           std: float = 0.1, delay_k: int = 2):
        depth = obs[:, self._depth_slice]
        obs_pert = obs.clone()
        if mode == "zero":
            obs_pert[:, self._depth_slice] = 0.0
        else:
            obs_pert[:, self._depth_slice] = depth + std * torch.randn_like(depth)
        return obs_pert

    # ================================================================
    # Main forward: returns mixed action mu
    # ================================================================
    def _embed_visual(
        self,
        obs_flat: torch.Tensor,
        blind_mask: torch.Tensor = None,
        *,
        final_alpha_override: torch.Tensor = None,
        final_alpha_commit_override: torch.Tensor = None,
    ) -> torch.Tensor:
        B = obs_flat.shape[0]
        C, H, W = self._image_shape_single

        # 0) unpack obs (per-term history layout)
        proprio_hist = obs_flat[:, :self._proprio_total_dim]          # [B, proprio_total]
        current_depth = obs_flat[:, self._depth_slice].reshape(B, C, H, W)

        # 1) vision encoding
        z_img = self.cnn(current_depth)
        z_meas = self.img_to_latent(z_img)                           # [B, 128]
        self.last_visual_latent = z_meas

        # blind mask (Phase1 evidence dropout)
        if blind_mask is not None:
            if blind_mask.dim() == 1:
                blind_mask = blind_mask.unsqueeze(-1)
            blind_mask = blind_mask.to(device=z_meas.device, dtype=z_meas.dtype)
            z_meas_used = z_meas * blind_mask
        else:
            z_meas_used = z_meas
        self.last_visual_latent_used = z_meas_used

        # 2) vision-only GRU
        self._ensure_h_ready(B, z_meas_used.device, z_meas_used.dtype)
        out, hN = self.rnn(z_meas_used.unsqueeze(1), self._h)
        self._h = hN
        h_raw = out.squeeze(1)                                       # [B, rnn_hidden]

        # project to h_vis
        h_vis = self.vis_proj(h_raw)                                 # [B, 128]
        self.last_h_vis = h_vis

        # 3) visual predictor (from GRU hidden, for uncertainty)
        # z_pred = self.visual_predictor(h_raw)                        # [B, 128]
        # self.last_predicted_latent = z_pred

        # 4) FiLM fusion: cmd -> (gamma, beta), x_base=[proprio, h_vis]
        x_base = torch.cat([proprio_hist, h_vis], dim=-1)            # [B, base_dim]
        c_t = self.extract_command(obs_flat)                         # [B, cmd_dim]

        film_out = self.film_net(c_t)                                # [B, 2*base_dim]
        gamma = film_out[:, :self._base_dim]                         # [B, base_dim]
        beta_ = film_out[:, self._base_dim:]                         # [B, base_dim]
        x_film = gamma * x_base + beta_

        h_t = self.fusion_mlp(x_film)                                # [B, fusion_dim]
        self.last_h_t = h_t

        # 5) orthogonal split
        n_t = self.proj_null(h_t)                                    # [B, d_null]
        m_t = self.proj_mov(h_t)                                     # [B, d_mov]
        self.last_n_t = n_t
        self.last_m_t = m_t

        # ==========================================================
        # Diagnostic bypasses: remove recurrent/autonomous state path
        # ==========================================================
        if self.use_stage1_simple and self.use_stage1_mlp_state:
            raise ValueError("use_stage1_simple and use_stage1_mlp_state cannot both be True")

        if self.use_stage1_simple or self.use_stage1_mlp_state:
            self._ensure_s_ready(B, m_t.device, m_t.dtype)
            self._s_prev = self._s

            if self.use_stage1_mlp_state:
                s_t = self.diag_mlp_state(m_t)
            else:
                s_t = self.diag_mov_to_s(m_t)

            self._s = s_t
            self.last_s_t = s_t

            # keep minimal cache compatibility
            zero_gate = torch.zeros((B, 1), device=m_t.device, dtype=m_t.dtype)
            one_gate = torch.ones((B, 1), device=m_t.device, dtype=m_t.dtype)
            big_pos = torch.full((B, 1), 20.0, device=m_t.device, dtype=m_t.dtype)

            self.last_gate_logit = big_pos
            self.last_gate_value = one_gate
            self.last_alpha_safe = one_gate
            self.last_commit_logit = big_pos
            self.last_alpha_commit = one_gate

            exec_in = torch.cat([proprio_hist, s_t], dim=-1)
            mu_exec = self.student(exec_in)
            mu_safe = self.actor_safe(proprio_hist)

            alpha_safe = one_gate
            if final_alpha_override is not None:
                ov = final_alpha_override
                if ov.dim() == 1:
                    ov = ov.unsqueeze(-1)
                alpha_safe = ov.to(device=mu_exec.device, dtype=mu_exec.dtype)

            mu = (1 - alpha_safe) * mu_safe + alpha_safe * mu_exec

            self.last_mu_exec = mu_exec
            self.last_mu_safe = mu_safe
            self.last_mu_mixed = mu

            return mu

        if self.use_stage1_no_residual:
            self._ensure_s_ready(B, m_t.device, m_t.dtype)
            s_prev = self._s
            self._s_prev = s_prev

            c_t = self.extract_command(obs_flat)

            # no residual: s_t = F_in([s_prev, m_t, c_t])
            s_t = self.f_in(torch.cat([s_prev, m_t, c_t], dim=-1))

            self._s = s_t
            self.last_s_t = s_t

            # ----------------------------------------------------------
            # Mode B: Nature'24 functional gate (z_acc-only)
            # ----------------------------------------------------------
            if self.use_stage24_env_gate:
                # run accumulator: n_t → q_proj → z_acc
                self._ensure_z_acc_ready(B, n_t.device, n_t.dtype)
                q_t = self.q_proj(n_t)
                beta = torch.sigmoid(self.w_beta)
                self._z_acc = (1 - beta) * self._z_acc + beta * q_t

                # z_acc-only gate
                gate_logit = self.meta_gate_zacc(self._z_acc.detach())
                self.last_gate_logit = gate_logit
                alpha_safe = torch.sigmoid(self.gate_temperature * gate_logit)
                if final_alpha_override is not None:
                    ov = final_alpha_override
                    if ov.dim() == 1:
                        ov = ov.unsqueeze(-1)
                    alpha_safe = ov.to(device=alpha_safe.device, dtype=alpha_safe.dtype)
                self.last_gate_value = alpha_safe
                self.last_alpha_safe = alpha_safe

                # commit gate not used in this mode
                one_gate = torch.ones((B, 1), device=m_t.device, dtype=m_t.dtype)
                big_pos = torch.full((B, 1), 20.0, device=m_t.device, dtype=m_t.dtype)
                self.last_commit_logit = big_pos
                self.last_alpha_commit = one_gate

            # ----------------------------------------------------------
            # Mode A: old no-residual diagnostic (gate = 1)
            # ----------------------------------------------------------
            else:
                one_gate = torch.ones((B, 1), device=m_t.device, dtype=m_t.dtype)
                big_pos = torch.full((B, 1), 20.0, device=m_t.device, dtype=m_t.dtype)

                self.last_gate_logit = big_pos
                self.last_gate_value = one_gate
                self.last_alpha_safe = one_gate
                self.last_commit_logit = big_pos
                self.last_alpha_commit = one_gate

                alpha_safe = one_gate
                if final_alpha_override is not None:
                    ov = final_alpha_override
                    if ov.dim() == 1:
                        ov = ov.unsqueeze(-1)
                    alpha_safe = ov.to(device=one_gate.device, dtype=one_gate.dtype)

            exec_in = torch.cat([proprio_hist, s_t], dim=-1)
            mu_exec = self.student(exec_in)
            mu_safe = self.actor_safe(proprio_hist)

            mu = (1 - alpha_safe) * mu_safe + alpha_safe * mu_exec

            self.last_mu_exec = mu_exec
            self.last_mu_safe = mu_safe
            self.last_mu_mixed = mu

            return mu
        # ==========================================================

        # 6) leaky evidence accumulator
        self._ensure_z_acc_ready(B, n_t.device, n_t.dtype)
        q_t = self.q_proj(n_t)                                       # [B, z_acc_dim]
        beta = torch.sigmoid(self.w_beta)                            # [z_acc_dim]
        self._z_acc = (1 - beta) * self._z_acc + beta * q_t

        # 7a) safety gate: α_safe = sigmoid(T * meta_gate([z_acc.detach(), m_t]))
        gate_in = torch.cat([self._z_acc.detach(), m_t], dim=-1)
        gate_logit = self.meta_gate(gate_in)                         # [B, 1]
        self.last_gate_logit = gate_logit
        alpha_safe = torch.sigmoid(self.gate_temperature * gate_logit)
        if final_alpha_override is not None:
            ov = final_alpha_override
            if ov.dim() == 1:
                ov = ov.unsqueeze(-1)
            alpha_safe = ov.to(device=alpha_safe.device, dtype=alpha_safe.dtype)
        self.last_alpha_safe = alpha_safe
        self.last_gate_value = alpha_safe  # backward compat

        # 7b) commitment gate: α_commit = sigmoid(T * meta_commit([z_acc.detach(), m_t]))
        commit_logit = self.meta_commit(gate_in)                     # [B, 1]
        self.last_commit_logit = commit_logit
        alpha_commit = torch.sigmoid(self.gate_temperature * commit_logit)

        if final_alpha_commit_override is not None:
            ov = final_alpha_commit_override
            if ov.dim() == 1:
                ov = ov.unsqueeze(-1)
            alpha_commit = ov.to(device=alpha_commit.device, dtype=alpha_commit.dtype)

        self.last_alpha_commit = alpha_commit

        # # 8) autonomous potent state s_t update
        # self._ensure_s_ready(B, m_t.device, m_t.dtype)
        # s_prev = self._s                                             # [B, s_dim]
        # self._s_prev = s_prev                                        # cache for curvature

        # c_t = self.extract_command(obs_flat)                         # [B, cmd_dim]
        # # F_auto: autonomous path (no vision, no m_t)
        # s_auto = s_prev + self.f_auto(torch.cat([s_prev, c_t], dim=-1))
        # # F_in: input-driven correction (injects m_t)
        # s_in = s_prev + self.f_in(torch.cat([s_prev, m_t, c_t], dim=-1))
        # # Commit-gated mixing
        # s_t = (1 - alpha_commit) * s_auto + alpha_commit * s_in
        # self._s = s_t
        # self.last_s_t = s_t


        # 8) autonomous potent state s_t update (FULL NON-RESIDUAL)
        self._ensure_s_ready(B, m_t.device, m_t.dtype)
        s_prev = self._s                                             # [B, s_dim]
        self._s_prev = s_prev                                        # cache for curvature

        c_t = self.extract_command(obs_flat)                         # [B, cmd_dim]

        # Non-residual autonomous path
        s_auto = self.f_auto(torch.cat([s_prev, c_t], dim=-1))

        # Non-residual input-driven path
        s_in = self.f_in(torch.cat([s_prev, m_t, c_t], dim=-1))

        # Commit-gated mixing
        s_t = (1 - alpha_commit) * s_auto + alpha_commit * s_in

        self._s = s_t
        self.last_s_t = s_t

        # 9) dual-head action mixer — exec reads [proprio, s_t], NOT m_t!
        exec_in = torch.cat([proprio_hist, s_t], dim=-1)             # [B, proprio + s_dim]
        mu_exec = self.student(exec_in)                              # actor_exec
        mu_safe = self.actor_safe(proprio_hist)                      # actor_safe
        mu = (1 - alpha_safe) * mu_safe + alpha_safe * mu_exec       # mixed

        self.last_mu_exec = mu_exec
        self.last_mu_safe = mu_safe
        self.last_mu_mixed = mu

        return mu

        

    # ================================================================
    # Interface overrides (rsl_rl compatible)
    # ================================================================
    def update_distribution(self, observations):
        mu = self._embed_visual(observations, blind_mask=None)
        self.distribution = torch.distributions.Normal(mu, self.std)

    def act(self, observations):
        self.update_distribution(observations)
        return self.distribution.sample()

    def act_inference(self, observations):
        return self._embed_visual(observations, blind_mask=None)

    def forward(self, observations):
        """For ONNX export / standard forward."""
        return self._embed_visual(observations, blind_mask=None)

    def embed_with_gating(self, observations, blind_mask=None, **kw):
        """
        Returns:
            mu: [B, num_actions] mixed action
            z_meas: sensory latent used for Phase 1 alignment
        """
        mu = self._embed_visual(observations, blind_mask=blind_mask, **kw)
        return mu, self.last_visual_latent_used

    @property
    def action_std(self):
        return self.std

    # ================================================================
    # Loss helpers (called from trainer)
    # ================================================================
    def compute_l_orth(self) -> torch.Tensor:
        """L_orth = mean(||W_null @ W_mov^T||^2)  (mean-normalized for stability)"""
        W_null = self.proj_null.weight  # [d_null, fusion_dim]
        W_mov = self.proj_mov.weight    # [d_mov, fusion_dim]
        cross = W_null @ W_mov.t()      # [d_null, d_mov]
        return cross.pow(2).mean()

    def compute_l_tau(self) -> torch.Tensor:
        """L_tau = mean((tau_hat - tau_target)^2)"""
        beta = torch.sigmoid(self.w_beta)
        tau_hat = -self.dt / torch.log((1 - beta).clamp_min(1e-8))
        return ((tau_hat - self.tau_target) ** 2).mean()

    def load_actor_safe_from_blind_ckpt(self, ckpt_path: str):
        """
        Load a pre-trained blind walking policy's student weights into actor_safe.
        The blind policy's `student` MLP must have the same architecture as `actor_safe`.
        """
        import os
        if not os.path.exists(ckpt_path):
            print(f"[WARNING] Blind checkpoint not found: {ckpt_path}")
            return

        ckpt = torch.load(ckpt_path, map_location="cpu")
        if "model_state_dict" in ckpt:
            sd = ckpt["model_state_dict"]
        else:
            sd = ckpt

        # Extract student.* keys from blind checkpoint
        student_sd = {}
        for k, v in sd.items():
            if k.startswith("student."):
                # Map student.X -> X (actor_safe is nn.Sequential with same structure)
                new_key = k.replace("student.", "")
                student_sd[new_key] = v

        if not student_sd:
            print(f"[WARNING] No 'student.*' keys found in checkpoint: {ckpt_path}")
            return

        # Verify shapes match
        safe_sd = self.actor_safe.state_dict()
        for k in student_sd:
            if k in safe_sd:
                if student_sd[k].shape != safe_sd[k].shape:
                    print(f"[ERROR] Shape mismatch for actor_safe.{k}: "
                          f"blind={student_sd[k].shape} vs safe={safe_sd[k].shape}")
                    return
            else:
                print(f"[WARNING] Key '{k}' from blind student not in actor_safe, skipping")

        # Load weights
        missing, unexpected = self.actor_safe.load_state_dict(student_sd, strict=False)
        if missing:
            print(f"[WARNING] Missing keys in actor_safe: {missing}")
        if unexpected:
            print(f"[WARNING] Unexpected keys from blind student: {unexpected}")

        # Freeze actor_safe by default (will be unfrozen when needed)
        self.actor_safe.requires_grad_(False)
        print(f"[StudentVisualPolicy] ✅ Loaded blind policy into actor_safe from: {ckpt_path}")
        print(f"  Keys loaded: {list(student_sd.keys())}")

    @torch.no_grad()
    def re_orthogonalise(self):
        """
        Paper-aligned periodic re-orthogonalisation (Algorithm 1):
        1) Qnull = qr(Unull); Unull = Qnull
        2) Umov = Umov - Unull (Unull^T Umov)
        3) Qmov  = qr(Umov);  Umov  = Qmov

        Our implementation stores W_null = Unull^T and W_mov = Umov^T (row projections).
        So we convert to U space (columns), perform the exact steps, then convert back.
        """
        # Current weights (row form)
        Wn = self.proj_null.weight.data  # [d_null, fusion_dim]  = Unull^T
        Wm = self.proj_mov.weight.data   # [d_mov,  fusion_dim]  = Umov^T

        # Preserve per-row norms (optional but matches your previous behavior)
        # Row norms in W correspond to column norms in U
        Wn_norms = Wn.norm(dim=1, keepdim=True).clamp_min(1e-8)
        Wm_norms = Wm.norm(dim=1, keepdim=True).clamp_min(1e-8)

        # Convert to U (column) form: Unull = Wn^T, Umov = Wm^T
        Un = Wn.t()  # [fusion_dim, d_null]
        Um = Wm.t()  # [fusion_dim, d_mov]

        # ---- (1) QR orthonormalise Unull columns ----
        # torch.linalg.qr returns Q with orthonormal columns (reduced mode)
        Qn, _ = torch.linalg.qr(Un, mode="reduced")  # Qn: [fusion_dim, d_null]
        Un = Qn

        # ---- (2) Project Umov onto orthogonal complement of span(Unull) ----
        # Um <- Um - Un (Un^T Um)
        Um = Um - Un @ (Un.t() @ Um)  # [fusion_dim, d_mov]

        # Safety: warn if any mov column is near-zero after projection
        col_norms = Um.norm(dim=0)
        if (col_norms < 1e-6).any():
            print("[WARN] re_orth: some mov columns near-zero after projection")

        # ---- (3) QR orthonormalise Umov columns ----
        Qm, _ = torch.linalg.qr(Um, mode="reduced")  # Qm: [fusion_dim, d_mov]
        Um = Qm

        # Convert back to W (row) form: Wn = Un^T, Wm = Um^T
        Wn_new = Un.t()  # [d_null, fusion_dim]
        Wm_new = Um.t()  # [d_mov,  fusion_dim]

        # Restore original row norms (optional). This keeps scale similar to pre-projection.
        Wn_new = Wn_new / Wn_new.norm(dim=1, keepdim=True).clamp_min(1e-8) * Wn_norms
        Wm_new = Wm_new / Wm_new.norm(dim=1, keepdim=True).clamp_min(1e-8) * Wm_norms

        # Write back
        self.proj_null.weight.data.copy_(Wn_new)
        self.proj_mov.weight.data.copy_(Wm_new)