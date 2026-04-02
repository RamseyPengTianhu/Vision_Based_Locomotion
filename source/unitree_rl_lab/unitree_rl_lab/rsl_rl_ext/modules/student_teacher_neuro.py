# -----------------------------------------------------------------------------
# StudentTeacherNeuro (Nature 2024 Validation for Visual/Student Policy via PPO)
# -----------------------------------------------------------------------------

from __future__ import annotations
import torch
import torch.nn as nn
from torch.distributions import Normal
from typing import Dict, Optional, Tuple, Union

from rsl_rl.utils import resolve_nn_activation
from .student_visual_policy import Conv2dHeadModel, _to_slice, _to_shape

class StudentTeacherNeuro(nn.Module):
    is_recurrent = False

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        
        # Depth parsing
        depth_slice: Union[slice, list, tuple],
        image_shape: Union[list, tuple],
        history_K: int = 5,
        term_dims: Optional[Dict[str, int]] = None,
        command_term: str = "velocity_commands",

        # Teacher Privileged parsing for Critic
        scan_input_dim: int = 187,

        # Architecture hyperparams
        cnn_latent_size: int = 32,
        rnn_hidden_size: int = 512,
        visual_latent_size: int = 128,
        fusion_dim: int = 256,
        d_null: int = 64,
        d_mov: int = 128,
        z_acc_dim: int = 64,
        s_dim: int = 64,
        visual_kwargs: Optional[Dict] = None,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        safe_hidden_dims=[512, 256, 128],
        activation="elu",
        init_noise_std=1.0,
        noise_std_type="scalar",
        
        # Structural params
        dt: float = 0.02,
        tau_target: float = 0.2,
        gate_temperature: float = 1.0,
        **kwargs,
    ):
        super().__init__()
        
        self.num_actor_obs = num_actor_obs
        self.num_critic_obs = num_critic_obs
        self.scan_input_dim = scan_input_dim
        self.history_K = int(history_K)
        
        self.cnn_latent_size = int(cnn_latent_size)
        self.rnn_hidden_size = int(rnn_hidden_size)
        self.visual_latent_size = int(visual_latent_size)
        self.fusion_dim = int(fusion_dim)
        self.d_null = int(d_null)
        self.d_mov = int(d_mov)
        self.z_acc_dim = int(z_acc_dim)
        self.s_dim = int(s_dim)

        self.dt = float(dt)
        self.tau_target = float(tau_target)
        self.gate_temperature = float(gate_temperature)

        self._act = resolve_nn_activation(activation)

        # ---------------------------------------------------------------------
        # 1. Parse Actor Config (Term Dims)
        # ---------------------------------------------------------------------
        self._depth_slice_raw = _to_slice(depth_slice)
        C, H, W = _to_shape(image_shape)
        self._image_shape_single = (C, H, W)
        
        self._term_dims = term_dims
        self._command_term = command_term
        self._term_slices: Dict[str, slice] = {}
        self._term_slices_all: Dict[str, slice] = {}
        
        if term_dims is not None:
            self._compute_term_slices(term_dims, self.history_K)
            depth_term_name = list(term_dims.keys())[-1]
            depth_flat_dim = term_dims[depth_term_name]
            self._depth_slice = self._term_slices[depth_term_name]
            self.command_dim = term_dims.get(command_term, 3)
        else:
            self._depth_slice = self._depth_slice_raw
            depth_flat_dim = self._depth_slice.stop - self._depth_slice.start
            self.command_dim = 3

        self._depth_flat_dim = depth_flat_dim
        depth_total = self.history_K * depth_flat_dim
        proprio_total = num_actor_obs - depth_total
        assert proprio_total > 0, f"Proprio dim {proprio_total} must be > 0"
        
        self._proprio_total_dim = proprio_total
        self._depth_block_start = proprio_total
        self._proprio_dim = proprio_total // self.history_K

        # ---------------------------------------------------------------------
        # 2. Vision Encoder
        # ---------------------------------------------------------------------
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

        # ---------------------------------------------------------------------
        # 3. Temporal RNN
        # ---------------------------------------------------------------------
        self.rnn = nn.GRU(
            input_size=self.visual_latent_size,
            hidden_size=self.rnn_hidden_size,
            batch_first=True,
        )
        self.vis_proj = nn.Sequential(
            nn.Linear(self.rnn_hidden_size, self.visual_latent_size), nn.Tanh()
        )
        self._h = None

        # ---------------------------------------------------------------------
        # 4. Fusion
        # ---------------------------------------------------------------------
        self._base_dim = proprio_total + self.visual_latent_size
        self.film_net = nn.Sequential(
            nn.Linear(self.command_dim, 64), nn.ELU(),
            nn.Linear(64, 2 * self._base_dim),
        )
        with torch.no_grad():
            self.film_net[-1].weight.zero_()
            self.film_net[-1].bias.zero_()
            self.film_net[-1].bias[:self._base_dim] = 1.0

        self.fusion_mlp = nn.Sequential(
            nn.Linear(self._base_dim, self.fusion_dim), nn.ELU(),
            nn.Linear(self.fusion_dim, self.fusion_dim), nn.ELU(),
        )

        # ---------------------------------------------------------------------
        # 5. Orthogonal Split & Execution state
        # ---------------------------------------------------------------------
        self.proj_null = nn.Linear(self.fusion_dim, self.d_null, bias=False)
        self.proj_mov = nn.Linear(self.fusion_dim, self.d_mov, bias=False)

        self.diag_mov_to_s = nn.Linear(self.d_mov, self.s_dim)
        with torch.no_grad():
            self.diag_mov_to_s.weight.mul_(0.01)
            self.diag_mov_to_s.bias.zero_()

        # ---------------------------------------------------------------------
        # 6. Accumulator & Gate
        # ---------------------------------------------------------------------
        self.q_proj = nn.Sequential(nn.Linear(self.d_null, self.z_acc_dim), nn.Tanh())
        self.w_beta = nn.Parameter(torch.zeros(self.z_acc_dim))
        self._z_acc = None

        self.meta_gate_zacc = nn.Sequential(
            nn.Linear(self.z_acc_dim, 64), nn.ELU(),
            nn.Linear(64, 1)
        )

        # ---------------------------------------------------------------------
        # 7. Exec Actor (Trained)
        # ---------------------------------------------------------------------
        exec_in_dim = proprio_total + self.s_dim
        exec_layers = [nn.Linear(exec_in_dim, actor_hidden_dims[0]), self._act]
        for i in range(len(actor_hidden_dims)):
            if i == len(actor_hidden_dims) - 1:
                exec_layers.append(nn.Linear(actor_hidden_dims[i], num_actions))
            else:
                exec_layers.append(nn.Linear(actor_hidden_dims[i], actor_hidden_dims[i + 1]))
                exec_layers.append(self._act)
        self.actor_exec = nn.Sequential(*exec_layers)

        # ---------------------------------------------------------------------
        # 8. Safe Actor (Frozen)
        # ---------------------------------------------------------------------
        safe_in_dim = proprio_total
        safe_layers = [nn.Linear(safe_in_dim, safe_hidden_dims[0]), self._act]
        for i in range(len(safe_hidden_dims)):
            if i == len(safe_hidden_dims) - 1:
                safe_layers.append(nn.Linear(safe_hidden_dims[i], num_actions))
            else:
                safe_layers.append(nn.Linear(safe_hidden_dims[i], safe_hidden_dims[i + 1]))
                safe_layers.append(self._act)
        self.actor_safe = nn.Sequential(*safe_layers)

        # ---------------------------------------------------------------------
        # 9. Asymmetric Critic (Gets Teacher State: Proprio + Clean Scan)
        # ---------------------------------------------------------------------
        critic_proprio_dim = num_critic_obs - scan_input_dim
        
        self.critic_height_encoder = nn.Sequential(
            nn.Linear(scan_input_dim, 256), self._act,
            nn.Linear(256, 128), self._act,
            nn.Linear(128, visual_latent_size), nn.Tanh()
        )
        
        critic_mlp_in = critic_proprio_dim + visual_latent_size
        critic_layers = [nn.Linear(critic_mlp_in, critic_hidden_dims[0]), self._act]
        for i in range(len(critic_hidden_dims)):
            if i == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[i], 1))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[i], critic_hidden_dims[i + 1]))
                critic_layers.append(self._act)
        self.critic = nn.Sequential(*critic_layers)

        # ---------------------------------------------------------------------
        # 10. Output Distribution
        # ---------------------------------------------------------------------
        if noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        else:
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        Normal.set_default_validate_args(False)
        self.distribution = None
        
        self.last_n_t = None
        self.last_m_t = None
        self.last_alpha = None
        self.last_mu_exec = None
        self.last_mu_safe = None

        if "safe_ckpt_path" in kwargs and kwargs["safe_ckpt_path"]:
            self.load_actor_safe_from_blind_ckpt(kwargs["safe_ckpt_path"])

    def _compute_term_slices(self, term_dims: Dict[str, int], K: int):
        idx = 0
        for name, dim in term_dims.items():
            total_dim = dim * K
            self._term_slices_all[name] = slice(idx, idx + total_dim)
            self._term_slices[name] = slice(idx + total_dim - dim, idx + total_dim)
            idx += total_dim

    def extract_command(self, obs_flat: torch.Tensor) -> torch.Tensor:
        if self._term_dims is not None and self._command_term in self._term_slices:
            return obs_flat[:, self._term_slices[self._command_term]]
        return obs_flat[:, 3:6]

    def reset(self, dones=None):
        if self._h is not None:
            if dones is None:
                self._h.zero_()
            else:
                dones_bool = dones.view(1, -1, 1).expand_as(self._h).bool()
                self._h = torch.where(dones_bool, torch.zeros_like(self._h), self._h)

        if self._z_acc is not None:
            if dones is None:
                self._z_acc.zero_()
            else:
                dones_bool = dones.view(-1, 1).expand_as(self._z_acc).bool()
                self._z_acc = torch.where(dones_bool, torch.zeros_like(self._z_acc), self._z_acc)

    def _ensure_h_ready(self, B, device, dtype):
        if self._h is None or self._h.shape[1] != B:
            self._h = torch.zeros((1, B, self.rnn_hidden_size), device=device, dtype=dtype)

    def _ensure_z_acc_ready(self, B, device, dtype):
        if self._z_acc is None or self._z_acc.shape[0] != B:
            self._z_acc = torch.zeros((B, self.z_acc_dim), device=device, dtype=dtype)

    def load_actor_safe_from_blind_ckpt(self, ckpt_path: str):
        print(f"[StudentTeacherNeuro] Loading blind checkpoint for safe policy from: {ckpt_path}")
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
            
        safe_dict = {}
        target_keys = ["actor.0.weight", "actor.0.bias", "actor.2.weight", "actor.2.bias", "actor.4.weight", "actor.4.bias"]
        safe_keys = ["0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias"]
        
        for tgt_k, safe_k in zip(target_keys, safe_keys):
            found_key = None
            if tgt_k in state_dict:
                found_key = tgt_k
            elif f"student.{tgt_k}" in state_dict:
                found_key = f"student.{tgt_k}"
            elif f"teacher.{tgt_k}" in state_dict:
                found_key = f"teacher.{tgt_k}"
                
            if found_key:
                safe_dict[safe_k] = state_dict[found_key]
            else:
                print(f"[Warning] Could not find {tgt_k} in blind checkpoint!")
                
        missing, unexpected = self.actor_safe.load_state_dict(safe_dict, strict=False)
        for p in self.actor_safe.parameters():
            p.requires_grad_(False)
        self.actor_safe.eval()
        print("[StudentTeacherNeuro] actor_safe parameters are frozen.")

    def act(self, actor_obs, critic_obs=None, **kwargs):
        B = actor_obs.shape[0]
        
        proprio_hist_flat = actor_obs[:, :self._depth_block_start]
        depth_flat = actor_obs[:, self._depth_block_start:]
        
        depth_seq = depth_flat.view(B, self.history_K, self._depth_flat_dim)
        z_latest = depth_seq[:, -1, :].clone()
        z_latest = self.cnn(z_latest)
        z_meas = self.img_to_latent(z_latest)
        
        self._ensure_h_ready(B, z_meas.device, z_meas.dtype)
        # detach() on _h prevents PPO double-backward through the GRU temporal chain
        out, hN = self.rnn(z_meas.unsqueeze(1), self._h.detach())
        self._h = hN
        h_vis = self.vis_proj(out.squeeze(1))

        c_t = self.extract_command(actor_obs)
        x_base = torch.cat([proprio_hist_flat, h_vis], dim=-1)
        film_out = self.film_net(c_t)
        gamma = film_out[:, :self._base_dim]
        beta_film = film_out[:, self._base_dim:]
        x_film = gamma * x_base + beta_film
        
        h_t = self.fusion_mlp(x_film)
        n_t = self.proj_null(h_t)
        m_t = self.proj_mov(h_t)
        
        self.last_n_t = n_t
        self.last_m_t = m_t

        s_t = self.diag_mov_to_s(m_t)
        exec_input = torch.cat([proprio_hist_flat, s_t], dim=-1)
        mu_exec = self.actor_exec(exec_input)
        
        with torch.no_grad():
            mu_safe = self.actor_safe(proprio_hist_flat)

        self._ensure_z_acc_ready(B, n_t.device, n_t.dtype)
        beta_acc = torch.sigmoid(self.w_beta)
        q_t = self.q_proj(n_t)

        # Accumulator: z_t = (1 - β) * z_{t-1} + β * q_t
        # detach() on _z_acc prevents PPO double-backward through the temporal chain
        # while preserving the real integration dynamics for the gate.
        z_acc_new = (1 - beta_acc) * self._z_acc.detach() + beta_acc * q_t
        self._z_acc = z_acc_new

        alpha_logit = self.meta_gate_zacc(z_acc_new)
        alpha = torch.sigmoid(alpha_logit / self.gate_temperature)
        
        self.last_mu_exec = mu_exec
        self.last_mu_safe = mu_safe
        self.last_alpha = alpha

        mu_mix = alpha * mu_exec + (1.0 - alpha) * mu_safe

        std = self.std.expand_as(mu_mix)
        self.distribution = Normal(mu_mix, std)
        return self.distribution.sample()
        
    def act_inference(self, actor_obs, critic_obs=None):
        self.act(actor_obs, critic_obs)
        return self.distribution.mean

    def evaluate(self, critic_obs, **kwargs):
        proprio_priv = critic_obs[:, :-self.scan_input_dim]
        scan = critic_obs[:, -self.scan_input_dim:]
        z = self.critic_height_encoder(scan)
        critic_input = torch.cat([proprio_priv, z], dim=-1)
        return self.critic(critic_input)
    
    # --------------------------------------------------------
    # Structural Loss Query Methods (for PPO)
    # --------------------------------------------------------
    def compute_l_orth(self) -> torch.Tensor:
        W_null = self.proj_null.weight
        W_mov = self.proj_mov.weight
        cross = W_null @ W_mov.t()
        return cross.pow(2).mean()

    def compute_l_tau(self) -> torch.Tensor:
        beta = torch.sigmoid(self.w_beta)
        tau_hat = -self.dt / torch.log((1 - beta).clamp_min(1e-8))
        return ((tau_hat - self.tau_target) ** 2).mean()

    def compute_gate_entropy(self) -> torch.Tensor:
        if self.last_alpha is None:
            return torch.tensor(0.0, device=self.proj_null.weight.device)
        alpha = self.last_alpha
        ent = -(alpha * torch.log(alpha + 1e-6) + (1.0 - alpha) * torch.log(1.0 - alpha + 1e-6))
        return ent.mean()

    # Base class utils
    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(-1)
