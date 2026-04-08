# -----------------------------------------------------------------------------
# ActorCriticNeuro (Theory-First 2024/2025 Version)
# -----------------------------------------------------------------------------

from __future__ import annotations
from typing import Optional

import math
import torch
import torch.nn as nn
from torch.distributions import Normal
from rsl_rl.utils import resolve_nn_activation


class ActorCriticNeuro(nn.Module):
    is_recurrent = False

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        scan_input_dim: int = 187,
        history_len: int = 5,
        height_latent_dim: int = 128,
        fusion_dim: int = 256,
        d_null: int = 64,
        d_mov: int = 128,
        z_acc_dim: int = 64,
        s_dim: int = 64,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        safe_hidden_dims=[512, 256, 128],
        activation="elu",
        init_noise_std=1.0,
        noise_std_type="scalar",
        dt: float = 0.02,
        tau_target: float = 0.2,
        gate_temperature: float = 1.0,
        action_readout_mode: str = "m",   # "m" or "s"
        **kwargs,
    ):
        super().__init__()
        self.num_actor_obs = num_actor_obs
        self.num_critic_obs = num_critic_obs
        self.scan_input_dim = scan_input_dim
        self.history_len = history_len
        self.height_latent_dim = height_latent_dim
        self.fusion_dim = fusion_dim
        self.d_null = d_null
        self.d_mov = d_mov
        self.z_acc_dim = z_acc_dim
        self.s_dim = s_dim
        self.persistent_z_acc = kwargs.get('persistent_z_acc', False)
        self._in_rollout = False  # flag set by PPONeuro to distinguish rollout vs update

        self.dt = dt
        self.tau_target = tau_target
        self.action_readout_mode = action_readout_mode
        self.force_alpha = kwargs.get("force_alpha", None)  # None = learned, 0.0 = baseline

        # Gate temperature: fixed (Stage 0-2) or learnable (Stage 3+)
        self.learnable_temperature = kwargs.get("learnable_temperature", False)
        if self.learnable_temperature:
            import math as _math
            _temp_init = max(min(gate_temperature, 1.99), 0.11)  # clamp to valid range
            _w_init = _math.log((_temp_init - 0.1) / (2.1 - _temp_init))  # inverse sigmoid
            self.w_temp = nn.Parameter(torch.tensor(_w_init, dtype=torch.float32))
            print(f"[ActorCriticNeuro] Learnable temperature enabled, init={gate_temperature:.2f}")
        else:
            self.gate_temperature = gate_temperature

        # Stage 4: Evidence collapse (soft continuous decay)
        self.collapse_coef = kwargs.get("collapse_coef", 0.0)

        assert action_readout_mode in ["m", "s"], "action_readout_mode must be 'm' or 's'"

        assert num_actor_obs % history_len == 0, (
            f"num_actor_obs ({num_actor_obs}) must be divisible by history_len ({history_len})"
        )
        self.single_step_dim = num_actor_obs // history_len
        self.proprio_dim = self.single_step_dim - scan_input_dim
        assert self.proprio_dim > 0, (
            f"Invalid proprio_dim={self.proprio_dim}. "
            f"single_step_dim={self.single_step_dim}, scan_input_dim={scan_input_dim}"
        )

        self.activation = resolve_nn_activation(activation)

        print(f"[ActorCriticNeuro 24/25] num_actor_obs={num_actor_obs}, history={history_len}")
        print(f"[ActorCriticNeuro 24/25] proprio_dim={self.proprio_dim}, scan_dim={self.scan_input_dim}")
        print(f"[ActorCriticNeuro 24/25] d_null={d_null}, d_mov={d_mov}, z_acc_dim={z_acc_dim}")
        print(f"[ActorCriticNeuro 24/25] readout={action_readout_mode}")

        # ---------------------------------------------------------------------
        # 1) Height / Terrain Encoder
        # ---------------------------------------------------------------------
        self.height_encoder = nn.Sequential(
            nn.Linear(scan_input_dim, 256), self.activation,
            nn.Linear(256, 128), self.activation,
            nn.Linear(128, height_latent_dim), nn.Tanh(),
        )

        # ---------------------------------------------------------------------
        # 2) Fusion trunk
        #    Input: [proprio history flat, current scan latent]
        #    Minimal-invasive reuse of current design
        # ---------------------------------------------------------------------
        # Command routing: velocity_commands do NOT enter null path
        self.cmd_dim = 3
        self.cmd_slice = slice(9, 12)  # velocity_commands indices in proprio

        # Fusion input: per-frame [proprio_no_cmd_t, z_t]
        self.base_dim = (self.proprio_dim - self.cmd_dim) + height_latent_dim  # 96 + 128 = 224
        self.fusion_mlp = nn.Sequential(
            nn.Linear(self.base_dim, fusion_dim), self.activation,
            nn.Linear(fusion_dim, fusion_dim), self.activation,
        )

        # ---------------------------------------------------------------------
        # 3) 2024-style split heads
        # ---------------------------------------------------------------------
        self.proj_null = nn.Linear(fusion_dim, d_null, bias=False)  # preparation latent (no cmd)
        self.proj_mov = nn.Linear(fusion_dim + self.cmd_dim, d_mov, bias=False)  # movement intent (with cmd)


        # ---------------------------------------------------------------------
        # 4) Accumulator on null path
        # ---------------------------------------------------------------------
        self.q_proj = nn.Linear(d_null, z_acc_dim)

        # beta init from tau_target
        beta_init = 1.0 - math.exp(-dt / max(tau_target, 1e-6))
        beta_init = min(max(beta_init, 1e-4), 1.0 - 1e-4)
        w_beta_init = math.log(beta_init / (1.0 - beta_init))
        self.w_beta = nn.Parameter(torch.tensor(w_beta_init, dtype=torch.float32))

        # ---------------------------------------------------------------------
        # 5) Commitment gate
        # ---------------------------------------------------------------------
        self.meta_gate_zacc = nn.Sequential(
            nn.Linear(z_acc_dim, 64), self.activation,
            nn.Linear(64, 1),
        )

        # ---------------------------------------------------------------------
        # 6) Post-commit autonomous motor progression
        #    This is the key addition for 2025-style regime shift
        # ---------------------------------------------------------------------
        self.mov_auto = nn.Sequential(
            nn.Linear(d_mov, d_mov), self.activation,
            nn.Linear(d_mov, d_mov),
        )

        # Optional bottleneck for committed motor state
        self.diag_mov_to_s = nn.Sequential(
            nn.Linear(d_mov, 128), self.activation,
            nn.Linear(128, s_dim),
        )

        # ---------------------------------------------------------------------
        # 7) Actor exec: [proprio_hist_flat, m_commit or s_commit] -> action
        # ---------------------------------------------------------------------
        proprio_flat_dim = self.proprio_dim * history_len
        if action_readout_mode == "m":
            actor_exec_input_dim = proprio_flat_dim + d_mov
        else:
            actor_exec_input_dim = proprio_flat_dim + s_dim
        self.actor_exec_input_dim = actor_exec_input_dim

        actor_layers = [nn.Linear(actor_exec_input_dim, actor_hidden_dims[0]), self.activation]
        for i in range(len(actor_hidden_dims)):
            if i == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[i], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[i], actor_hidden_dims[i + 1]))
                actor_layers.append(self.activation)
        self.actor_exec = nn.Sequential(*actor_layers)

        # ---------------------------------------------------------------------
        # 8) Safe actor (kept, but NOT on main theory path)
        # ---------------------------------------------------------------------
        safe_input_dim = proprio_flat_dim
        safe_layers = [nn.Linear(safe_input_dim, safe_hidden_dims[0]), self.activation]
        for i in range(len(safe_hidden_dims)):
            if i == len(safe_hidden_dims) - 1:
                safe_layers.append(nn.Linear(safe_hidden_dims[i], num_actions))
            else:
                safe_layers.append(nn.Linear(safe_hidden_dims[i], safe_hidden_dims[i + 1]))
                safe_layers.append(self.activation)
        self.actor_safe = nn.Sequential(*safe_layers)

        # ---------------------------------------------------------------------
        # 9) Critic
        #    Keep current design: [privileged proprio, current scan latent]
        # ---------------------------------------------------------------------
        critic_proprio_dim = num_critic_obs - scan_input_dim
        critic_mlp_in = critic_proprio_dim + height_latent_dim

        critic_layers = [nn.Linear(critic_mlp_in, critic_hidden_dims[0]), self.activation]
        for i in range(len(critic_hidden_dims)):
            if i == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[i], 1))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[i], critic_hidden_dims[i + 1]))
                critic_layers.append(self.activation)
        self.critic = nn.Sequential(*critic_layers)

        # ---------------------------------------------------------------------
        # 10) Action Distribution
        # ---------------------------------------------------------------------
        if noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        else:
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        Normal.set_default_validate_args(False)
        self.distribution = None

        # ---------------------------------------------------------------------
        # 11) Debug / tracking buffers
        # ---------------------------------------------------------------------
        self.last_z = None                 # last scan embedding in history loop
        self.last_h_t = None               # last shared latent in history loop
        self.last_n_t = None               # final n_t
        self.last_m_t = None               # final committed motor state
        self.last_m_raw = None             # final raw movement state
        self.last_q_t = None               # final q_t
        self.last_alpha = None             # final alpha
        self.last_z_acc = None             # final accumulated evidence
        self.last_mu_exec = None
        self.last_mu_safe = None
        self.last_mu_mixed = None
        self.last_s_t = None               # final bottleneck state if used

        # Optional blind safe checkpoint
        if "safe_ckpt_path" in kwargs and kwargs["safe_ckpt_path"]:
            self.load_actor_safe_from_blind_ckpt(kwargs["safe_ckpt_path"])

        for p in self.actor_safe.parameters():
            p.requires_grad_(False)
        self.actor_safe.eval()

    # -------------------------------------------------------------------------
    # Cross-stage checkpoint compatibility
    # -------------------------------------------------------------------------
    def load_state_dict(self, state_dict, strict=True):
        """Handle missing keys when loading older-stage checkpoints.
        
        e.g. Stage 2 checkpoint won't have 'w_temp' (added in Stage 3).
        We load with strict=False, then warn about genuinely missing keys.
        """
        result = super().load_state_dict(state_dict, strict=False)
        # Expected missing keys when upgrading stages
        expected_missing = {"w_temp"}
        unexpected_missing = set(result.missing_keys) - expected_missing
        if unexpected_missing:
            print(f"[ActorCriticNeuro][Warning] Unexpected missing keys: {unexpected_missing}")
        if result.missing_keys:
            actual_missing = set(result.missing_keys) & expected_missing
            if actual_missing:
                print(f"[ActorCriticNeuro] New params initialized from scratch: {actual_missing}")
        if result.unexpected_keys:
            print(f"[ActorCriticNeuro][Warning] Unexpected keys in checkpoint: {result.unexpected_keys}")
        return result

    # -------------------------------------------------------------------------
    # Optional: load blind walking checkpoint into actor_safe
    # -------------------------------------------------------------------------
    def load_actor_safe_from_blind_ckpt(self, ckpt_path: str):
        print(f"[ActorCriticNeuro] Loading blind checkpoint for safe policy from: {ckpt_path}")
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]

        safe_dict = {}
        target_keys = [
            "actor.0.weight", "actor.0.bias",
            "actor.2.weight", "actor.2.bias",
            "actor.4.weight", "actor.4.bias",
        ]
        safe_keys = [
            "0.weight", "0.bias",
            "2.weight", "2.bias",
            "4.weight", "4.bias",
        ]

        for tgt_k, safe_k in zip(target_keys, safe_keys):
            found_key = None
            if tgt_k in state_dict:
                found_key = tgt_k
            elif f"student.{tgt_k}" in state_dict:
                found_key = f"student.{tgt_k}"
            elif f"teacher.{tgt_k}" in state_dict:
                found_key = f"teacher.{tgt_k}"

            if found_key is not None:
                safe_dict[safe_k] = state_dict[found_key]
            else:
                print(f"[ActorCriticNeuro][Warning] Could not find {tgt_k} in blind checkpoint.")

        missing, unexpected = self.actor_safe.load_state_dict(safe_dict, strict=False)
        print(f"[ActorCriticNeuro] actor_safe loaded. Missing: {missing}, Unexpected: {unexpected}")

        for p in self.actor_safe.parameters():
            p.requires_grad_(False)
        self.actor_safe.eval()
        print("[ActorCriticNeuro] actor_safe parameters are frozen.")

    # -------------------------------------------------------------------------
    # Process actor obs: return full history
    # -------------------------------------------------------------------------
    def _process_actor_obs(self, actor_obs):
        B = actor_obs.shape[0]
        obs = actor_obs.view(B, self.history_len, self.single_step_dim)

        proprio_hist = obs[..., :self.proprio_dim]              # [B, H, P]
        scan_hist = obs[..., self.proprio_dim:]                 # [B, H, S]
        proprio_hist_flat = proprio_hist.reshape(B, -1)         # [B, H*P]

        return proprio_hist, scan_hist, proprio_hist_flat

    def _forward_core(
        self,
        actor_obs,
        zero_null: bool = False,
        zero_potent: bool = False,
        force_alpha: Optional[float] = None,
        z_acc_init: Optional[torch.Tensor] = None,
    ):
        B = actor_obs.shape[0]
        proprio_hist, scan_hist, proprio_hist_flat = self._process_actor_obs(actor_obs)
        device = actor_obs.device
        dtype = actor_obs.dtype

        # safe actor retained only for logging / fallback baseline
        with torch.no_grad():
            mu_safe = self.actor_safe(proprio_hist_flat)

        beta = torch.sigmoid(self.w_beta)

        # Use persistent z_acc if provided, otherwise start from zero
        if z_acc_init is not None:
            z_acc = z_acc_init.clone()  # clone to detach from inference mode
        else:
            z_acc = torch.zeros(B, self.z_acc_dim, device=device, dtype=dtype)
        m_commit = torch.zeros(B, self.d_mov, device=device, dtype=dtype)

        last_z = None
        last_h = None
        last_n = None
        last_m_raw = None
        last_q = None
        last_alpha = None

        H = proprio_hist.shape[1]
        for t in range(H):
            proprio_t = proprio_hist[:, t, :]                        # [B, P=99]
            cmd_t = proprio_t[:, self.cmd_slice]                     # [B, 3]
            proprio_no_cmd = torch.cat([
                proprio_t[:, :9], proprio_t[:, 12:]
            ], dim=-1)                                               # [B, 96]

            scan_t = scan_hist[:, t, :]                              # [B, S]
            z_t = self.height_encoder(scan_t)                        # [B, Z]

            x_base = torch.cat([proprio_no_cmd, z_t], dim=-1)        # [B, 96+128=224]
            h_t = self.fusion_mlp(x_base)                            # [B, fusion_dim]

            n_t = self.proj_null(h_t)                                # preparation (no cmd)
            m_raw = self.proj_mov(torch.cat([h_t, cmd_t], dim=-1))   # movement (with cmd)

            if zero_null:
                n_t = torch.zeros_like(n_t)
            if zero_potent:
                m_raw = torch.zeros_like(m_raw)

            q_t = self.q_proj(n_t)                               # evidence sample

            # -------------------------------------------------------------
            # Stage 3 Fix: Double-counting prevention during persistent window
            # -------------------------------------------------------------
            if z_acc_init is None:
                update_this_step = True
            else:
                update_this_step = (t == self.history_len - 1)

            if update_this_step:
                # Stage 4: Evidence Collapse — Soft Continuous Decay
                # Applied ONCE per forward pass, together with z_acc update
                if self.collapse_coef > 0.0 and last_alpha is not None:
                    z_acc = z_acc * (1.0 - last_alpha * self.collapse_coef)
                z_acc = (1.0 - beta) * z_acc + beta * q_t

            if force_alpha is None:
                alpha_logit = self.meta_gate_zacc(z_acc)
                # Learnable or fixed temperature
                if self.learnable_temperature:
                    temperature = torch.sigmoid(self.w_temp) * 2.0 + 0.1  # range [0.1, 2.1]
                else:
                    temperature = self.gate_temperature
                alpha_t = torch.sigmoid(alpha_logit / temperature)
            else:
                alpha_t = torch.full((B, 1), float(force_alpha), device=device, dtype=dtype)

            # 2025-style committed motor state:
            # pre-commit: follow current sensory-driven m_raw
            # post-commit: increasingly rely on autonomous motor progression
            m_auto = self.mov_auto(m_commit)
            m_commit = (1.0 - alpha_t) * m_raw + alpha_t * m_auto

            last_z = z_t
            last_h = h_t
            last_n = n_t
            last_m_raw = m_raw
            last_q = q_t
            last_alpha = alpha_t

        if self.action_readout_mode == "m":
            feat = m_commit
            s_t = None
        else:
            s_t = self.diag_mov_to_s(m_commit)
            feat = s_t

        exec_input = torch.cat([proprio_hist_flat, feat], dim=-1)
        mu_exec = self.actor_exec(exec_input)

        return {
            "mu_exec": mu_exec,
            "mu_safe": mu_safe,
            "last_z": last_z,
            "last_h_t": last_h,
            "last_n_t": last_n,
            "last_m_raw": last_m_raw,
            "last_m_t": m_commit,
            "last_q_t": last_q,
            "last_alpha": last_alpha,
            "last_z_acc": z_acc,
            "last_s_t": s_t,
        }

    # -------------------------------------------------------------------------
    # Actor forward: theory-first 24/25 path
    #   alpha controls commitment, not safe mixing
    #   final output is mu_exec
    # -------------------------------------------------------------------------
    def act(self, actor_obs, critic_obs=None, **kwargs):
        # Resolve z_acc_init for _forward_core
        z_acc_init = None
        if self.persistent_z_acc:
            if self._in_rollout:
                # Rollout: z_acc was set by PPONeuro before this call
                z_acc_init = getattr(self, '_z_acc_persistent', None)
            elif actor_obs.shape[-1] > self.num_actor_obs:
                # PPO update: z_acc is appended to the end of actor_obs
                z_acc_init = actor_obs[:, -self.z_acc_dim:]
                actor_obs = actor_obs[:, :-self.z_acc_dim]
            # else: inference/eval mode — z_acc_init stays None, accumulate from window
        out = self._forward_core(actor_obs, force_alpha=self.force_alpha, z_acc_init=z_acc_init)

        self.last_z = out["last_z"]
        self.last_h_t = out["last_h_t"]
        self.last_n_t = out["last_n_t"]
        self.last_m_raw = out["last_m_raw"]
        self.last_m_t = out["last_m_t"]
        self.last_q_t = out["last_q_t"]
        self.last_alpha = out["last_alpha"]
        self.last_z_acc = out["last_z_acc"]
        self.last_s_t = out["last_s_t"]
        self.last_mu_exec = out["mu_exec"]
        self.last_mu_safe = out["mu_safe"]

        # Theory-first version: alpha is a commitment variable,
        # not a safe/exec mixing coefficient.
        mu_final = out["mu_exec"]
        self.last_mu_mixed = mu_final

        if hasattr(self, "std"):
            std = self.std.expand_as(mu_final)
        else:
            std = self.log_std.exp().expand_as(mu_final)

        self.distribution = Normal(mu_final, std)
        return self.distribution.sample()

    # -------------------------------------------------------------------------
    # Deterministic inference
    # -------------------------------------------------------------------------
    def act_inference(self, actor_obs, critic_obs=None):
        self.act(actor_obs, critic_obs)
        return self.distribution.mean

    # -------------------------------------------------------------------------
    # Ablation inference
    #   zero_null=True    -> remove preparation evidence
    #   zero_potent=True  -> remove raw movement signal
    #   force_alpha=0.0   -> fully input-driven
    #   force_alpha=1.0   -> fully autonomous progression
    # -------------------------------------------------------------------------
    def act_inference_ablation(
        self,
        actor_obs,
        zero_null: bool = False,
        zero_potent: bool = False,
        force_alpha: Optional[float] = None,
    ):
        out = self._forward_core(
            actor_obs,
            zero_null=zero_null,
            zero_potent=zero_potent,
            force_alpha=force_alpha,
        )
        return out["mu_exec"]

    # -------------------------------------------------------------------------
    # Critic evaluation
    # -------------------------------------------------------------------------
    def evaluate(self, critic_obs, **kwargs):
        proprio_priv = critic_obs[:, :-self.scan_input_dim]
        scan = critic_obs[:, -self.scan_input_dim:]
        z = self.height_encoder(scan)
        critic_input = torch.cat([proprio_priv, z], dim=-1)
        return self.critic(critic_input)

    # -------------------------------------------------------------------------
    # Structural losses
    # -------------------------------------------------------------------------
    def compute_l_orth(self) -> torch.Tensor:
        # Orthogonality constraint on the SHARED fusion_dim subspace only.
        # proj_mov has extra cmd_dim columns — exclude them.
        W_null = self.proj_null.weight                            # [d_null, fusion_dim]
        fusion_dim = W_null.shape[1]
        W_mov = self.proj_mov.weight[:, :fusion_dim].detach()     # [d_mov, fusion_dim] (exclude cmd cols)
        cross = W_null @ W_mov.t()                                # [d_null, d_mov]
        return cross.pow(2).mean()

    def compute_l_tau(self) -> torch.Tensor:
        beta = torch.sigmoid(self.w_beta)
        tau_hat = -self.dt / torch.log((1.0 - beta).clamp_min(1e-8))
        return ((tau_hat - self.tau_target) ** 2).mean()

    def compute_l_cov(self) -> torch.Tensor:
        # Optional: can keep low-weight or turn off in PPO
        if self.last_n_t is None or self.last_m_t is None:
            return torch.tensor(0.0, device=self.proj_null.weight.device)

        n_t = self.last_n_t
        m_t = self.last_m_t
        B = n_t.shape[0]
        if B < 2:
            return torch.tensor(0.0, device=n_t.device)

        n_c = n_t - n_t.mean(dim=0, keepdim=True)
        m_c = m_t - m_t.mean(dim=0, keepdim=True)
        cov = (n_c.transpose(0, 1) @ m_c) / (B - 1)
        return cov.pow(2).mean()

    def compute_gate_entropy(self) -> torch.Tensor:
        if self.last_alpha is None:
            return torch.tensor(0.0, device=self.proj_null.weight.device)
        alpha = self.last_alpha
        ent = -(alpha * torch.log(alpha + 1e-6) + (1.0 - alpha) * torch.log(1.0 - alpha + 1e-6))
        return ent.mean()

    # -------------------------------------------------------------------------
    # PPO interface utils
    # -------------------------------------------------------------------------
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

    # -------------------------------------------------------------------------
    # No cross-step hidden state reset needed in this version
    # -------------------------------------------------------------------------
    def reset(self, dones=None):
        return