# rsl_rl/modules/student_teacher_blind.py
from __future__ import annotations
from typing import Optional, Union, Dict, Tuple
import torch
import torch.nn as nn
from rsl_rl.modules import StudentTeacher


class StudentTeacherBlind(StudentTeacher):
    """
    Observation history (T steps of flat obs) -> MLP encoder -> GRU (single-step advance, TBPTT) -> 187-d latent,
    then use this latent as a proxy for teacher's height-scan (for auxiliary loss or distillation).

    Also exposes:
      - self.last_latent : the latest latent (for auxiliary losses)
      - self.reconstruct_head : optional head to reconstruct teacher height-scan (187-d) from latent
    """
    is_recurrent = True        # Mark as recurrent for runner (hidden state management)
    teacher_recurrent = False

    
    def __init__(
        self,
        num_student_obs: int,
        num_teacher_obs: int,
        num_actions: int,
        *,
        history_length: int = 1,
        latent_size: int = 187,
        rnn_hidden_size: int = 512,
        encoder_hidden_dims: list = [256, 128],
        use_height_reconstruction: bool = True,
        teacher_height_dim: int = 187,
        student_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[512, 256, 128],
        activation: str = "elu",
        init_noise_std: float = 0.05,
        
        **kwargs,
    ):
        # === Step 1: Save all necessary config (no nn.Module yet!) ===
        self.history_length = int(history_length)
        self.latent_size = int(latent_size)
        self.rnn_hidden_size = int(rnn_hidden_size)
        self.use_height_reconstruction = bool(use_height_reconstruction)
        self.teacher_height_dim = int(teacher_height_dim)
        self.encoder_input_dim = self.history_length * num_student_obs

        if self.latent_size != self.teacher_height_dim:
            raise ValueError(f"latent_size ({self.latent_size}) should match teacher_height_dim ({self.teacher_height_dim}).")

        # === Step 2: Call parent constructor FIRST ===
        super().__init__(
            num_student_obs=num_student_obs,
            num_teacher_obs=num_teacher_obs,
            num_actions=num_actions,
            student_hidden_dims=student_hidden_dims,
            teacher_hidden_dims=teacher_hidden_dims,
            activation=activation,
            init_noise_std=init_noise_std,
            **kwargs,
        )

        # === Step 3: NOW it's safe to create and assign nn.Modules ===
        enc_layers = []
        in_dim = self.encoder_input_dim
        for hidden_dim in encoder_hidden_dims:
            enc_layers.append(nn.Linear(in_dim, hidden_dim))
            if activation == "elu":
                enc_layers.append(nn.ELU())
            elif activation == "relu":
                enc_layers.append(nn.ReLU())
            else:
                raise NotImplementedError(f"Activation {activation} not supported.")
            in_dim = hidden_dim
        enc_layers.append(nn.Linear(in_dim, self.latent_size))
        self.encoder_mlp = nn.Sequential(*enc_layers)

        # Create GRU
        self._rnn = nn.LSTM(
            input_size=self.latent_size,
            hidden_size=self.rnn_hidden_size,
            num_layers=1,
            batch_first=True
        )

        # For RSL-RL exporter compatibility: provide memory_s.rnn
        self.memory_s = type('MemoryS', (), {'rnn': self._rnn})()
        self.output_mlp = nn.Sequential(
            nn.Linear(self.rnn_hidden_size, self.latent_size),
            nn.Tanh(),
        )

        self.reconstruct_head = (
            nn.Linear(self.latent_size, self.teacher_height_dim) if self.use_height_reconstruction else None
        )

        # Runtime caches (these are NOT nn.Modules, so OK to set anytime)
        self._hidden: torch.Tensor | None = None   # h
        self._cell: torch.Tensor | None = None     # c
        self.last_latent: torch.Tensor | None = None

        print(
            f"[StudentTeacherBlind] history_len={self.history_length} "
            f"obs_dim={num_student_obs} encoder_in={self.encoder_input_dim} "
            f"rnn_hidden={self.rnn_hidden_size} latent_size={self.latent_size} "
            f"use_height_recon={self.use_height_reconstruction}"
        )
        self.num_obs = num_student_obs  # ← 关键！确保 exporter 读到正确的 obs dim


        # ✅ ALIGN WITH StudentTeacherVisual: ensure cfg exists like ActorCritic would
        # This is critical for ONNX export via rsl_rl.utils.exporter
        if not hasattr(self, 'cfg') or self.cfg is None:
            self.cfg = {}
        # The student policy uses ORIGINAL observation dimension (no replacement)
        self.cfg["num_observations"] = num_student_obs



    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Standard forward for ONNX export and inference.
        Ignores history, latent, GRU — uses only current policy observation.
        This matches act_inference behavior and satisfies PolicyExporter.
        """
        # observations should be [N, num_student_obs] (e.g., 480)
        return self.student(observations)
    # ---------------- hidden state management ----------------
    def _ensure_hidden_ready(self, N: int, device, dtype):
        """Ensure both hidden and cell states are initialized with shape [1, N, hidden_size]"""
        if (self._hidden is None) or (self._hidden.shape[1] != N):
            self._hidden = torch.zeros((1, N, self.rnn_hidden_size), device=device, dtype=dtype)
            self._cell = torch.zeros((1, N, self.rnn_hidden_size), device=device, dtype=dtype)

    def get_hidden_states(self):
        if self._hidden is None:
            return None
        return (self._hidden, self._cell)

    def detach_hidden_states(self, dones=None):
        if self._hidden is not None:
            self._hidden = self._hidden.detach()
        if self._cell is not None:
            self._cell = self._cell.detach()

    def reset(self, dones=None, hidden_states=None):
        if hidden_states is not None:
            self._hidden, self._cell = hidden_states
            return
        if self._hidden is None:
            return
        if dones is None:
            self._hidden = torch.zeros_like(self._hidden)
            self._cell = torch.zeros_like(self._cell)
        else:
            dones = dones.view(-1).to(dtype=torch.bool, device=self._hidden.device)
            if dones.numel() == self._hidden.shape[1]:
                self._hidden[:, dones, :] = 0.0
                self._cell[:, dones, :] = 0.0

    # ---------------- main latent embedding ----------------
    def _embed_history_to_latent(self, obs_history: torch.Tensor) -> torch.Tensor:
        """
        Input: obs_history of shape [N, history_length * num_student_obs]
        Output: latent of shape [N, latent_size=187]
        """
        # Encode full history into initial latent
        z0 = self.encoder_mlp(obs_history)  # [N, latent_size]

        # Advance GRU one step (TBPTT via detach)
        N = z0.shape[0]
        self._ensure_hidden_ready(N, z0.device, z0.dtype)
        h0 = (self._hidden.detach(), self._cell.detach())
        out, (hN, cN) = self._rnn(z0.unsqueeze(1), h0)
        self._hidden = hN.detach()
        self._cell = cN.detach()
        # Final projection
        z_out = self.output_mlp(out.squeeze(1))  # [N, latent_size]
        self.last_latent = z_out
        return z_out

    # ---------------- interface overrides ----------------
    def update_distribution(self, observations, obs_history=None):
        """
        Standard policy update uses current obs.
        But if you want to use latent as part of observation, you'd need to modify student input.
        However, unlike Visual, Blind does NOT replace any part of obs — it only provides latent for aux loss.
        So we keep student obs unchanged, and just compute latent separately.
        """
        # Compute latent from history (for auxiliary loss or logging)
        obs_history = observations
        if obs_history is not None:
            self._embed_history_to_latent(obs_history)
        # Policy uses original observations (no replacement)
        return super().update_distribution(observations)

    def act(self, observations, obs_history=None):
        obs_history = observations

        if obs_history is not None:
            self._embed_history_to_latent(obs_history)
        return super().act(observations)

    def act_inference(self, observations, obs_history=None):
        obs_history = observations

        if obs_history is not None:
            self._embed_history_to_latent(obs_history)
        return super().act_inference(observations)

    @property
    def action_std(self):
        return self.std