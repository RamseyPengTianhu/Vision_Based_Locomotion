# -----------------------------------------------------------------------------
# ActorCriticTeacher with Smart History Slicing
# -----------------------------------------------------------------------------

from __future__ import annotations
import torch
import torch.nn as nn
from torch.distributions import Normal
from rsl_rl.utils import resolve_nn_activation


class ActorCriticTeacher(nn.Module):
    is_recurrent = False

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        scan_input_dim: int = 187,    # Raw Height Scan dimension (187)
        history_len: int = 5,        # History length set in Env Config
        height_latent_dim: int = 128,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        init_noise_std=1.0,
        noise_std_type="scalar",
        **kwargs,
    ):
        super().__init__()
        self.num_actor_obs = num_actor_obs
        self.num_critic_obs = num_critic_obs
        self.scan_input_dim = scan_input_dim
        self.history_len = history_len
        self.height_latent_dim = height_latent_dim

        # ---------------------------------------------------------------------
        # 1. Calculate Single Frame Dimensions (Smart Inference)
        # ---------------------------------------------------------------------
        # Total Input = (Proprio_Dim + Scan_Dim) * History_Len
        # So: Single_Step_Dim = Total / History
        assert num_actor_obs % history_len == 0, \
            f"Error: num_actor_obs ({num_actor_obs}) must be divisible by history_len ({history_len})"

        self.single_step_dim = num_actor_obs // history_len
        self.proprio_dim = self.single_step_dim - scan_input_dim

        print(f"[Teacher Init] Total Obs: {num_actor_obs}, History: {history_len}")
        print(f"[Teacher Init] Single Step Dim: {self.single_step_dim}")
        print(f"[Teacher Init] Inferred Proprio Dim: {self.proprio_dim} (should be ~96/99)")
        print(f"[Teacher Init] Scan Dim: {scan_input_dim}")

        self.activation = resolve_nn_activation(activation)

        # ---------------------------------------------------------------------
        # 2. Height Encoder (Accepts CURRENT frame scan only)
        # ---------------------------------------------------------------------
        # Using Tanh/LayerNorm is better for Distillation than ELU
        self.height_encoder = nn.Sequential(
            nn.Linear(scan_input_dim, 256),
            self.activation,  # ELU
            nn.Linear(256, 128),
            self.activation,  # ELU
            nn.Linear(128, height_latent_dim),
            nn.Tanh(),        # <--- Crucial: Limit latent to [-1, 1] for Student
        )

        # ---------------------------------------------------------------------
        # 3. Actor MLP
        # ---------------------------------------------------------------------
        # Input: [Proprio_History_Flat (All Frames), Height_Latent (Current Frame)]
        # Dim: (Proprio_Dim * History_Len) + Latent_Dim
        self.actor_input_dim = (self.proprio_dim * history_len) + height_latent_dim

        actor_layers = [nn.Linear(self.actor_input_dim, actor_hidden_dims[0]), self.activation]
        for i in range(len(actor_hidden_dims)):
            if i == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[i], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[i], actor_hidden_dims[i + 1]))
                actor_layers.append(self.activation)
        self.actor = nn.Sequential(*actor_layers)

        # ---------------------------------------------------------------------
        # 4. Critic MLP
        # ---------------------------------------------------------------------
        # Critic Input: [Privileged_Proprio (Current), Height_Latent (Current)]
        # Note: Critic typically does NOT use history in this setup.
        # Check if num_critic_obs includes scan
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
        # 5. Output Distribution
        # ---------------------------------------------------------------------
        if noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        else:
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        Normal.set_default_validate_args(False)
        self.distribution = None

    # --------------------------------------------------------
    # Helper: Slice and Dice
    # --------------------------------------------------------
    def _process_actor_obs(self, actor_obs):
        """
        Slicing Logic:
        Input Shape: (Batch, (Proprio + Scan) * History) - Flattened
        We want:
          1. Proprio: ALL History (flattened) -> To estimate velocity
          2. Scan: ONLY Current Frame -> To encode terrain
        """
        batch_size = actor_obs.shape[0]

        # 1. Un-flatten time dimension
        # Shape: (Batch, History, Proprio + Scan)
        obs_reshaped = actor_obs.view(batch_size, self.history_len, self.single_step_dim)

        # 2. Extract Proprio History (All frames)
        # Take all time steps, but only the first 'proprio_dim' features
        proprio_hist = obs_reshaped[..., :self.proprio_dim]
        # Re-flatten: (Batch, Proprio * History)
        proprio_hist_flat = proprio_hist.reshape(batch_size, -1)

        # 3. Extract Current Height Scan (Last frame only)
        # Take last time step (-1), and only the scan features
        current_scan = obs_reshaped[:, -1, self.proprio_dim:]

        return proprio_hist_flat, current_scan

    def _encode_latent(self, scan):
        return self.height_encoder(scan)

    # --------------------------------------------------------
    # Forward Pass (Act)
    # --------------------------------------------------------
    def act(self, actor_obs, critic_obs=None, **kwargs):
        # 1. Process Observations
        proprio_hist_flat, current_scan = self._process_actor_obs(actor_obs)

        # 2. Encode Terrain
        z = self._encode_latent(current_scan)

        # 3. Concatenate: [Proprio_History, Latent]
        # This gives the Actor implicit velocity info (via history) + explicit terrain info
        actor_input = torch.cat([proprio_hist_flat, z], dim=-1)

        # 4. Debug Print (Once)
        if not hasattr(self, "_dbg_once"):
            print(f"\n[Teacher Act Debug]")
            print(f"  Raw Input: {actor_obs.shape}")
            print(f"  Proprio Hist Flat: {proprio_hist_flat.shape} (Expected {self.proprio_dim * self.history_len})")
            print(f"  Current Scan: {current_scan.shape} (Expected {self.scan_input_dim})")
            print(f"  Latent Z: {z.shape}")
            print(f"  Final MLP Input: {actor_input.shape}")
            self._dbg_once = True

        # 5. MLP
        mean = self.actor(actor_input)
        std = self.std.expand_as(mean)
        self.distribution = Normal(mean, std)
        return self.distribution.sample()

    # --------------------------------------------------------
    # Inference (Deterministic)
    # --------------------------------------------------------
    def act_inference(self, actor_obs, critic_obs=None):
        proprio_hist_flat, current_scan = self._process_actor_obs(actor_obs)
        z = self._encode_latent(current_scan)
        actor_input = torch.cat([proprio_hist_flat, z], dim=-1)
        return self.actor(actor_input)

    # --------------------------------------------------------
    # Critic Evaluation
    # --------------------------------------------------------
    def evaluate(self, critic_obs, **kwargs):
        # Critic Obs is Privileged and typically Single Frame (History=0 or 1)
        # Structure: [Privileged_Proprio, Height_Scan]

        # Split
        proprio_priv = critic_obs[:, :-self.scan_input_dim]
        scan = critic_obs[:, -self.scan_input_dim:]

        # Encode
        z = self._encode_latent(scan)

        # Concat
        critic_input = torch.cat([proprio_priv, z], dim=-1)
        return self.critic(critic_input)

    # --------------------------------------------------------
    # Utils
    # --------------------------------------------------------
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

    def reset(self, dones=None):
        pass