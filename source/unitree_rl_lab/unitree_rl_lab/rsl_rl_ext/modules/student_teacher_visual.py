# rsl_rl/modules/student_teacher_visual.py
from __future__ import annotations
from typing import Optional, Union, Dict, Tuple
import torch
import torch.nn as nn
from rsl_rl.modules import StudentTeacher
from .conv2d import Conv2dHeadModel


def _to_shape(x):  # [C,H,W] -> tuple
    return int(x[0]), int(x[1]), int(x[2])


class StudentTeacherVisual(StudentTeacher):
    """
    Smart Slicing Version:
    Input: [Proprio(T-4), Depth(T-4), ..., Proprio(T), Depth(T)]
    Process: 
      1. Discard Depth(T-4) to Depth(T-1).
      2. Flatten Proprio(T-4) to Proprio(T) -> Proprio_History
      3. Depth(T) -> CNN -> RNN -> visual_latent
      4. Recombine: [Proprio_History, visual_latent] -> MLP
    """
    is_recurrent = False        # Keep FFN contract for runner
    teacher_recurrent = False

    def __init__(
        self,
        num_student_obs: int,
        num_teacher_obs: int,
        num_actions: int,
        *,
        image_shape: Union[list, tuple],   # (C,H,W) aligned with forward_depth out_hw
        history_K: int = 5,                # ★ 新增：历史帧数，默认5
        depth_slice=None,                  # ★ 保留参数位以防外层报错，但在内部废弃不用
        # visual & temporal
        cnn_latent_size: int = 32,         
        rnn_hidden_size: int = 512,        
        visual_latent_size: int = 128,     
        use_proprio_in_encoder: bool = False,
        proprio_proj_size: int = 32,
        # optional auxiliary reconstruction of teacher heights
        use_height_reconstruction: bool = True,
        teacher_height_dim: int = 187,
        # CNN head config
        visual_kwargs: Optional[Dict] = None,
        # depth preprocess
        depth_clip_min: float = 0.25,
        depth_clip_max: float = 4.0,
        use_inv_depth: bool = False,
        missing_to_far: bool = True,
        zero_as_missing: bool = True,
        # student/teacher MLP
        student_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[512, 256, 128],
        activation: str = "elu",
        init_noise_std: float = 0.05,
        **kwargs,
    ):
        # 1. 自动计算维度 (Smart Inference)
        self.history_K = int(history_K)
        C, H, W = _to_shape(image_shape)
        self._image_shape_single: Tuple[int, int, int] = (C, H, W)
        self.depth_flat_dim = C * H * W

        # 校验：总维度必须能被历史帧数整除 (例如 15840 / 5 = 3168)
        assert num_student_obs % self.history_K == 0, \
            f"Error: num_student_obs ({num_student_obs}) must be divisible by history_K ({self.history_K})"
        
        self.single_step_dim = num_student_obs // self.history_K
        self.proprio_dim = self.single_step_dim - self.depth_flat_dim

        # 计算新的学生 MLP 输入维度：(单帧本体维数 * 历史帧数) + 视觉Latent
        self.effective_proprio_dim = self.proprio_dim * self.history_K
        new_num_student_obs = self.effective_proprio_dim + visual_latent_size

        if new_num_student_obs <= 0:
            raise ValueError("obs dim <= 0; check image_shape / latent_size")

        # 清理多余的 kwargs，防止传给父类时报错
        kwargs.pop("noise_std_type", None)

        # 2. 初始化父类 (构建 MLP 等)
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

        # 3. 初始化参数
        self.depth_clip_min = float(depth_clip_min)
        self.depth_clip_max = float(depth_clip_max)
        self.use_inv_depth = bool(use_inv_depth)
        self.missing_to_far = bool(missing_to_far)
        self.zero_as_missing = bool(zero_as_missing)

        self.cnn_latent_size = int(cnn_latent_size)
        self.rnn_hidden_size = int(rnn_hidden_size)
        self.visual_latent_size = int(visual_latent_size)
        self.use_proprio_in_encoder = bool(use_proprio_in_encoder)
        self.proprio_proj_size = int(proprio_proj_size)

        self.use_height_reconstruction = bool(use_height_reconstruction)
        self.teacher_height_dim = int(teacher_height_dim)

        # 4. 构建视觉流水线
        defaults = dict(channels=[16, 32, 32], kernel_sizes=[5, 3, 3], strides=[2, 2, 1], hidden_sizes=[128])
        if visual_kwargs:
            defaults.update(visual_kwargs)
        self.cnn = Conv2dHeadModel(
            image_shape=(C, H, W),
            output_size=self.cnn_latent_size,
            **defaults,
        )

        # 可选：本体融合投影 (使用全部本体历史进行融合)
        enc_in_dim = self.cnn_latent_size
        if self.use_proprio_in_encoder:
            self.proprio_proj = nn.Sequential(
                nn.Linear(self.effective_proprio_dim, self.proprio_proj_size),
                nn.ELU(),
            )
            enc_in_dim += self.proprio_proj_size
        else:
            self.proprio_proj = None

        self.combination_mlp = nn.Sequential(
            nn.Linear(enc_in_dim, 128),
            nn.ELU(),
            nn.Linear(128, 32),
            nn.ELU(),
        )
        self.rnn_in_size = 32

        self.rnn = nn.GRU(input_size=self.rnn_in_size, hidden_size=self.rnn_hidden_size, batch_first=True)

        self.output_mlp = nn.Sequential(
            nn.Linear(self.rnn_hidden_size, self.visual_latent_size),
            nn.Tanh(),
        )

        self.reconstruct_head: nn.Module | None = (
            nn.Linear(self.visual_latent_size, self.teacher_height_dim) if self.use_height_reconstruction else None
        )

        self._h: torch.Tensor | None = None
        self.last_visual_latent: torch.Tensor | None = None

        print(f"\n[StudentTeacherVisual Smart Init]")
        print(f"  Total Raw Obs: {num_student_obs} | History: {self.history_K}")
        print(f"  Single Step: {self.single_step_dim} | Proprio/Frame: {self.proprio_dim} | Depth/Frame: {self.depth_flat_dim}")
        print(f"  Final MLP Input: {new_num_student_obs} ({self.proprio_dim}*{self.history_K} proprio + {self.visual_latent_size} latent)")

    # ---------------- depth preprocess ----------------
    def _preprocess_depth(self, x: torch.Tensor) -> torch.Tensor:
        dmin, dmax = self.depth_clip_min, self.depth_clip_max
        if self.zero_as_missing:
            missing = (x <= 0) | torch.isnan(x) | torch.isinf(x)
        else:
            missing = torch.isnan(x) | torch.isinf(x)
        x = torch.clamp(x, min=dmin, max=dmax)
        fill_val = dmax if self.missing_to_far else dmin
        x = torch.where(missing, torch.full_like(x, fill_val), x)
        if self.use_inv_depth:
            inv = dmax / x
            inv_min, inv_max = 1.0, dmax / dmin
            x = (inv - inv_min) / (inv_max - inv_min + 1e-9)
        else:
            x = (x - dmin) / (dmax - dmin + 1e-9)
        return x * 2.0 - 1.0

    # ---------------- hidden state management ----------------
    def _ensure_h_ready(self, N: int, device, dtype):
        if (self._h is None) or (self._h.shape[1] != N):
            self._h = torch.zeros((1, N, self.rnn_hidden_size), device=device, dtype=dtype)

    def get_hidden_states(self):
        return self._h

    def detach_hidden_states(self, dones=None):
        if self._h is None: return
        self._h = self._h.detach()

    def reset(self, dones=None, hidden_states=None):
        if hidden_states is not None:
            self._h = hidden_states.clone() if hidden_states is not None else None
            return
        if self._h is None: return
        if dones is None:
            self._h = torch.zeros_like(self._h)
        else:
            dones = dones.view(-1).to(dtype=torch.bool, device=self._h.device)
            if dones.numel() == self._h.shape[1]:
                new_h = self._h.clone()
                new_h[:, dones, :] = 0.0
                self._h = new_h

    # ---------------- main visual embed ----------------
    def _embed_visual(self, obs_flat: torch.Tensor) -> torch.Tensor:
        # 护城河：如果已经是拼接好的特征向量 (推理阶段或者内部调用)，直接跳过
        expected_dim = self.effective_proprio_dim + self.visual_latent_size
        if obs_flat.shape[-1] == expected_dim:
            return obs_flat

        batch_size = obs_flat.shape[0]
        
        # 1. 拆解时间维度 (Batch, 15840) -> (Batch, 5, 3168)
        obs_reshaped = obs_flat.view(batch_size, self.history_K, self.single_step_dim)

        # 2. 提取本体感知历史 (取出所有 5 帧的前部分，并展平) -> (Batch, 480)
        proprio_hist = obs_reshaped[:, :, :self.proprio_dim] 
        proprio_hist_flat = proprio_hist.reshape(batch_size, -1)

        # 3. 提取当前帧的深度图 (只取最后 1 帧的后部分) -> (Batch, 3072)
        current_depth = obs_reshaped[:, -1, self.proprio_dim:]

        # --- 以下是视觉特征提取 ---
        C, H, W = self._image_shape_single
        x_img = current_depth.reshape(-1, C, H, W)
        x_img = self._preprocess_depth(x_img)

        z_img = self.cnn(x_img)  # (N, cnn_latent_size)

        if self.use_proprio_in_encoder:
            z_prop = self.proprio_proj(proprio_hist_flat)
            z_enc_in = torch.cat([z_img, z_prop], dim=-1)
        else:
            z_enc_in = z_img

        z_enc = self.combination_mlp(z_enc_in)  # (N, 32)

        N = z_enc.shape[0]
        self._ensure_h_ready(N, z_enc.device, z_enc.dtype)
        h0 = self._h.detach()
        out, hN = self.rnn(z_enc.unsqueeze(1), h0)  
        self._h = hN.detach()

        z_out = self.output_mlp(out.squeeze(1))  # (N, visual_latent_size)
        self.last_visual_latent = z_out

        # 4. 重新拼接：[本体历史(全部), 视觉特征(当前)]
        obs_new = torch.cat([proprio_hist_flat, z_out], dim=-1)
        
        return obs_new

    # ---------------- interface overrides ----------------
    def update_distribution(self, observations):
        return super().update_distribution(self._embed_visual(observations))

    def act(self, observations):
        return super().act(observations)

    def act_inference(self, observations):
        return super().act_inference(self._embed_visual(observations))

    @property
    def action_std(self):
        return self.std