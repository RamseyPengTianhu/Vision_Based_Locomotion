
from __future__ import annotations

from dataclasses import MISSING
import torch

from isaaclab.envs.mdp import UniformVelocityCommandCfg
from isaaclab.managers import CommandTermCfg, CommandTerm
from isaaclab.utils import configclass


@configclass
class UniformLevelVelocityCommandCfg(UniformVelocityCommandCfg):
    # 保留你原有的包装类（训练时可继续使用）
    limit_ranges: UniformVelocityCommandCfg.Ranges = MISSING


# ================================
# StepVelocityCommand (runtime)
# ================================
class StepVelocityCommand(CommandTerm):
    """
    周期性阶跃速度命令：
      +v  →  pause  →  -v  →  pause  → ...
    输出 shape: (num_envs, 3) = [lin_x, lin_y, ang_z]
    """

    def __init__(self, cfg: "StepVelocityCommandCfg", env):
        # 必须先调用父类构造，让 CommandTerm 建好基础缓冲区/设备等
        super().__init__(cfg, env)

        # 从 cfg 读参数
        self.v = float(cfg.forward_vel)
        self.pause_min, self.pause_max = cfg.pause_time
        self.hold_min, self.hold_max = cfg.hold_time

        # 控制步长：使用仿真配置
        self._dt = float(getattr(getattr(env, "sim", None), "dt", 0.005))

        # 运行时状态（[B] 向量）
        B = self.num_envs
        self._phase = torch.zeros(B, device=self.device, dtype=torch.long)   # 0:+v, 1:pause, 2:-v
        self._timer = torch.zeros(B, device=self.device)
        self._next_switch = torch.zeros(B, device=self.device)
        self._sign = torch.ones(B, device=self.device)

        # 当前命令缓存（CommandTerm 需要你暴露 property command）
        self._cmd = torch.zeros(B, 3, device=self.device)

        # 初始化一次（等价于 reset）
        self._resample_command(slice(None))

    # ---- CommandTerm 要求的接口 ----
    @property
    def command(self) -> torch.Tensor:
        # 返回 shape (B, 3)
        return self._cmd

    def _update_metrics(self):
        # 这里可统计一些指标；先留空即可
        pass

    def _resample_command(self, env_ids):
        """
        在以下情况被调用：
          1) 环境 reset    -> CommandTerm.reset() 会调 _resample()
          2) resampling 时间到 -> 但我们把 resampling_time_range 设成 (inf, inf)，所以只在 reset 时被调用
        """
        if isinstance(env_ids, slice):
            idx = torch.arange(self.num_envs, device=self.device)
        else:
            idx = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

        # 初始化/重置相位为 +v
        self._phase[idx] = 0
        self._timer[idx] = 0.0
        self._sign[idx] = 1.0

        # 抽取下一次切换时间（先 hold，再 pause 交替）
        hold = torch.empty_like(self._timer[idx]).uniform_(self.hold_min, self.hold_max)
        self._next_switch[idx] = hold

        # 同步一次命令缓存
        self._cmd[idx, :] = 0.0
        self._cmd[idx, 0] = self._sign[idx] * self.v

    def _update_command(self):
        """
        每个 step 会被 CommandTerm.compute(dt) 调用。
        这里用内部 dt（env.sim.dt）推进计时与切相位。
        """
        # 推进计时
        self._timer += self._dt

        # 到时切相位
        switch = self._timer >= self._next_switch
        if switch.any():
            idx = switch.nonzero(as_tuple=False).squeeze(-1)

            self._timer[idx] = 0.0
            self._phase[idx] = (self._phase[idx] + 1) % 3

            # 根据新相位决定下一次切换时间
            pause = torch.empty_like(self._timer[idx]).uniform_(self.pause_min, self.pause_max)
            hold  = torch.empty_like(self._timer[idx]).uniform_(self.hold_min,  self.hold_max)
            self._next_switch[idx] = torch.where(self._phase[idx] == 1, pause, hold)

            # 仅在进入相位 2（-v）时翻转方向
            flip = self._phase[idx] == 2
            if flip.any():
                self._sign[idx[flip]] *= -1.0

        # 写命令缓存：pause 相位为 0，其余为 ±v
        self._cmd.zero_()
        moving = self._phase != 1
        self._cmd[moving, 0] = self._sign[moving] * self.v


# ================================
# StepVelocityCommandCfg (config)
# ================================

@configclass
class StepVelocityCommandCfg(CommandTermCfg):
    class_type: type = StepVelocityCommand

    asset_name: str = MISSING

    # 原来：resampling_time_range = (float("inf"), float("inf"))  ← 这会触发 uniform_ 的无穷边界错误
    # 现在改成一个巨大的有限常数（上下界相等，得到常数分布；可视为“几乎不重采样”）
    resampling_time_range: tuple[float, float] = (1e9, 1e9)

    forward_vel: float = 0.6
    pause_time: tuple[float, float] = (0.3, 0.5)
    hold_time:  tuple[float, float] = (2.0, 3.0)
