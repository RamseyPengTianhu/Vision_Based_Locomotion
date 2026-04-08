#!/usr/bin/env python3
"""
Noise-Injection Visualization — Controlled Side-by-Side Comparison
===================================================================

Runs a policy through a deterministic 7-phase challenge schedule, captures
annotated frames with phase labels overlaid, and saves a video.

Key features:
  - Fixed random seed → identical noise patterns across runs
  - Fixed velocity commands → identical test conditions
  - Text overlay on every frame showing current phase
  - Phase timeline saved as metadata JSON

Challenge schedule (3800 steps total):
  Phases include CLEAN, SPIKE, PERSISTENT NOISE, SCAN DROPOUT, FULL BLACKOUT,
  CMD STEP UP (vx 0→1), CMD STEP DOWN (vx 1→0), CAMERA FREEZE, and RECOVERY.
  A real-time velocity tracking curve (cmd vs actual) is overlaid on each frame.

Usage:
  # Neuro Stage 3
  python scripts/rsl_rl/play_noise_demo.py --headless --device cuda:1 \
    --task Unitree-G1-29dof-Neuro-Teacher \
    --checkpoint <NEURO_CKPT> --policy_type neuro \
    --label "Neuro_Stage3" --num_envs 1 --seed 42

  # Teacher Baseline (same seed!)
  python scripts/rsl_rl/play_noise_demo.py --headless --device cuda:1 \
    --task Unitree-G1-29dof-Rough-v0 \
    --checkpoint <TEACHER_CKPT> --policy_type teacher \
    --label "Teacher_Baseline" --num_envs 1 --seed 42

  # Merge side-by-side:
  ffmpeg -i logs/rsl_rl/neuro_teacher/noise_demo/Neuro_Stage3.mp4 \
         -i logs/rsl_rl/neuro_teacher/noise_demo/Teacher_Baseline.mp4 \
         -filter_complex hstack \
         logs/rsl_rl/neuro_teacher/noise_demo/comparison.mp4
"""

import argparse
from importlib.metadata import version
from isaaclab.app import AppLauncher
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Noise-injection visualization demo")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--policy_type", type=str, default="neuro",
                    choices=["neuro", "teacher"])
parser.add_argument("--label", type=str, default="Policy",
                    help="Label shown on video overlay")
parser.add_argument("--seed", type=int, default=42,
                    help="Random seed for reproducible noise patterns")
parser.add_argument("--output_dir", type=str, default="logs/rsl_rl/neuro_teacher/noise_demo")
# Noise parameters
parser.add_argument("--noise_std", type=float, default=1.0)
parser.add_argument("--spike_scale", type=float, default=15.0)
parser.add_argument("--dropout_prob", type=float, default=0.3)
# Fixed velocity command
parser.add_argument("--fixed_vx", type=float, default=1.2)
parser.add_argument("--fixed_vy", type=float, default=0.0)
parser.add_argument("--fixed_wz", type=float, default=0.0)
# Command change phase velocity
parser.add_argument("--turn_vx", type=float, default=0.0,
                    help="Forward vel during command-change phase")
parser.add_argument("--turn_wz", type=float, default=2.0,
                    help="Yaw rate during command-change phase")
# Camera tracking offset (relative to robot)
parser.add_argument("--cam_dist", type=float, default=3.0,
                    help="Camera distance behind robot")
parser.add_argument("--cam_height", type=float, default=1.5,
                    help="Camera height above robot")
parser.add_argument("--cam_pitch", type=float, default=0.3,
                    help="Camera pitch offset (look-down angle in meters)")
# Terrain
parser.add_argument("--flat_terrain", action="store_true", default=False,
                    help="Override terrain to flat plane for controlled comparison")
parser.add_argument("--rough_only", action="store_true", default=False,
                    help="Override terrain to STRICTLY rough terrains only (no flat tiles)")

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Always enable cameras for frame capture
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import os
import time
import json
import torch
import numpy as np

from rsl_rl.runners import OnPolicyRunner
import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    print("[WARN] OpenCV not available. No text overlay will be added.")

# Constants — obs layout is BY TERM (flatten_history_dim=True)
HISTORY_LEN = 5
PER_FRAME = 3
SCAN_PER_FRAME = 187
OFF_CMD = 45           # velocity_commands block: 45..59
OFF_SCAN = 495         # height_scan block: 495..1429
SINGLE_STEP_DIM = 286  # only used by model internally
PROPRIO_DIM = 99
SCAN_DIM = 187

# ── Phase config ──
# (step_start, step_end, name, color_bgr, description_template)
PHASES = [
    (0,    300,  "CLEAN",           (50, 200, 50),   "Normal forward walking — no perturbation"),
    (300,  400,  "SPIKE",           (0, 100, 255),   "Single-frame large noise (scale={spike_scale})"),
    (400,  600,  "CLEAN (RECOVER)", (50, 200, 50),   "Allowing robot to recover nominal behavior"),
    (600,  1000, "PERSISTENT NOISE",(0, 0, 220),     "Continuous Gaussian noise (std={noise_std})"),
    (1000, 1200, "CLEAN (RECOVER)", (50, 200, 50),   "Allowing robot to recover nominal behavior"),
    (1200, 1600, "SCAN DROPOUT",    (180, 0, 180),   "Random scan dropout (p={dropout_prob})"),
    (1600, 1800, "CLEAN (RECOVER)", (50, 200, 50),   "Allowing robot to recover nominal behavior"),
    (1800, 2000, "FULL BLACKOUT",   (80, 80, 80),    "All scan channels zeroed — camera failure"),
    (2000, 2200, "CLEAN (RECOVER)", (50, 200, 50),   "Allowing robot to recover nominal behavior"),
    (2200, 2500, "CMD STEP UP",     (255, 150, 0),   "Speed step: vx 0 → 1.0 m/s (acceleration)"),
    (2500, 2800, "CMD STEP DOWN",   (0, 150, 255),   "Speed step: vx 1.0 → 0 m/s (emergency stop)"),
    (2800, 3000, "CLEAN (RECOVER)", (50, 200, 50),   "Allowing robot to recover nominal behavior"),
    (3000, 3400, "CAMERA FREEZE",   (100, 0, 100),   "Bursty dropout (Scan freezes for 1 sec)"),
    (3400, 3800, "FINAL RECOVERY",  (50, 200, 50),   "Clean input + straight command restored"),
]
TOTAL_STEPS = 3800

# ── Velocity tracking history for OSD curve ──
VEL_HISTORY_LEN = 200  # show last 200 steps in the curve


class PersistentZAccWrapper:
    def __init__(self, policy_fn, policy_nn, num_envs, device):
        self.policy_fn = policy_fn
        self.policy_nn = policy_nn
        self.device = device
        self.z_acc_dim = getattr(policy_nn, 'z_acc_dim', 64)
        self.z_acc_state = torch.zeros(num_envs, self.z_acc_dim, device=device)
        self._is_neuro = hasattr(policy_nn, 'persistent_z_acc') and policy_nn.persistent_z_acc

    def reset_zacc(self, env_ids=None):
        if env_ids is None:
            self.z_acc_state.zero_()
        else:
            self.z_acc_state[env_ids] = 0.0

    def __call__(self, obs):
        if self._is_neuro:
            self.policy_nn._z_acc_persistent = self.z_acc_state.clone()
            self.policy_nn._in_rollout = True
        actions = self.policy_fn(obs)
        if self._is_neuro and hasattr(self.policy_nn, 'last_z_acc'):
            self.z_acc_state = self.policy_nn.last_z_acc.detach()
        return actions


def get_phase(step):
    """Return (name, color_bgr, description) for the current step."""
    params = {
        "spike_scale": args_cli.spike_scale,
        "noise_std": args_cli.noise_std,
        "dropout_prob": args_cli.dropout_prob,
        "turn_vx": args_cli.turn_vx,
        "turn_wz": args_cli.turn_wz,
    }
    for start, end, name, color, desc_tmpl in PHASES:
        if start <= step < end:
            return name, color, desc_tmpl.format(**params)
    # Past all phases
    return "RECOVERY", (50, 200, 50), "Clean input restored"


def apply_noise(obs, step, noise_rng):
    """Apply noise based on current phase. Returns (obs_modified, is_spike_frame)."""
    phase_name, _, _ = get_phase(step)
    scan_total = HISTORY_LEN * SCAN_PER_FRAME  # 935

    if phase_name == "SPIKE":
        if (step - 300) % 10 == 0:
            obs_noisy = obs.clone()
            noise = torch.from_numpy(
                noise_rng.randn(obs.shape[0], scan_total).astype(np.float32)
            ).to(obs.device) * args_cli.spike_scale
            obs_noisy[:, OFF_SCAN:OFF_SCAN + scan_total] += noise
            return obs_noisy, True
        return obs, False

    elif phase_name == "PERSISTENT NOISE":
        obs_noisy = obs.clone()
        noise = torch.from_numpy(
            noise_rng.randn(obs.shape[0], scan_total).astype(np.float32)
        ).to(obs.device) * args_cli.noise_std
        obs_noisy[:, OFF_SCAN:OFF_SCAN + scan_total] += noise
        return obs_noisy, False

    elif phase_name == "SCAN DROPOUT":
        obs_dropped = obs.clone()
        mask = torch.from_numpy(
            (noise_rng.rand(obs.shape[0], scan_total) > args_cli.dropout_prob).astype(np.float32)
        ).to(obs.device)
        obs_dropped[:, OFF_SCAN:OFF_SCAN + scan_total] *= mask
        return obs_dropped, False

    elif phase_name == "FULL BLACKOUT":
        obs_black = obs.clone()
        obs_black[:, OFF_SCAN:OFF_SCAN + scan_total] = 0.0
        return obs_black, False

    elif phase_name == "CAMERA FREEZE":
        if not hasattr(apply_noise, "frozen_scan") or (step - 3000) % 30 == 0:
            # Freeze scan every 30 steps (~0.6s at 50Hz). Phase starts at step 3000.
            apply_noise.frozen_scan = obs[:, OFF_SCAN:OFF_SCAN + scan_total].clone()
        obs_frozen = obs.clone()
        obs_frozen[:, OFF_SCAN:OFF_SCAN + scan_total] = apply_noise.frozen_scan
        return obs_frozen, False

    else:
        # CLEAN, CMD STEP UP/DOWN, RECOVERY — no scan noise
        # (still consume RNG to keep stream in sync)
        _ = noise_rng.randn(1)
        return obs, False


def get_command(step):
    """Return (vx, vy, wz) for the current step."""
    phase_name, _, _ = get_phase(step)
    if phase_name == "CMD STEP UP":
        # Accelerate: vx = 0 → 1.0
        return 1.0, 0.0, 0.0
    elif phase_name == "CMD STEP DOWN":
        # Emergency stop: vx = 1.0 → 0
        return 0.0, 0.0, 0.0
    else:
        return args_cli.fixed_vx, args_cli.fixed_vy, args_cli.fixed_wz


def patch_obs_cmd(obs, vx, vy=0.0, wz=0.0):
    """Patch velocity_commands in all history frames of obs tensor.

    Obs layout (by term): vel_cmd block starts at OFF_CMD=45, each frame has 3 values.
    """
    obs_patched = obs.clone()
    for frame in range(HISTORY_LEN):
        i = OFF_CMD + frame * PER_FRAME
        obs_patched[:, i]     = vx
        obs_patched[:, i + 1] = vy
        obs_patched[:, i + 2] = wz
    return obs_patched


def annotate_frame(frame, step, phase_name, phase_color, phase_desc, label,
                   cmd_vx, cmd_wz, is_spike=False,
                   cmd_history=None, actual_history=None):
    """Add text overlay and velocity tracking curve to a video frame."""
    if not HAS_CV2:
        return frame

    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Semi-transparent banner at top
    banner_h = 100
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (30, 30, 30), -1)
    frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

    # Model label (top-left, large)
    cv2.putText(frame, label, (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

    # Step counter (top-right)
    step_text = f"Step: {step}/{TOTAL_STEPS}"
    cv2.putText(frame, step_text, (w - 220, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)

    # Phase indicator with colored bar
    bar_y = 40
    cv2.rectangle(frame, (15, bar_y), (28, bar_y + 20), phase_color, -1)
    cv2.putText(frame, phase_name, (35, bar_y + 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, phase_color, 2)

    # Phase description
    cv2.putText(frame, phase_desc, (15, bar_y + 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    # Command display + actual speed
    actual_vx = actual_history[-1] if actual_history else 0.0
    cmd_text = f"Cmd: vx={cmd_vx:.2f}  |  Actual: vx={actual_vx:.2f}"
    cv2.putText(frame, cmd_text, (15, bar_y + 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 220, 150), 1)

    # Spike flash — red bar across full width
    if is_spike:
        cv2.rectangle(frame, (0, banner_h), (w, banner_h + 8), (0, 0, 255), -1)
        cv2.putText(frame, "SPIKE!", (w//2 - 40, banner_h + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # ── Velocity tracking curve (bottom-right) ──
    if cmd_history is not None and actual_history is not None and len(cmd_history) > 1:
        chart_w, chart_h = 280, 100
        chart_x = w - chart_w - 15
        chart_y = h - chart_h - 25

        # Semi-transparent chart background
        chart_overlay = frame.copy()
        cv2.rectangle(chart_overlay, (chart_x - 5, chart_y - 20),
                      (chart_x + chart_w + 5, chart_y + chart_h + 5),
                      (20, 20, 20), -1)
        frame = cv2.addWeighted(chart_overlay, 0.75, frame, 0.25, 0)

        # Chart title
        cv2.putText(frame, "Velocity Tracking (vx)", (chart_x, chart_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        # Axis range: -0.2 to max(1.5, max_val)
        v_min = -0.2
        v_max = max(1.5, max(max(cmd_history), max(actual_history)) + 0.2)
        v_range = v_max - v_min

        def val_to_y(v):
            return int(chart_y + chart_h - (v - v_min) / v_range * chart_h)

        # Grid lines at 0.0 and 1.0
        for gv in [0.0, 0.5, 1.0]:
            gy = val_to_y(gv)
            cv2.line(frame, (chart_x, gy), (chart_x + chart_w, gy),
                     (60, 60, 60), 1)
            cv2.putText(frame, f"{gv:.1f}", (chart_x - 30 if chart_x > 30 else chart_x + chart_w + 3, gy + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (120, 120, 120), 1)

        n = len(cmd_history)
        dx = chart_w / max(n - 1, 1)

        # Draw command line (cyan/blue)
        for i in range(1, n):
            x1 = int(chart_x + (i - 1) * dx)
            x2 = int(chart_x + i * dx)
            y1 = val_to_y(cmd_history[i - 1])
            y2 = val_to_y(cmd_history[i])
            cv2.line(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)  # cyan: command

        # Draw actual velocity line (green)
        for i in range(1, n):
            x1 = int(chart_x + (i - 1) * dx)
            x2 = int(chart_x + i * dx)
            y1 = val_to_y(actual_history[i - 1])
            y2 = val_to_y(actual_history[i])
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 100), 2)  # green: actual

        # Legend
        legend_y = chart_y + chart_h + 3
        cv2.line(frame, (chart_x, legend_y), (chart_x + 15, legend_y), (255, 200, 0), 2)
        cv2.putText(frame, "Cmd", (chart_x + 18, legend_y + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 200, 0), 1)
        cv2.line(frame, (chart_x + 60, legend_y), (chart_x + 75, legend_y), (0, 255, 100), 2)
        cv2.putText(frame, "Actual", (chart_x + 78, legend_y + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 100), 1)

    # Progress bar at bottom
    bar_bottom = h - 8
    progress = step / TOTAL_STEPS
    cv2.rectangle(frame, (0, bar_bottom), (w, h), (40, 40, 40), -1)
    cv2.rectangle(frame, (0, bar_bottom), (int(w * progress), h), phase_color, -1)

    return frame


def main():
    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    noise_rng = np.random.RandomState(args_cli.seed)

    # Always use the Neuro env config for both models (ensure same terrain)
    task_name = "Unitree-G1-29dof-Neuro-Teacher"
    env_cfg = parse_env_cfg(
        task_name,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="play_env_cfg_entry_point",
    )

    # Force flat terrain if requested
    if args_cli.flat_terrain:
        if hasattr(env_cfg, 'scene') and hasattr(env_cfg.scene, 'terrain'):
            tcfg = env_cfg.scene.terrain
            tcfg.max_init_terrain_level = None
            from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
            import isaaclab.terrains as terrain_gen
            tcfg.terrain_generator = TerrainGeneratorCfg(
                size=(16.0, 16.0), border_width=20.0,
                num_rows=1, num_cols=1,
                horizontal_scale=0.1, vertical_scale=0.005,
                slope_threshold=0.75, use_cache=False,
                curriculum=False,
                difficulty_range=(0.0, 0.0),
                sub_terrains={
                    "flat": terrain_gen.MeshPlaneTerrainCfg(
                        proportion=1.0,
                    ),
                },
            )
            print("[INFO] Terrain overridden to FLAT")
            
    elif args_cli.rough_only:
        if hasattr(env_cfg, 'scene') and hasattr(env_cfg.scene, 'terrain'):
            tcfg = env_cfg.scene.terrain
            tcfg.max_init_terrain_level = None
            from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
            import isaaclab.terrains as terrain_gen
            tcfg.terrain_generator = TerrainGeneratorCfg(
                size=(16.0, 16.0), border_width=20.0,
                num_rows=5, num_cols=5,
                horizontal_scale=0.1, vertical_scale=0.005,
                slope_threshold=0.75, use_cache=False,
                curriculum=False,
                difficulty_range=(0.0, 0.0),
                sub_terrains={
                    "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                        proportion=1.0, noise_range=(0.02, 0.10), noise_step=0.02, downsampled_scale=0.2
                    ),
                },
            )
            print("[INFO] Terrain overridden to ONLY ROUGH (random uniform)")

    # Disable curriculum
    if hasattr(env_cfg, 'curriculum'):
        env_cfg.curriculum = None

    # Use the correct agent config based on policy type
    if args_cli.policy_type == "neuro":
        from unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg import NeuroPPORunnerCfg
        agent_cfg = NeuroPPORunnerCfg()
    else:
        from unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg import G1RoughPPORunnerCfg
        agent_cfg = G1RoughPPORunnerCfg()
    agent_cfg.device = args_cli.device

    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    env = gym.make(task_name, cfg=env_cfg, render_mode="rgb_array")
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading checkpoint: {resume_path}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    try:
        runner.load(resume_path)
    except (ValueError, RuntimeError):
        print("  [WARN] Optimizer mismatch, falling back to weight-only loading")
        loaded = torch.load(resume_path, map_location=agent_cfg.device, weights_only=False)
        try:
            p = runner.alg.policy
        except AttributeError:
            p = runner.alg.actor_critic
        p.load_state_dict(loaded["model_state_dict"], strict=False)

    raw_policy = runner.get_inference_policy(device=env.unwrapped.device)
    try:
        policy_nn = runner.alg.policy
    except AttributeError:
        policy_nn = runner.alg.actor_critic

    num_envs = env.unwrapped.num_envs

    if args_cli.policy_type == "neuro":
        policy_fn = PersistentZAccWrapper(raw_policy, policy_nn, num_envs, env.unwrapped.device)
        print("[INFO] Using PersistentZAccWrapper for Neuro policy")
    else:
        policy_fn = raw_policy
        print("[INFO] Using raw policy_fn for Teacher Baseline")

    out_dir = os.path.abspath(args_cli.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    video_path = os.path.join(out_dir, f"{args_cli.label}.mp4")

    print(f"\n{'='*70}")
    print(f"  NOISE DEMO — {args_cli.label}  |  seed={args_cli.seed}")
    print(f"{'='*70}")
    for start, end, name, _, _ in PHASES:
        print(f"  Steps {start:4d}-{end-1:4d}  {name}")
    print(f"  Output: {video_path}")
    print(f"{'='*70}\n")

    obs = env.get_observations()
    if version("rsl-rl-lib").startswith("2.3."):
        obs, _ = env.get_observations()

    video_writer = None
    current_phase = ""
    timeline = []

    # Velocity tracking buffers for OSD curve
    cmd_vx_history = []
    actual_vx_history = []

    # Camera tracking helper
    def update_camera(env_unwrapped):
        """Move viewport camera to follow the robot."""
        try:
            # Get robot root position
            robot = env_unwrapped.scene["robot"]
            root_pos = robot.data.root_pos_w[0].cpu().numpy()  # [x, y, z]
            root_quat = robot.data.root_quat_w[0].cpu().numpy()  # [w, x, y, z]

            # Compute forward direction from quaternion
            # quat = [w, x, y, z]  → forward = rotate [1,0,0]
            w, x, y, z = root_quat
            fwd_x = 1 - 2*(y*y + z*z)
            fwd_y = 2*(x*y + w*z)

            # Normalize forward
            fwd_len = max((fwd_x**2 + fwd_y**2)**0.5, 1e-6)
            fwd_x /= fwd_len
            fwd_y /= fwd_len

            # Camera behind and above
            cam_eye = [
                root_pos[0] - fwd_x * args_cli.cam_dist,
                root_pos[1] - fwd_y * args_cli.cam_dist,
                root_pos[2] + args_cli.cam_height,
            ]
            cam_target = [
                root_pos[0] + fwd_x * 1.0,
                root_pos[1] + fwd_y * 1.0,
                root_pos[2] + args_cli.cam_pitch,
            ]
            env_unwrapped.sim.set_camera_view(cam_eye, cam_target)
        except Exception:
            pass  # Silently skip if camera update fails

    with torch.inference_mode():
        for step in range(TOTAL_STEPS):
            # Commands
            vx, vy, wz = get_command(step)

            # Track robot with camera
            update_camera(env.unwrapped)

            # Phase info
            phase_name, phase_color, phase_desc = get_phase(step)
            if phase_name != current_phase:
                print(f"  [Step {step:4d}] ═══ {phase_name} ═══")
                current_phase = phase_name
                timeline.append({"step": step, "phase": phase_name})

            # Patch obs with fixed command
            obs = patch_obs_cmd(obs, vx, vy, wz)

            # Sync internal command manager to ensure green visualization arrow is correct.
            # patch_obs_cmd only modifies what the policy sees. We must also override the
            # environment's internal command manager, which otherwise resamples periodically 
            # or on reset (which happens if the robot falls in the neuro_teacher config).
            if hasattr(env.unwrapped, "command_manager"):
                try:
                    vel_cmd = env.unwrapped.command_manager.get_term("base_velocity")
                    vel_cmd.vel_command_b[:, 0] = vx
                    vel_cmd.vel_command_b[:, 1] = vy
                    vel_cmd.vel_command_b[:, 2] = wz
                except Exception:
                    pass
            # Apply noise
            obs_input, is_spike = apply_noise(obs, step, noise_rng)
            if is_spike:
                print(f"  [Step {step:4d}] 💥 SPIKE")

            # Step
            actions = policy_fn(obs_input)
            obs, _, dones, infos = env.step(actions)
            obs = patch_obs_cmd(obs, vx, vy, wz)  # patch AFTER step

            # Read actual robot velocity (body-frame forward speed)
            try:
                robot = env.unwrapped.scene["robot"]
                actual_vx = robot.data.root_lin_vel_b[0, 0].item()
            except Exception:
                actual_vx = 0.0

            # Update velocity tracking history (sliding window)
            cmd_vx_history.append(vx)
            actual_vx_history.append(actual_vx)
            if len(cmd_vx_history) > VEL_HISTORY_LEN:
                cmd_vx_history.pop(0)
                actual_vx_history.pop(0)

            # Capture and annotate frame
            try:
                frame = env.unwrapped.render()
                if frame is not None:
                    if isinstance(frame, torch.Tensor):
                        frame = frame.cpu().numpy()
                    if frame.ndim == 4:
                        frame = frame[0]
                    if frame.dtype != np.uint8:
                        frame = (np.clip(frame, 0, 1) * 255).astype(np.uint8)

                    if HAS_CV2 and frame.shape[2] == 3:
                        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                        frame_bgr = annotate_frame(
                            frame_bgr, step, phase_name, phase_color,
                            phase_desc, args_cli.label, vx, wz, is_spike,
                            cmd_history=list(cmd_vx_history),
                            actual_history=list(actual_vx_history))

                        if video_writer is None:
                            h, w = frame_bgr.shape[:2]
                            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                            video_writer = cv2.VideoWriter(video_path, fourcc, 30, (w, h))
                            print(f"  [INFO] Video: {w}x{h} @ 30fps → {video_path}")

                        video_writer.write(frame_bgr)
            except Exception as e:
                if step == 0:
                    print(f"  [WARN] Frame capture failed: {e}")

            # Handle dones
            if dones.any():
                done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
                time_outs = infos.get("time_outs", None)
                for idx in done_ids.cpu().tolist():
                    is_timeout = time_outs is not None and time_outs[idx].item()
                    status = "timeout" if is_timeout else "FALL"
                    print(f"  [Step {step:4d}] Env {idx}: {status}")
                    timeline.append({"step": step, "event": status, "env": idx})

                if hasattr(policy_fn, 'reset_zacc'):
                    policy_fn.reset_zacc(done_ids)

    # Finalize
    if video_writer is not None:
        video_writer.release()
        print(f"\n  ✅ Video saved: {video_path}")

    # Save metadata
    meta_path = os.path.join(out_dir, f"{args_cli.label}_timeline.json")
    meta = {
        "label": args_cli.label,
        "checkpoint": args_cli.checkpoint,
        "policy_type": args_cli.policy_type,
        "seed": args_cli.seed,
        "commands": {
            "normal": {"vx": args_cli.fixed_vx, "vy": args_cli.fixed_vy, "wz": args_cli.fixed_wz},
            "turn": {"vx": args_cli.turn_vx, "wz": args_cli.turn_wz},
        },
        "noise_params": {
            "spike_scale": args_cli.spike_scale,
            "noise_std": args_cli.noise_std,
            "dropout_prob": args_cli.dropout_prob,
        },
        "phases": [
            {"name": name, "start": s, "end": e} for s, e, name, _, _ in PHASES
        ],
        "timeline": timeline,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  ✅ Timeline: {meta_path}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
