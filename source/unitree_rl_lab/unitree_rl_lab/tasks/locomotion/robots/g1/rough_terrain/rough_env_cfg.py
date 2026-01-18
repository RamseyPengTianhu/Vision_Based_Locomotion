# Copyright (c) 2022-2025,
# The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns, CameraCfg
# from isaaclab.sensors import LidarSensorCfg  # 可选
# from isaaclab.sensors.ray_caster.patterns import LivoxPatternCfg  # 可选
import isaaclab.terrains as terrain_gen
from unitree_rl_lab.assets.robots.unitree import  UNITREE_G1_29DOF_MINIMAL_CFG, UNITREE_G1_29DOF_CFG_Previous


from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab.utils.noise import AdditiveGaussianNoiseCfg


# import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from unitree_rl_lab.tasks.locomotion import mdp


# 预置地形
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG, ROUGH_TERRAINS_CFG_Hard  # isort: skip
def euler_xyz_to_quat(roll, pitch, yaw):
    """
    Convert Euler angles (XYZ convention) to quaternion (x, y, z, w).
    Angles in radians.
    """
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy

    return (x, y, z, w)

FLAT_TERRAINS_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=1,
    num_cols=1,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        # 这里就是一块平的 mesh 平面
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0),
    },
)
# =========================
# Scene
# =========================
@configclass
class MySceneCfg(InteractiveSceneCfg):
    """Terrain scene with a legged robot."""

    # 地形
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=ROUGH_TERRAINS_CFG,
        # terrain_generator=ROUGH_TERRAINS_CFG_Hard,
        max_init_terrain_level=5,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )

    # terrain = TerrainImporterCfg(
    #     prim_path="/World/ground",
    #     terrain_type="generator",  # "plane", "generator"
    #     terrain_generator=FLAT_TERRAINS_CFG,  # None, ROUGH_TERRAINS_CFG
    #     max_init_terrain_level=FLAT_TERRAINS_CFG.num_rows - 1,
    #     collision_group=-1,
    #     physics_material=sim_utils.RigidBodyMaterialCfg(
    #         friction_combine_mode="multiply",
    #         restitution_combine_mode="multiply",
    #         static_friction=1.0,
    #         dynamic_friction=1.0,
    #     ),
    #     visual_material=sim_utils.MdlFileCfg(
    #         mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
    #         project_uvw=True,
    #         texture_scale=(0.25, 0.25),
    #     ),
    #     debug_vis=False,
    # )
    

    # 机器人
    robot: ArticulationCfg = MISSING

    # 高度扫描（teacher 用）
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )


    # lidar_sensor = LidarSensorCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/base",
    #     offset=LidarSensorCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(0, 1, 0., 0.)),
    #     ray_alignment = "yaw",
    #     pattern_cfg=LivoxPatternCfg(
    #         sensor_type="mid360",
    #         # samples=24000,  # Reduced for better performance with 1024 envs
    #         samples=20000,  # Reduced for better performance with 1024 envs
    #         # samples=20,  # Reduced for better performance with 1024 envs
    #     ),
    #     mesh_prim_paths=["/World/ground","/World/static"],
    #     max_distance=20.0,
    #     # max_distance=20.0,
    #     min_range=0.2,
    #     return_pointcloud=True,  # Disable pointcloud for performance
    #     pointcloud_in_world_frame=False,
    #     enable_sensor_noise=False,  # Disable noise for pure performance test
    #     random_distance_noise=0.0,
    #     update_frequency=25.0,  # 25 Hz for better performance
    #     debug_vis=False,  # Disable visualization for performance
    # )


    # camera = CameraCfg(
    #     # name="camera",                         # ★ 一定要叫 "camera"：和 SceneEntityCfg("camera") 对齐
    #     prim_path="{ENV_REGEX_NS}/Robot/base/front_depth_cam",  # 挂在机器人 base 下（会作为其子 prim）
    #     update_period=1.0/30.0,                     # 10 Hz（和 ObsTerm 的 refresh_hz=10.0 对齐）
    #     width=640, height=480,                 # ★ 保证 >= 64x48，建议 160x120 或 320x240
    #     data_types=["distance_to_image_plane"],                  # 你目前 ObsTerm 用的是 data_type="depth"
    #     spawn=sim_utils.PinholeCameraCfg(
    #         focal_length=9.731,
    #         focus_distance=400.0,
    #         horizontal_aperture=16.0,
    #         # clipping_range=(0.1, 6.0),       # ★ 近远裁剪，避免过近无效；远处>6m 直接裁掉

    #     ),
    #     offset=CameraCfg.OffsetCfg(
    #         pos=(0.05, 0.0, 0.43),            # 相机装在机身前上方
 
    #         rot=euler_xyz_to_quat( math.radians(90.0), math.radians(180.0), math.radians(50.0)),

    #         convention="ros",
    #     ),

    # )

    # 接触力
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True
    )
    

    # 光照
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


# =========================
# MDP
# =========================
@configclass
class CommandsCfg:
    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=1.0,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(-1.0, 1.0),
            ang_vel_z=(-1.0, 1.0),
            heading=(-math.pi, math.pi),
        ),
    )


@configclass
class ActionsCfg:
    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=0.5, use_default_offset=True
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    # ---------- Teacher 观测（privileged） ----------
    @configclass
    class TeacherObsCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        last_action = ObsTerm(func=mdp.last_action)
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            noise=Unoise(n_min=-0.1, n_max=0.1),
            clip=(-1.0, 1.0),
        )

        def __post_init__(self):

            self.enable_corruption = True
            self.concatenate_terms = True

    # ---------- Student 观测（深度特征） ----------
    @configclass
    class PolicyStudentCfg(ObsGroup):
        # base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        last_action = ObsTerm(func=mdp.last_action)

        # 深度 → 预训练网络 → 特征向量
        # depth_latent = ObsTerm(
        #     func=mdp.depth_cnn_latent,
        #     params=dict(
        #         sensor_cfg=SceneEntityCfg("camera"),
        #         data_type="distance_to_camera",
        #         convert_perspective_to_orthogonal=True,
        #         clip_min=0.0,
        #         clip_max=6.0,
        #         add_gaussian_noise=True,
        #         noise_std=0.02,
        #         out_dim=128,     # ★ 想要多少维 latent 就写多少
        #     ),
        #     noise=None,
        #     clip=None,
        # )

        # forward_depth = ObsTerm(
        #     func=mdp.depth_image_flat,
        #     params=dict(
        #         sensor_cfg=SceneEntityCfg("camera"),
        #         data_type="distance_to_image_plane",
        #         convert_perspective_to_orthogonal=False,
        #         crop_top_bottom=(0, 0),     # 与官方/你自己的相机几何对齐
        #         crop_left_right=(0, 0),
        #         out_hw=(48, 64),
        #         clip_min=0.1,
        #         clip_max=3.0,
        #         refresh_hz=30.0,
        #         delay_s=0.20,
        #         # control_dt 可不填，函数会从 env 上推断
        #     ),
        #     noise=AdditiveGaussianNoiseCfg(std=0.01),
        #     clip=None,
        # )

        

        

        # lidar_distances = ObsTerm(
        #     func=mdp.height_scan,  # We can reuse height_scan function as it works with any ray caster
        #     params={"sensor_cfg": SceneEntityCfg("lidar_sensor")},
        #     noise=Unoise(n_min=-0.1, n_max=0.1),
        #     clip=(-1.0, 1.0),
        # )

        def __post_init__(self):
            # self.history_length = 5
            self.enable_corruption = True
            self.concatenate_terms = True  

    # 绑定观测组
    policy: PolicyStudentCfg = PolicyStudentCfg()
    teacher: TeacherObsCfg = TeacherObsCfg()

    # @configclass
    # class PolicyCfg(ObsGroup):
    #     """Observations for policy group."""

    #     # observation terms (order preserved)
    #     base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
    #     # base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
    #     base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
    #     projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
    #     velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    #     joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
    #     # joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
    #     joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
    #     last_action = ObsTerm(func=mdp.last_action)
    #     height_scan = ObsTerm(
    #         func=mdp.height_scan,
    #         params={"sensor_cfg": SceneEntityCfg("height_scanner")},
    #         noise=Unoise(n_min=-0.1, n_max=0.1),
    #         clip=(-1.0, 1.0),
    #     )
    #     # gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": 0.8})

    #     def __post_init__(self):
    #         self.enable_corruption = True
    #         self.concatenate_terms = True

    # # observation groups
    # policy: PolicyCfg = PolicyCfg()

    # @configclass
    # class CriticCfg(ObsGroup):
    #     """Observations for critic group."""

    #     base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
    #     base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2)
    #     projected_gravity = ObsTerm(func=mdp.projected_gravity)
    #     velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    #     joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel)
    #     joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05)
    #     last_action = ObsTerm(func=mdp.last_action)
    #     height_scan = ObsTerm(
    #         func=mdp.height_scan,
    #         params={"sensor_cfg": SceneEntityCfg("height_scanner")},
    #         noise=Unoise(n_min=-0.1, n_max=0.1),
    #         clip=(-1.0, 1.0),
    #     )
    #     # gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": 0.8})
    #     # height_scanner = ObsTerm(func=mdp.height_scan,
    #     #     params={"sensor_cfg": SceneEntityCfg("height_scanner")},
    #     #     clip=(-1.0, 5.0),
    #     # )

    #     def __post_init__(self):
    #         self.enable_corruption = True
    #         self.concatenate_terms = True

    # # privileged observations
    # critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    
    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.8, 0.8),
            "dynamic_friction_range": (0.6, 0.6),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-5.0, 5.0),
            "operation": "add",
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.01, 0.01)},
        },
    )

    # reset
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", body_names="base"), "force_range": (-0.0, 0.0), "torque_range": (-0.0, 0.0)},
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.5, 0.5),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale, mode="reset", params={"position_range": (0.5, 1.5), "velocity_range": (0.0, 0.0)}
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )

    # ----Phase 2 training----
    
    # camera_pose = EventTerm(
    #     func=mdp.randomize_camera_pose_full,
    #     mode="reset",
    #     params=dict(
    #         camera_cfg=SceneEntityCfg("camera"),
    #         pos_ranges=dict(x=(-0.01, 0.08), y=(-0.03, 0.03), z=(-0.1, 0.05)),
    #         rot_ranges_deg=dict(roll=(-3, 3), pitch=(-3, 3), yaw=(-15, 15)),
    #     ),
    # )



    # depth_noise = EventTerm(
    #     func=mdp.randomize_depth_noise_params,
    #     mode="reset",
    #     params=dict(
    #         sensor_cfg=SceneEntityCfg("camera"),
    #         near_noise_std=(0.02, 0.05),
    #         far_noise_std=(0.06, 0.12),
    #         dropout_prob_range=(0.01, 0.04),
    #         blackout_block_prob=(0.05, 0.15),
    #         artifacts_prob=0.20,
    #         contour_prob=0.30,
    #         sky_prob=0.20,
    #         stereo_prob=0.10,
    #         spike_prob=0.01,
    #         attr_name="depth_noise_active",
    #     ),
    # )
    # 在 interval 模式下周期性推

    # sustained_push = EventTerm(

    #     func=mdp.sustained_external_force,

    #     mode="interval",

    #     interval_range_s=(10.0, 15.0),

    #     params={

    #         "asset_cfg": SceneEntityCfg("robot", body_names=["torso_link"]),

    #         "force_range": [(-40.0, 40.0), (-40.0, 40.0), (-10.0, 10.0)],

    #         "duration_s": 0.5,

    #         "start_probability": 0.1,

    #         # ✅ 绝对不要写 env_ids！

    #     }

    # )

    # pull_legs = EventTerm(

    #     func=mdp.apply_external_force_torque,

    #     mode="interval",

    #     interval_range_s=(12.0, 20.0),

    #     params={

    #         "asset_cfg": SceneEntityCfg("robot", body_names=[".*_hip_", ".*_torso_", ".*_shoulder_"]),  # 匹配所有腿部件

    #         "force_range": {"x": (-20.0, 20.0), "y": (-20.0, 20.0), "z": (-10.0, 10.0)},

    #         "torque_range": {"x": (-5.0, 5.0), "y": (-5.0, 5.0), "z": (-5.0, 5.0)},

    #     },

    # )

    # ========= 新增：reset 时随机相机位姿（基于你指定的绝对范围） =========
    # camera_pose = EventTerm(
    #     func=mdp.randomize_camera_pose_simple,
    #     mode="reset",
    #     params=dict(
    #         sensor_cfg=SceneEntityCfg("camera"),
    #         pos_range={"x": (0.02, 0.15), "y": (0.0, 0.0), "z": (0.30, 0.43)},
    #         pitch_range_deg=(35.0, 60.0),
    #         pitch_sign=-1.0,
    #     ),
    # )

    # camera_fov = EventTerm(
    #     func=mdp.randomize_camera_intrinsics_usd,
    #     mode="usd",      # ⚠ 必须是 usd
    #     params=dict(
    #         prim_path_regex="{ENV_REGEX_NS}/Robot/base/front_depth_cam",
    #         focal_len_range=(7.6, 9.3),
    #         horiz_aperture_range=(15.0, 17.0),
    #         clip_near_range=(0.08, 0.12),
    #         clip_far_range=(5.5, 6.5),
    #     ),
    # )
    # depth_latency = EventTerm(
    #     func=mdp.randomize_depth_latency,
    #     mode="reset",
    #     params=dict(
    #         sensor_cfg=SceneEntityCfg("camera"),
    #         latency_range=(0.18, 0.26),   # 你可以根据 D435i 测出来的延迟上下浮动
    #         attr_name="depth_latency_s",
    #     ),
    # )

    # depth_noise = EventTerm(
    #     func=mdp.randomize_depth_noise_params,
    #     mode="reset",
    #     params=dict(
    #         sensor_cfg=SceneEntityCfg("camera"),
    #         speckle_std_range=(0.01, 0.10),
    #         dropout_prob_range=(0.01, 0.08),
    #         blackout_block_prob=0.02,
    #         near_noise_std=(0.01, 0.03),
    #         far_noise_std=(0.05, 0.10),
    #         far_distance=2.0,
    #         attr_name="depth_noise_data",
    #     ),
    # )

    # random_lighting = EventTerm(
    #     func=mdp.randomize_lighting_params,
    #     mode="reset",
    #     is_global_time=False,
    #     params={
    #         "prim_path_regex": "/World/Light.*",
    #         "intensity_range": (200.0, 600.0),
    #         "color_range": ((0.6, 1.0), (0.6, 1.0), (0.6, 1.0)),
    #         "elevation_range_deg": (15.0, 55.0),
    #         "azimuth_range_deg": (-90.0, 90.0),
    #     },
    # )

    # random_material = EventTerm(
    #     func=mdp.randomize_material_params,
    #     mode="reset",
    #     params={
    #         "prim_path_regex": "/World/ground/Looks/*",
    #         "roughness_range": (0.10, 0.85),
    #         "metallic_range": (0.00, 0.40),
    #         "albedo_scale_range": (0.7, 1.4),
    #     },
    # )

    # camera_jitter = EventTerm(
    #     func=mdp.randomize_camera_jitter_params,
    #     mode="reset",
    #     is_global_time=False,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("camera"),
    #         "pos_jitter_range": {"x": (-0.004, 0.004), "y": (-0.002, 0.002), "z": (-0.004, 0.004)},
    #         "rot_jitter_deg": {"roll": (-2.5, 2.5), "pitch": (-3.0, 3.0), "yaw": (-2.0, 2.0)},
    #     },
    # )



@configclass
class RewardsCfg:
    """Reward terms for the MDP."""
    

    # -- penalties
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-5)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_world_exp, weight=2.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=0.25,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "threshold": 0.4,
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
        },
    )

    # Penalize ankle joint limits
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"])},
    )
    # Penalize deviation from default of the joints that are not essential for locomotion
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw_joint", ".*_hip_roll_joint"])},
    )
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_shoulder_pitch_joint",
                    ".*_shoulder_roll_joint",
                    ".*_shoulder_yaw_joint",
                    ".*_elbow_joint",
                    ".*_wrist_.*",

                    
                ],
            )
        },
    )
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-2.5)

    joint_deviation_waists = RewTerm(
            func=mdp.joint_deviation_l1,
            # weight=-0.1,
            weight=-0.5,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=[
                        "waist_yaw_joint",
                        "waist_pitch_joint",
                        "waist_roll_joint",
                    ],
                )
            },
    )


    base_height = RewTerm(
        func=mdp.base_height_l2_robust,
        # weight=-10.0,
        weight=-5.0,
        params={
            # "target_height": 0.74,
            "target_height": 0.76,
            "sensor_cfg": SceneEntityCfg("height_scanner"),
            # "max_terrain_adjust": 0.3,  # 可调范围 ±0.3m
        }
    )

    # ----Phase 2 training----
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
        },
    )

    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.001)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0)
    energy = RewTerm(func=mdp.energy, weight=-2e-5)


    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="(?!.*ankle.*).*"), "threshold": 1.0},
    )
    fly = RewTerm(
        func=mdp.fly,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"), "threshold": 1.0},
    )

    feet_flat_ori = RewTerm(
        func=mdp.feet_orientation_contact,
        weight=-0.4,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
        },
    )
    stand_still = RewTerm(func=mdp.stand_still_v2, weight=-0.3, params={"command_name": "base_velocity", "offset": 4.0})


    # feet_too_near = RewTerm(
    #     func=mdp.feet_too_near_humanoid,
    #     weight=-2.0,
    #     params={"asset_cfg": SceneEntityCfg("robot", body_names=[".*ankle_roll.*"]), "threshold": 0.2},
    # )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 1.0},
    )
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})



@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)


# =========================
# Env Config
# =========================
@configclass
class LocomotionVelocityRoughEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    scene: MySceneCfg = MySceneCfg(num_envs=2048, env_spacing=2.5)

    # Basic
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()

    # MDP
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

        



    def __post_init__(self):
        # post init of parent
        # super().__post_init__()
        # Scene
        # simulation basics
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        # 传感器更新周期对齐

        # if self.scene.lidar_sensor is not None:
        #     self.scene.lidar_sensor.update_period = self.decimation * self.sim.dt
        if getattr(self.scene, "height_scanner", None) is not None:
            self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        # if getattr(self.scene, "camera", None) is not None:
        #     self.scene.camera.update_period = self.decimation * self.sim.dt * 5   # 0.02 * 5 = 0.1 s
        if getattr(self.scene, "contact_forces", None) is not None:
            self.scene.contact_forces.update_period = self.sim.dt

        # curriculum 启用/禁用
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False

        # print("[DEBUG] G1_MINIMAL_CFG.spawn.usd_path =", G1_MINIMAL_CFG.spawn.usd_path)
        # self.scene.robot = UNITREE_G1_29DOF_MINIMAL_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot = UNITREE_G1_29DOF_CFG_Previous.replace(prim_path="{ENV_REGEX_NS}/Robot")


        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/torso_link"
        # self.scene.lidar_sensor.prim_path = "{ENV_REGEX_NS}/Robot/torso_link"
        # self.scene.camera.prim_path = "{ENV_REGEX_NS}/Robot/torso_link/front_cam"

        # Randomization
        # self.events.push_robot = None
        self.events.add_base_mass = None
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.events.base_external_force_torque.params["asset_cfg"].body_names = ["torso_link"]
        self.events.reset_base.params = {
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        }
        self.events.base_com = None

        # Rewards
        self.rewards.lin_vel_z_l2.weight = 0.0
        self.rewards.undesired_contacts = None
        self.rewards.flat_orientation_l2.weight = -1.0
        self.rewards.action_rate_l2.weight = -0.005
        self.rewards.dof_acc_l2.weight = -1.25e-7
        self.rewards.dof_acc_l2.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_hip_.*", ".*_knee_joint"]
        )
        self.rewards.dof_torques_l2.weight = -1.5e-7
        self.rewards.dof_torques_l2.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"]
        )

        # Commands
        self.commands.base_velocity.ranges.lin_vel_x = (-0.5, 1.5)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.57, 1.57)

        # terminations
        self.terminations.base_contact.params["sensor_cfg"].body_names = "torso_link"



@configclass
class LocomotionVelocityRoughEnvCfg_PLAY(LocomotionVelocityRoughEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.episode_length_s = 40.0
        # spawn the robot randomly in the grid (instead of their terrain levels)
        self.scene.terrain.max_init_terrain_level = None
        # reduce the number of terrains to save memory
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 10
            self.scene.terrain.terrain_generator.num_cols = 10
            self.scene.terrain.terrain_generator.curriculum = False

        self.commands.base_velocity.ranges.lin_vel_x = (1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        # self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
        # disable randomization for play
        self.observations.policy.enable_corruption = False
        # remove random pushing
        self.events.base_external_force_torque = None
        self.events.push_robot = None
