from __future__ import annotations

import hashlib
import math
import os
import re
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.converters import MeshConverter, MeshConverterCfg
from isaaclab.utils import configclass


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ASSET_DIR = os.path.join(SCRIPT_DIR, "asset")
CRATE_XY_SOURCE_PATH = Path(ASSET_DIR) / "box" / "Crate_xy.stl"

CRATE_XY_SCALE = (0.001, 0.001, 0.001)
CRATE_XY_MASS = 1.5
CRATE_XY_CONTACT_OFFSET = 0.002
CRATE_XY_REST_OFFSET = 0.0
CRATE_XY_SDF_MARGIN = 0.003
CRATE_XY_SDF_NARROW_BAND = 0.004
CRATE_XY_SDF_RESOLUTION = 512
CRATE_XY_SDF_SUBGRID_RESOLUTION = 8
CRATE_XY_LINEAR_DAMPING = 1.5
CRATE_XY_ANGULAR_DAMPING = 6.0
CRATE_XY_SOLVER_POSITION_ITERS = 64
CRATE_XY_SOLVER_VELOCITY_ITERS = 12
CRATE_XY_MAX_DEPENETRATION_VELOCITY = 0.06
CRATE_XY_MAX_LINEAR_VELOCITY = 2.0
CRATE_XY_MAX_ANGULAR_VELOCITY = 720.0
CRATE_XY_USD_CACHE_VERSION = "v5"


# RL-only robot startup pose.
# Edit this block if you want a different initial arm/elevator pose without touching fuwei_env_cfg(3).py.
RL_ROBOT_INIT_JOINT_POS = {
    "elevator_joint": -0.235147,
    "head_pitch_joint": 0.000012,
    # 左臂初始姿态 (left_arm_joint1~6)
    "left_arm_joint1": 1.822038,
    "left_arm_joint2": -0.705986,
    "left_arm_joint3": -1.820554,
    "left_arm_joint4": 0.456862,
    "left_arm_joint5": 0.877519,
    "left_arm_joint6": 4.642353,
    # 右臂初始姿态 (right_arm_joint1~6)
    "right_arm_joint1": 1.311635,
    "right_arm_joint2": 0.713834,
    "right_arm_joint3": 1.838722,
    "right_arm_joint4": -0.422263,
    "right_arm_joint5": -0.912381,
    "right_arm_joint6": 2.706549,
}

## At stacked position
# RL_ROBOT_INIT_JOINT_POS = {
#     "elevator_joint": 0.001661,
#     "head_pitch_joint": 0.000012,
#     # 左臂初始姿态 (left_arm_joint1~6)
#     "left_arm_joint1": 2.295903,
#     "left_arm_joint2": -1.370476,
#     "left_arm_joint3": -1.332652,
#     "left_arm_joint4": 0.845221,
#     "left_arm_joint5": 1.172102,
#     "left_arm_joint6": 4.725924,
#     # 右臂初始姿态 (right_arm_joint1~6)
#     "right_arm_joint1": 0.840521,
#     "right_arm_joint2": 1.340805,
#     "right_arm_joint3": 1.350863,
#     "right_arm_joint4": -0.877376,
#     "right_arm_joint5": -1.159275,
#     "right_arm_joint6": 2.583352,
# }



PRIMARY_BOX_INIT_POS = (-0.6963, -0.0005, 1.1469)
#When stacked
# PRIMARY_BOX_INIT_POS = (-0.7, 0.0, 0.685)

PRIMARY_BOX_INIT_QUAT = (0.70710678, 0.0, 0.0, 0.70710678)
SECONDARY_BOX_INIT_POS = (-0.7, 0.0, 0.49)
SECONDARY_BOX_INIT_QUAT = (0.70710678, 0.0, 0.0, 0.70710678)


def _sanitize_asset_token(text: str) -> str:
    token = re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_").lower()
    return token or "box"


def _crate_xy_generated_usd_path() -> str:
    if not CRATE_XY_SOURCE_PATH.is_file():
        raise FileNotFoundError(f"Crate_xy source mesh not found: {CRATE_XY_SOURCE_PATH}")

    usd_dir = Path(ASSET_DIR) / ".generated_box_usd"
    usd_dir.mkdir(parents=True, exist_ok=True)

    source_key = hashlib.sha1(str(CRATE_XY_SOURCE_PATH.resolve()).encode("utf-8")).hexdigest()[:8]
    usd_file_name = f"{_sanitize_asset_token(CRATE_XY_SOURCE_PATH.stem)}_{source_key}_{CRATE_XY_USD_CACHE_VERSION}.usd"
    usd_path = usd_dir / usd_file_name

    needs_rebuild = (not usd_path.exists()) or (usd_path.stat().st_mtime < CRATE_XY_SOURCE_PATH.stat().st_mtime)
    if needs_rebuild:
        mesh_converter_cfg = MeshConverterCfg(
            asset_path=str(CRATE_XY_SOURCE_PATH),
            force_usd_conversion=True,
            usd_dir=str(usd_dir),
            usd_file_name=usd_file_name,
            make_instanceable=False,
            scale=CRATE_XY_SCALE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=False,
                disable_gravity=False,
                enable_gyroscopic_forces=True,
                linear_damping=CRATE_XY_LINEAR_DAMPING,
                angular_damping=CRATE_XY_ANGULAR_DAMPING,
                max_linear_velocity=CRATE_XY_MAX_LINEAR_VELOCITY,
                max_angular_velocity=CRATE_XY_MAX_ANGULAR_VELOCITY,
                sleep_threshold=0.01,
                solver_position_iteration_count=CRATE_XY_SOLVER_POSITION_ITERS,
                solver_velocity_iteration_count=CRATE_XY_SOLVER_VELOCITY_ITERS,
                max_depenetration_velocity=CRATE_XY_MAX_DEPENETRATION_VELOCITY,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=CRATE_XY_MASS),
            collision_props=sim_utils.CollisionPropertiesCfg(
                contact_offset=CRATE_XY_CONTACT_OFFSET,
                rest_offset=CRATE_XY_REST_OFFSET,
            ),
            mesh_collision_props=sim_utils.SDFMeshPropertiesCfg(
                sdf_margin=CRATE_XY_SDF_MARGIN,
                sdf_narrow_band_thickness=CRATE_XY_SDF_NARROW_BAND,
                sdf_resolution=CRATE_XY_SDF_RESOLUTION,
                sdf_subgrid_resolution=CRATE_XY_SDF_SUBGRID_RESOLUTION,
            ),
        )
        MeshConverter(mesh_converter_cfg)

    return str(usd_path)


CRATE_XY_USD_PATH = _crate_xy_generated_usd_path()
BOX_VISUAL_MATERIAL = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.12, 0.38, 0.95), roughness=0.55)
LEFT_WRIST_CAMERA_Z_ANGLE_DEG = 60.0
RIGHT_WRIST_CAMERA_Z_ANGLE_DEG = -120.0


def _make_wrist_camera_quat(z_angle_deg: float) -> tuple[float, float, float, float]:
    theta = math.radians(z_angle_deg)
    return (0.0, math.sin(theta / 2.0), math.cos(theta / 2.0), 0.0)


LEFT_WRIST_CAMERA_ROT = _make_wrist_camera_quat(LEFT_WRIST_CAMERA_Z_ANGLE_DEG)
RIGHT_WRIST_CAMERA_ROT = _make_wrist_camera_quat(RIGHT_WRIST_CAMERA_Z_ANGLE_DEG)


def _make_crate_xy_box_cfg(
    *,
    prim_path: str,
    position: tuple[float, float, float],
    quat: tuple[float, float, float, float],
    kinematic: bool,
) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=CRATE_XY_USD_PATH,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=kinematic,
                disable_gravity=kinematic,
                enable_gyroscopic_forces=not kinematic,
                linear_damping=CRATE_XY_LINEAR_DAMPING,
                angular_damping=CRATE_XY_ANGULAR_DAMPING,
                max_linear_velocity=CRATE_XY_MAX_LINEAR_VELOCITY,
                max_angular_velocity=CRATE_XY_MAX_ANGULAR_VELOCITY,
                sleep_threshold=0.01,
                solver_position_iteration_count=CRATE_XY_SOLVER_POSITION_ITERS,
                solver_velocity_iteration_count=CRATE_XY_SOLVER_VELOCITY_ITERS,
                max_depenetration_velocity=CRATE_XY_MAX_DEPENETRATION_VELOCITY,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=CRATE_XY_MASS),
            collision_props=sim_utils.CollisionPropertiesCfg(
                contact_offset=CRATE_XY_CONTACT_OFFSET,
                rest_offset=CRATE_XY_REST_OFFSET,
            ),
            visual_material=BOX_VISUAL_MATERIAL,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=position, rot=quat),
    )


ROBOT_CFG = ArticulationCfg(
    prim_path="/World/envs/env_.*/Robot",
    spawn=sim_utils.UrdfFileCfg(
        asset_path=os.path.join(ASSET_DIR, "fuwei_description/urdf/Fuwei2.urdf"),
        fix_base=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=52,
            solver_velocity_iteration_count=8,
            fix_root_link=True,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="position",
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness=None,
                damping=None,
            ),
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.5, 0.5, 0.5),
            metallic=0.6,
            roughness=0.4,
        ),
    ),
    actuators={
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=["left_wheel_joint", "right_wheel_joint"],
            effort_limit_sim=1e7,
            velocity_limit_sim=0.001,
            stiffness=1e8,
            damping=1e6,
        ),
        "elevator": ImplicitActuatorCfg(
            joint_names_expr=["elevator_joint"],
            effort_limit_sim=50000.0,
            velocity_limit_sim=1.0,
            stiffness=1000000.0,
            damping=5000.0,
        ),
        "head_pitch": ImplicitActuatorCfg(
            joint_names_expr=["head_pitch_joint"],
            effort_limit_sim=10.0,
            velocity_limit_sim=1.0,
            stiffness=5000.0,
            damping=100.0,
        ),
        "left_heavy_joints": ImplicitActuatorCfg(
            joint_names_expr=["left_arm_joint[1-2]"],
            effort_limit_sim=400.0,
            velocity_limit_sim=3.14,
            stiffness=8000.0,
            damping=40.0,
        ),
        "left_medium_joints": ImplicitActuatorCfg(
            joint_names_expr=["left_arm_joint[3-4]"],
            effort_limit_sim=300.0,
            velocity_limit_sim=3.14,
            stiffness=6000.0,
            damping=20.0,
        ),
        "left_light_joints": ImplicitActuatorCfg(
            joint_names_expr=["left_arm_joint[5-6]"],
            effort_limit_sim=200.0,
            velocity_limit_sim=3.14,
            stiffness=5000.0,
            damping=8.0,
        ),
        "right_heavy_joints": ImplicitActuatorCfg(
            joint_names_expr=["right_arm_joint[1-2]"],
            effort_limit_sim=400.0,
            velocity_limit_sim=3.14,
            stiffness=8000.0,
            damping=40.0,
        ),
        "right_medium_joints": ImplicitActuatorCfg(
            joint_names_expr=["right_arm_joint[3-4]"],
            effort_limit_sim=300.0,
            velocity_limit_sim=3.14,
            stiffness=6000.0,
            damping=20.0,
        ),
        "right_light_joints": ImplicitActuatorCfg(
            joint_names_expr=["right_arm_joint[5-6]"],
            effort_limit_sim=200.0,
            velocity_limit_sim=3.14,
            stiffness=5000.0,
            damping=8.0,
        ),
        "left_gripper": ImplicitActuatorCfg(
            joint_names_expr=["left_gripper_joint.*"],
            effort_limit_sim=500.0,
            velocity_limit_sim=5.0,
            stiffness=50000.0,
            damping=200.0,
        ),
        "right_gripper": ImplicitActuatorCfg(
            joint_names_expr=["right_gripper_joint.*"],
            effort_limit_sim=500.0,
            velocity_limit_sim=5.0,
            stiffness=50000.0,
            damping=200.0,
        ),
    },
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(-1.5, 0.0, 0.0),
        joint_pos=RL_ROBOT_INIT_JOINT_POS,
        joint_vel={".*": 0.0},
    ),
)


@configclass
class RLEnvCfg(DirectRLEnvCfg):
    robot_cfg: ArticulationCfg = ROBOT_CFG
    primary_box_cfg: RigidObjectCfg = _make_crate_xy_box_cfg(
        prim_path="/World/envs/env_.*/CrateXYGrasp",
        position=PRIMARY_BOX_INIT_POS,
        quat=PRIMARY_BOX_INIT_QUAT,
        kinematic=False,
    )
    secondary_box_cfg: RigidObjectCfg = _make_crate_xy_box_cfg(
        prim_path="/World/envs/env_.*/CrateXYTable",
        position=SECONDARY_BOX_INIT_POS,
        quat=SECONDARY_BOX_INIT_QUAT,
        kinematic=True,
    )

    asset_root: str = ASSET_DIR
    table_usd_path: str = os.path.join(ASSET_DIR, "Folding_Table.usdz")
    table_pos: tuple[float, float, float] = (-0.7, 0, 0.25)
    table_scale: float = 0.006
    table_quat: tuple[float, float, float, float] = (0.5, 0.5, 0.5, 0.5)
    table_yaw_deg: float = 90.0
    table_collision_shape: str = "mesh"
    table_box_collider_size: tuple[float, float, float] = (1.50, 0.80, 0.05)
    table_box_collider_offset: tuple[float, float, float] = (0.0, 0.0, 0.36)
    spawn_table: bool = True
    spawn_floor: bool = True

    primary_box_name: str = "box_crate_xy_grasp"
    primary_box_prim_path: str = "/World/envs/env_0/CrateXYGrasp"
    primary_box_init_pos: tuple[float, float, float] = PRIMARY_BOX_INIT_POS
    primary_box_init_quat: tuple[float, float, float, float] = PRIMARY_BOX_INIT_QUAT

    secondary_box_name: str = "box_crate_xy_table"
    secondary_box_prim_path: str = "/World/envs/env_0/CrateXYTable"
    secondary_box_dynamic: bool = False
    secondary_box_init_pos: tuple[float, float, float] = SECONDARY_BOX_INIT_POS
    secondary_box_init_quat: tuple[float, float, float, float] = SECONDARY_BOX_INIT_QUAT

    decimation: int = 10
    episode_length_s: float = 10.0
    teleop_mode: bool = False
    action_space: int = 13
    observation_space: int = 48
    state_space: int = 0
    action_scale: float = 0.08

    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 240.0,
        render_interval=20,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=2.0,
            dynamic_friction=1.5,
            restitution=0.0,
        ),
        physx=sim_utils.PhysxCfg(
            enable_ccd=True,
            min_position_iteration_count=8,
            min_velocity_iteration_count=2,
        ),
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=1,
        env_spacing=4.0,
        replicate_physics=True,
    )
    head_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/camera_pitch_link_1/sim_camera",
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.03, 0.025, 0.0),
            rot=(0.65595, 0.26405, -0.26405, -0.65595),
            convention="opengl",
        ),
        data_types=["rgb", "depth"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=6.05,
            focus_distance=1.0,
            horizontal_aperture=11.5,
            clipping_range=(0.01, 10.0),
        ),
        width=640,
        height=480,
    )
    left_wrist_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/left_link7_1/left_wrist_cam",
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.035, 0.02, 0.045),
            rot=LEFT_WRIST_CAMERA_ROT,
            convention="opengl",
        ),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=3.5,
            focus_distance=1.0,
            horizontal_aperture=4.8,
            clipping_range=(0.01, 10.0),
        ),
        width=224,
        height=224,
    )
    right_wrist_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/right_link7_1/right_wrist_cam",
        offset=TiledCameraCfg.OffsetCfg(
            pos=(-0.035, -0.02, 0.045),
            rot=RIGHT_WRIST_CAMERA_ROT,
            convention="opengl",
        ),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=3.5,
            focus_distance=1.0,
            horizontal_aperture=4.8,
            clipping_range=(0.01, 10.0),
        ),
        width=224,
        height=224,
    )

    elevator_joint_names = ["elevator_joint"]
    left_arm_joint_names = [
        "left_arm_joint1",
        "left_arm_joint2",
        "left_arm_joint3",
        "left_arm_joint4",
        "left_arm_joint5",
        "left_arm_joint6",
    ]
    right_arm_joint_names = [
        "right_arm_joint1",
        "right_arm_joint2",
        "right_arm_joint3",
        "right_arm_joint4",
        "right_arm_joint5",
        "right_arm_joint6",
    ]
    left_gripper_joint_names = [
        "left_gripper_joint1",
        "left_gripper_joint2",
        "left_gripper_joint3",
        "left_gripper_joint4",
        "left_gripper_joint5",
        "left_gripper_joint6",
    ]
    right_gripper_joint_names = [
        "right_gripper_joint1",
        "right_gripper_joint2",
        "right_gripper_joint3",
        "right_gripper_joint4",
        "right_gripper_joint5",
        "right_gripper_joint6",
    ]
    left_ee_body_name: str = "left_link7_1"
    right_ee_body_name: str = "right_link7_1"

    goal_position = (0.0, 0.0, 1.4)
    success_distance: float = 0.05
    success_lift_height: float = 0.15
    success_hold_steps: int = 30
    lego_drop_height: float = 1.05

    rew_approach: float = 10.0
    rew_lift: float = 20.0
    rew_success: float = 50.0
    penalty_velocity: float = 0.01
    penalty_self_collision: float = 5.0
    min_ee_distance: float = 0.15
    penalty_joint_limit: float = 1.0
