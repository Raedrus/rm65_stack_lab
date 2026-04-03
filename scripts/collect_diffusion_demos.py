#!/usr/bin/env python3
"""Automatic local-descent demonstration collector for the Fuwei stacking env."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from isaaclab.app import AppLauncher


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect automatic diffusion demos in the Fuwei stack env.")
    parser.add_argument("--output-dir", type=str, default="data/diffusion_demos")
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--settle-seconds", type=float, default=0.5)
    parser.add_argument("--max-steps", type=int, default=220)
    parser.add_argument("--xy-jitter", type=float, default=0.05)
    parser.add_argument("--target-point-x", type=float, default=-0.7)
    parser.add_argument("--target-point-y", type=float, default=0.0)
    parser.add_argument("--target-point-z", type=float, default=0.686)
    parser.add_argument(
        "--stack-fit-inset-z",
        type=float,
        default=0.0,
        help="Optional manual downward bias for the final stacked root target. Keep at 0.0 for natural mesh-driven fit.",
    )
    parser.add_argument("--target-quat-w", type=float, default=0.70710678)
    parser.add_argument("--target-quat-x", type=float, default=0.0)
    parser.add_argument("--target-quat-y", type=float, default=0.0)
    parser.add_argument("--target-quat-z", type=float, default=0.70710678)
    parser.add_argument("--handoff-height-above-stack", type=float, default=0.05)
    parser.add_argument("--target-box-z", type=float, default=None)
    parser.add_argument("--camera-subsample", type=int, default=2)
    parser.add_argument("--depth-max-dist", type=float, default=1.5)
    parser.add_argument("--disable-rgbd", action="store_true")
    parser.add_argument("--save-wrist-rgb", action="store_true")
    parser.add_argument(
        "--perception-backend",
        type=str,
        default="task_context",
        choices=["none", "sim_proxy", "task_context"],
    )
    parser.add_argument("--rgb-embed-backend", type=str, default="dinov2", choices=["none", "dinov2"])
    parser.add_argument("--dinov2-model", type=str, default="dinov2_vits14")
    parser.add_argument("--dinov2-device", type=str, default="")
    parser.add_argument("--dinov2-crop-size", type=int, default=224)
    parser.add_argument("--rgb-crop-margin", type=int, default=18)
    parser.add_argument("--primary-crop-extra-margin", type=int, default=8)
    parser.add_argument("--primary-crop-extra-top-margin", type=int, default=0)
    parser.add_argument("--primary-crop-extra-bottom-margin", type=int, default=18)
    parser.add_argument("--pointcloud-points-per-box", type=int, default=128)
    parser.add_argument("--pointcloud-crop-margin", type=int, default=12)
    parser.add_argument("--perception-pos-noise-std", type=float, default=0.0)
    parser.add_argument("--perception-yaw-noise-deg", type=float, default=0.0)
    parser.add_argument("--target-latch-confidence", type=float, default=0.5)
    parser.add_argument("--disable-perception-ui", action="store_true")
    parser.add_argument(
        "--mask-visualization-backend",
        type=str,
        default="none",
        choices=["none", "sam3_socket"],
    )
    parser.add_argument("--mask-server-host", type=str, default="127.0.0.1")
    parser.add_argument("--mask-server-port", type=int, default=5567)
    parser.add_argument("--mask-server-timeout-sec", type=float, default=2.0)
    parser.add_argument("--mask-text-prompt", type=str, default="box")
    parser.add_argument("--mask-primary-max-dist", type=float, default=0.35)
    parser.add_argument("--mask-table-z-min", type=float, default=0.40)
    parser.add_argument("--mask-table-z-max", type=float, default=0.70)
    parser.add_argument("--grip-state", type=float, default=0.10)
    parser.add_argument("--elevator-min", type=float, default=-0.34)
    parser.add_argument("--elevator-max", type=float, default=0.24)
    parser.add_argument("--xy-gain", type=float, default=0.55)
    parser.add_argument("--z-gain", type=float, default=0.6)
    parser.add_argument("--xy-step-limit", type=float, default=0.004)
    parser.add_argument("--z-step-limit", type=float, default=0.004)
    parser.add_argument("--elevator-z-fraction", type=float, default=0.35)
    parser.add_argument("--arm-z-fraction", type=float, default=0.65)
    parser.add_argument("--elevator-z-sign", type=float, default=-1.0)
    parser.add_argument("--descent-slowdown-radius", type=float, default=0.05)
    parser.add_argument("--success-xy-tol", type=float, default=0.01)
    parser.add_argument("--success-z-tol", type=float, default=0.01)
    parser.add_argument("--success-hold-steps", type=int, default=8)
    parser.add_argument("--coupled-carry-squeeze-dist", type=float, default=0.02)
    parser.add_argument("--coupled-carry-lift-dist", type=float, default=0.010)
    parser.add_argument(
        "--descend-squeeze-scale",
        type=float,
        default=1.0,
        help="Multiplier for carry squeeze during final descend; values below 1 are ignored so the grip never loosens near stack.",
    )
    parser.add_argument("--stack-orientation-tol-deg", type=float, default=10.0)
    parser.add_argument("--descend-orientation-blend", type=float, default=0.08)
    parser.add_argument("--release-hold-steps", type=int, default=10)
    parser.add_argument(
        "--release-grip-state",
        type=float,
        default=-1.0,
        help="Symmetric gripper state used once the box is placed; set negative to leave fingers unchanged.",
    )
    parser.add_argument(
        "--release-wrist-rot-delta",
        type=float,
        default=0.025,
        help="Per-step wrist rotation in radians during release, matching the teleop 1/2-style local z rotation.",
    )
    parser.add_argument("--release-left-wrist-z-dir", type=float, default=1.0)
    parser.add_argument("--release-right-wrist-z-dir", type=float, default=-1.0)
    parser.add_argument(
        "--retreat-joint-step-limit",
        type=float,
        default=0.12,
        help="Max per-step joint change during the direct joint-space retreat pose.",
    )
    parser.add_argument("--retreat-joint-tol", type=float, default=0.03)
    parser.add_argument("--retreat-hold-steps", type=int, default=6)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--settle-log-every", type=int, default=120)
    AppLauncher.add_app_launcher_args(parser)
    return parser


PARSER = build_arg_parser()
CLI_ARGS = PARSER.parse_args()
if hasattr(CLI_ARGS, "enable_cameras"):
    CLI_ARGS.enable_cameras = True
if hasattr(CLI_ARGS, "headless") and CLI_ARGS.headless is None:
    CLI_ARGS.headless = False
APP_LAUNCHER = AppLauncher(CLI_ARGS)
simulation_app = APP_LAUNCHER.app

try:
    import matplotlib
except ImportError:
    matplotlib = None

from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.utils.math import subtract_frame_transforms
from rm65_stack_lab.envs.fuwei_stack import RLEnv, RLEnvCfg
from rm65_stack_lab.perception import DinoV2BoxEmbedder
from rm65_stack_lab.perception.dinov2_embedder import CropBox
from rm65_stack_lab.perception.mask_rpc import MaskRPCClient


# Crate_xy mesh bounds after applying the 0.001 asset scale.
# The generated USD appears slightly lower than the raw STL visual frame, so we keep
# a small shared z correction here to align overlays and depth-refined estimates.
CRATE_XY_LOCAL_Z_VISUAL_BIAS = -0.0080
CRATE_XY_LOCAL_MIN = np.array([-0.2735, -0.1810, -0.0080 + CRATE_XY_LOCAL_Z_VISUAL_BIAS], dtype=np.float32)
CRATE_XY_LOCAL_MAX = np.array([0.2735, 0.1810, 0.1980 + CRATE_XY_LOCAL_Z_VISUAL_BIAS], dtype=np.float32)
CRATE_XY_LOCAL_CENTER = np.array([0.0, 0.0, 0.0950 + CRATE_XY_LOCAL_Z_VISUAL_BIAS], dtype=np.float32)
CRATE_XY_LOCAL_GRASP_REFERENCE = np.array([0.0, 0.0, 0.1510 + CRATE_XY_LOCAL_Z_VISUAL_BIAS], dtype=np.float32)
CRATE_XY_LOCAL_CORNERS = np.array(
    [
        [CRATE_XY_LOCAL_MIN[0], CRATE_XY_LOCAL_MIN[1], CRATE_XY_LOCAL_MIN[2]],
        [CRATE_XY_LOCAL_MAX[0], CRATE_XY_LOCAL_MIN[1], CRATE_XY_LOCAL_MIN[2]],
        [CRATE_XY_LOCAL_MAX[0], CRATE_XY_LOCAL_MAX[1], CRATE_XY_LOCAL_MIN[2]],
        [CRATE_XY_LOCAL_MIN[0], CRATE_XY_LOCAL_MAX[1], CRATE_XY_LOCAL_MIN[2]],
        [CRATE_XY_LOCAL_MIN[0], CRATE_XY_LOCAL_MIN[1], CRATE_XY_LOCAL_MAX[2]],
        [CRATE_XY_LOCAL_MAX[0], CRATE_XY_LOCAL_MIN[1], CRATE_XY_LOCAL_MAX[2]],
        [CRATE_XY_LOCAL_MAX[0], CRATE_XY_LOCAL_MAX[1], CRATE_XY_LOCAL_MAX[2]],
        [CRATE_XY_LOCAL_MIN[0], CRATE_XY_LOCAL_MAX[1], CRATE_XY_LOCAL_MAX[2]],
    ],
    dtype=np.float32,
)
CRATE_XY_BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
TARGET_BOX_EXTRA_LOCAL_Z_BIAS = -0.0080


def offset_local_geometry(
    local_center: np.ndarray,
    local_corners: np.ndarray,
    *,
    z_offset: float,
) -> tuple[np.ndarray, np.ndarray]:
    center = np.asarray(local_center, dtype=np.float32).copy()
    corners = np.asarray(local_corners, dtype=np.float32).copy()
    center[2] += float(z_offset)
    corners[:, 2] += float(z_offset)
    return center, corners


TARGET_CRATE_XY_LOCAL_CENTER, TARGET_CRATE_XY_LOCAL_CORNERS = offset_local_geometry(
    CRATE_XY_LOCAL_CENTER,
    CRATE_XY_LOCAL_CORNERS,
    z_offset=TARGET_BOX_EXTRA_LOCAL_Z_BIAS,
)

# Measured "arms away" retreat pose used after stacking. This is a direct
# joint-space target so the whole arm clears the box rather than only moving the
# wrist / link7 target.
DEFAULT_RETREAT_LEFT_ARM_JOINTS = np.array(
    [2.404537, -1.277441, -1.187584, 0.990894, 1.083768, 4.958109],
    dtype=np.float32,
)
DEFAULT_RETREAT_RIGHT_ARM_JOINTS = np.array(
    [0.757850, 1.275903, 1.183978, -0.967827, -1.073046, 2.377334],
    dtype=np.float32,
)


def make_box_corners(local_min: np.ndarray, local_max: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [local_min[0], local_min[1], local_min[2]],
            [local_max[0], local_min[1], local_min[2]],
            [local_max[0], local_max[1], local_min[2]],
            [local_min[0], local_max[1], local_min[2]],
            [local_min[0], local_min[1], local_max[2]],
            [local_max[0], local_min[1], local_max[2]],
            [local_max[0], local_max[1], local_max[2]],
            [local_min[0], local_max[1], local_max[2]],
        ],
        dtype=np.float32,
    )


def compute_mesh_local_geometry(mesh) -> tuple[np.ndarray, np.ndarray]:
    bounds = np.asarray(mesh.bounds, dtype=np.float32)
    local_min = bounds[0]
    local_max = bounds[1]
    local_center = 0.5 * (local_min + local_max)
    local_corners = make_box_corners(local_min, local_max)
    local_center[2] += float(CRATE_XY_LOCAL_Z_VISUAL_BIAS)
    local_corners[:, 2] += float(CRATE_XY_LOCAL_Z_VISUAL_BIAS)
    return local_center.astype(np.float32), local_corners.astype(np.float32)


def process_depth_image(depth_data, max_dist: float = 2.0) -> np.ndarray:
    depth = np.asarray(depth_data).squeeze()
    depth = np.nan_to_num(depth, nan=max_dist, posinf=max_dist, neginf=0.0)
    depth = np.clip(depth, 0.0, max_dist)
    depth_norm = depth / max(max_dist, 1e-6)
    if matplotlib is not None:
        color = matplotlib.colormaps["turbo"](depth_norm)
        return (color[:, :, :3] * 255).astype(np.uint8)
    red = ((1.0 - depth_norm) * 255.0).clip(0.0, 255.0)
    green = ((1.0 - np.abs(depth_norm - 0.5) * 2.0) * 255.0).clip(0.0, 255.0)
    blue = (depth_norm * 255.0).clip(0.0, 255.0)
    return np.stack([red, green, blue], axis=-1).astype(np.uint8)


def tensor_to_uint8_image(data: torch.Tensor | np.ndarray) -> np.ndarray:
    array = data.detach().cpu().numpy() if isinstance(data, torch.Tensor) else np.asarray(data)
    array = np.squeeze(array)
    if array.ndim == 2:
        return np.repeat(array[:, :, None], 3, axis=2).astype(np.uint8)
    if array.ndim != 3:
        raise ValueError(f"Expected 2D or 3D image, got {array.shape}")
    if array.shape[-1] == 4:
        array = array[:, :, :3]
    if array.dtype == np.uint8:
        return array
    if np.issubdtype(array.dtype, np.floating):
        scale = 255.0 if array.max() <= 1.5 else 1.0
        return np.clip(array * scale, 0.0, 255.0).astype(np.uint8)
    return np.clip(array, 0.0, 255.0).astype(np.uint8)


def quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in quat_wxyz]
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def quat_normalize(quat_wxyz: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat_wxyz, dtype=np.float32)
    norm = float(np.linalg.norm(quat))
    if norm <= 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return quat / norm


def quat_conjugate(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in quat_wxyz]
    return np.array([w, -x, -y, -z], dtype=np.float32)


def quat_multiply(lhs_wxyz: np.ndarray, rhs_wxyz: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = [float(v) for v in lhs_wxyz]
    rw, rx, ry, rz = [float(v) for v in rhs_wxyz]
    return np.array(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        dtype=np.float32,
    )


def quat_inverse(quat_wxyz: np.ndarray) -> np.ndarray:
    quat = quat_normalize(quat_wxyz)
    return quat_conjugate(quat)


def quat_angle_deg(lhs_wxyz: np.ndarray, rhs_wxyz: np.ndarray) -> float:
    lhs = quat_normalize(lhs_wxyz)
    rhs = quat_normalize(rhs_wxyz)
    dot = float(np.clip(np.abs(np.dot(lhs, rhs)), 0.0, 1.0))
    return float(np.degrees(2.0 * np.arccos(dot)))


def yaw_quat_wxyz(yaw_rad: float) -> np.ndarray:
    half = 0.5 * float(yaw_rad)
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float32)


def align_quat_hemisphere(reference_wxyz: np.ndarray, candidate_wxyz: np.ndarray) -> np.ndarray:
    """Keep quaternion targets sign-consistent across frames.

    q and -q encode the same rotation, but a sign flip between frames can look
    like a huge orientation jump to downstream pose controllers. We align each
    fresh wrist quaternion with the previously commanded target before sending it
    back into IK.
    """

    reference = quat_normalize(np.asarray(reference_wxyz, dtype=np.float32))
    candidate = quat_normalize(np.asarray(candidate_wxyz, dtype=np.float32))
    if float(np.dot(reference, candidate)) < 0.0:
        candidate = -candidate
    return quat_normalize(candidate)


def quat_nlerp_wxyz(start_wxyz: np.ndarray, end_wxyz: np.ndarray, alpha: float) -> np.ndarray:
    """Blend two quaternions smoothly without introducing sign flips."""

    alpha = float(np.clip(alpha, 0.0, 1.0))
    start = quat_normalize(np.asarray(start_wxyz, dtype=np.float32))
    end = align_quat_hemisphere(start, np.asarray(end_wxyz, dtype=np.float32))
    blended = (1.0 - alpha) * start + alpha * end
    return quat_normalize(blended.astype(np.float32))


def apply_local_axis_rotation_wxyz(
    quat_wxyz: np.ndarray,
    axis: str,
    direction: float,
    delta_rad: float,
) -> np.ndarray:
    current = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
    delta = R.from_euler(axis, float(direction) * float(delta_rad))
    rotated = (delta * current).as_quat()
    candidate = np.array([rotated[3], rotated[0], rotated[1], rotated[2]], dtype=np.float32)
    return align_quat_hemisphere(quat_wxyz, candidate)


def compute_locked_ee_body_quats_for_box_goal(
    env: RLEnv,
    desired_box_quat_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    desired_box_quat_w = quat_normalize(desired_box_quat_w)

    primary_box_pose_w = env.get_primary_box_pose_world()
    current_box_quat_w = quat_normalize(primary_box_pose_w[3:7])
    left_pose_w, right_pose_w = env.get_current_ee_poses_world()
    current_left_quat_w = quat_normalize(left_pose_w[3:7])
    current_right_quat_w = quat_normalize(right_pose_w[3:7])

    left_rel_to_box = quat_multiply(quat_inverse(current_box_quat_w), current_left_quat_w)
    right_rel_to_box = quat_multiply(quat_inverse(current_box_quat_w), current_right_quat_w)

    desired_left_quat_w = quat_multiply(desired_box_quat_w, left_rel_to_box)
    desired_right_quat_w = quat_multiply(desired_box_quat_w, right_rel_to_box)

    root_quat_w = env.robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float32)
    root_quat_inv = quat_inverse(root_quat_w)
    desired_left_quat_b = quat_multiply(root_quat_inv, desired_left_quat_w)
    desired_right_quat_b = quat_multiply(root_quat_inv, desired_right_quat_w)
    return quat_normalize(desired_left_quat_b), quat_normalize(desired_right_quat_b)


def compute_stacked_primary_root_target(
    target_box_pose_world: np.ndarray,
    desired_primary_quat_wxyz: np.ndarray,
    *,
    fit_inset_z: float = 0.0,
) -> np.ndarray:
    """Compute the natural mesh-based stacked root pose."""

    target_box_pose_world = np.asarray(target_box_pose_world, dtype=np.float32)
    desired_primary_quat_wxyz = quat_normalize(np.asarray(desired_primary_quat_wxyz, dtype=np.float32))

    target_rot = quat_wxyz_to_rotmat(quat_normalize(target_box_pose_world[3:7]))
    primary_rot = quat_wxyz_to_rotmat(desired_primary_quat_wxyz)

    target_world_corners = (target_rot @ TARGET_CRATE_XY_LOCAL_CORNERS.T).T
    primary_world_corners = (primary_rot @ CRATE_XY_LOCAL_CORNERS.T).T

    target_top_offset_z = float(np.max(target_world_corners[:, 2]))
    primary_bottom_offset_z = float(np.min(primary_world_corners[:, 2]))

    stacked_root = np.array(
        [
            float(target_box_pose_world[0]),
            float(target_box_pose_world[1]),
            float(target_box_pose_world[2] + target_top_offset_z - primary_bottom_offset_z - float(fit_inset_z)),
        ],
        dtype=np.float32,
    )
    return stacked_root


@dataclass
class ControllerConfig:
    elevator_min: float
    elevator_max: float
    xy_gain: float
    z_gain: float
    xy_step_limit: float
    z_step_limit: float
    elevator_z_fraction: float
    arm_z_fraction: float
    elevator_z_sign: float
    descent_slowdown_radius: float
    success_xy_tol: float
    success_z_tol: float
    success_hold_steps: int
    coupled_carry_squeeze_dist: float
    coupled_carry_lift_dist: float


@dataclass
class PoseEstimate:
    pose_world: np.ndarray
    confidence: float
    visible: bool
    label: str
    source: str = "vision"


@dataclass
class MaskSelection:
    """Holds the latest per-frame masks returned by the SAM3 bridge."""

    primary_mask: np.ndarray | None = None
    target_mask: np.ndarray | None = None
    primary_crop_box: CropBox | None = None
    target_crop_box: CropBox | None = None
    primary_score: float = 0.0
    target_score: float = 0.0
    source: str = "none"


@dataclass
class RGBModalities:
    """RGB features plus the exact crop images that produced them."""

    embedding: np.ndarray
    primary_crop_rgb: np.ndarray
    target_crop_rgb: np.ndarray
    primary_crop_box: CropBox | None
    target_crop_box: CropBox | None


@dataclass
class PointCloudModalities:
    """Point cloud tensors stored both separately and concatenated for convenience."""

    concatenated: np.ndarray
    primary_sampled: np.ndarray
    target_sampled: np.ndarray


STACK_STAGE_TRANSPORT = 0
STACK_STAGE_DESCEND = 1
STACK_STAGE_RELEASE = 2
STACK_STAGE_RETREAT = 3

STACK_STAGE_NAMES = {
    STACK_STAGE_TRANSPORT: "transport_to_pre_stack",
    STACK_STAGE_DESCEND: "descend_to_stack",
    STACK_STAGE_RELEASE: "decouple_and_settle",
    STACK_STAGE_RETREAT: "retreat_arms",
}


def make_retreat_action_target(
    elevator: float,
    left_arm_joint_target: np.ndarray,
    right_arm_joint_target: np.ndarray,
) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray([float(elevator)], dtype=np.float32),
            np.asarray(left_arm_joint_target, dtype=np.float32),
            np.asarray(right_arm_joint_target, dtype=np.float32),
        ],
        axis=0,
    ).astype(np.float32)


def get_head_camera_intrinsics(env: RLEnv) -> np.ndarray:
    intrinsic_matrices = getattr(env.head_camera.data, "intrinsic_matrices", None)
    if intrinsic_matrices is not None:
        return intrinsic_matrices[0].detach().cpu().numpy().astype(np.float32)

    width = float(env.cfg.head_camera.width)
    height = float(env.cfg.head_camera.height)
    focal_length = float(env.cfg.head_camera.spawn.focal_length)
    horizontal_aperture = float(env.cfg.head_camera.spawn.horizontal_aperture)
    vertical_aperture = horizontal_aperture * height / width
    fx = width * focal_length / horizontal_aperture
    fy = height * focal_length / vertical_aperture
    cx = width * 0.5
    cy = height * 0.5
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def get_head_camera_pose_world(env: RLEnv) -> np.ndarray:
    pos_w = getattr(env.head_camera.data, "pos_w", None)
    quat_w = getattr(env.head_camera.data, "quat_w_ros", None)
    if quat_w is None:
        quat_w = getattr(env.head_camera.data, "quat_w_world", None)
    if pos_w is None or quat_w is None:
        return np.zeros(7, dtype=np.float32)
    position = pos_w[0].detach().cpu().numpy().astype(np.float32)
    quaternion = quat_w[0].detach().cpu().numpy().astype(np.float32)
    return np.concatenate([position, quaternion], axis=0).astype(np.float32)


def project_world_point_to_image(point_world: np.ndarray, camera_pose_world: np.ndarray, intrinsics: np.ndarray) -> np.ndarray | None:
    camera_pos = camera_pose_world[:3]
    camera_quat = quat_normalize(camera_pose_world[3:7])
    rot_w_from_c = quat_wxyz_to_rotmat(camera_quat)
    point_cam = rot_w_from_c.T @ (point_world.astype(np.float32) - camera_pos.astype(np.float32))
    if float(point_cam[2]) <= 1e-6:
        return None
    pixel_h = intrinsics @ point_cam
    return np.array([pixel_h[0] / pixel_h[2], pixel_h[1] / pixel_h[2]], dtype=np.float32)


def quat_wxyz_to_matrix(quat_wxyz: np.ndarray) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = quat_wxyz_to_rotmat(quat_normalize(quat_wxyz))
    return matrix


def pose_world_to_matrix(pose_world: np.ndarray) -> np.ndarray:
    matrix = quat_wxyz_to_matrix(pose_world[3:7])
    matrix[:3, 3] = pose_world[:3].astype(np.float32)
    return matrix


def matrix_to_pose_world(matrix: np.ndarray) -> np.ndarray:
    quat_xyzw = R.from_matrix(matrix[:3, :3]).as_quat().astype(np.float32)
    quat_wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=np.float32)
    return np.concatenate([matrix[:3, 3].astype(np.float32), quat_wxyz], axis=0)


def root_pose_to_center_pose_world(pose_world: np.ndarray, local_center: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose_world, dtype=np.float32).copy()
    rotation = quat_wxyz_to_rotmat(quat_normalize(pose[3:7]))
    pose[:3] = pose[:3] + rotation @ np.asarray(local_center, dtype=np.float32)
    return pose


def center_pose_to_root_pose_world(pose_world: np.ndarray, local_center: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose_world, dtype=np.float32).copy()
    rotation = quat_wxyz_to_rotmat(quat_normalize(pose[3:7]))
    pose[:3] = pose[:3] - rotation @ np.asarray(local_center, dtype=np.float32)
    return pose


def build_bootstrap_mask(
    pose_world: np.ndarray,
    camera_pose_world: np.ndarray,
    intrinsics: np.ndarray,
    image_shape: tuple[int, int],
    *,
    local_corners: np.ndarray,
    margin_px: int,
) -> np.ndarray:
    mask_image = Image.new("L", (int(image_shape[1]), int(image_shape[0])), 0)
    draw = ImageDraw.Draw(mask_image)
    rotation = quat_wxyz_to_rotmat(quat_normalize(pose_world[3:7]))
    projected: list[tuple[float, float]] = []
    for corner_local in local_corners:
        corner_world = pose_world[:3] + rotation @ corner_local
        corner_px = project_world_point_to_image(corner_world, camera_pose_world, intrinsics)
        if corner_px is None:
            continue
        projected.append((float(corner_px[0]), float(corner_px[1])))
    if projected:
        xs = [p[0] for p in projected]
        ys = [p[1] for p in projected]
        x0 = max(int(np.floor(min(xs))) - int(margin_px), 0)
        y0 = max(int(np.floor(min(ys))) - int(margin_px), 0)
        x1 = min(int(np.ceil(max(xs))) + int(margin_px), int(image_shape[1]) - 1)
        y1 = min(int(np.ceil(max(ys))) + int(margin_px), int(image_shape[0]) - 1)
        if x1 > x0 and y1 > y0:
            draw.rectangle((x0, y0, x1, y1), fill=255)
    return (np.asarray(mask_image, dtype=np.uint8) > 0).astype(np.uint8)


def mask_to_box_xyxy(mask: np.ndarray, *, min_area: int = 1) -> np.ndarray | None:
    mask_bool = np.asarray(mask).astype(bool)
    if int(mask_bool.sum()) < int(min_area):
        return None
    ys, xs = np.nonzero(mask_bool)
    x0 = int(xs.min())
    y0 = int(ys.min())
    x1 = int(xs.max())
    y1 = int(ys.max())
    if x1 <= x0 or y1 <= y0:
        return None
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def build_crop_box_from_pose(
    pose_world: np.ndarray,
    *,
    camera_pose_world: np.ndarray,
    intrinsics: np.ndarray,
    image_shape: tuple[int, int],
    local_corners: np.ndarray,
    margin_px: int,
) -> CropBox | None:
    mask = build_bootstrap_mask(
        pose_world.astype(np.float32),
        camera_pose_world,
        intrinsics,
        image_shape=image_shape,
        local_corners=local_corners,
        margin_px=margin_px,
    )
    box_xyxy = mask_to_box_xyxy(mask, min_area=1)
    if box_xyxy is None:
        return None
    return CropBox(
        x0=int(box_xyxy[0]),
        y0=int(box_xyxy[1]),
        x1=int(box_xyxy[2]),
        y1=int(box_xyxy[3]),
    )


def crop_box_to_mask(crop_box: CropBox | None, *, image_shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(image_shape, dtype=np.uint8)
    if crop_box is None:
        return mask
    height, width = image_shape
    x0 = int(np.clip(crop_box.x0, 0, max(width - 1, 0)))
    y0 = int(np.clip(crop_box.y0, 0, max(height - 1, 0)))
    x1 = int(np.clip(crop_box.x1, x0 + 1, width))
    y1 = int(np.clip(crop_box.y1, y0 + 1, height))
    mask[y0:y1, x0:x1] = 1
    return mask


def expand_crop_box(
    crop_box: CropBox | None,
    *,
    image_shape: tuple[int, int],
    left: int = 0,
    top: int = 0,
    right: int = 0,
    bottom: int = 0,
) -> CropBox | None:
    if crop_box is None:
        return None
    height, width = image_shape
    x0 = int(np.clip(crop_box.x0 - max(int(left), 0), 0, max(width - 1, 0)))
    y0 = int(np.clip(crop_box.y0 - max(int(top), 0), 0, max(height - 1, 0)))
    x1 = int(np.clip(crop_box.x1 + max(int(right), 0), x0 + 1, width))
    y1 = int(np.clip(crop_box.y1 + max(int(bottom), 0), y0 + 1, height))
    return CropBox(x0=x0, y0=y0, x1=x1, y1=y1)


def build_mask_crop_box(
    mask: np.ndarray | None,
    *,
    image_shape: tuple[int, int],
    margin_px: int,
    left: int = 0,
    top: int = 0,
    right: int = 0,
    bottom: int = 0,
) -> CropBox | None:
    """Convert a binary mask into a tight crop box with optional padding."""

    if mask is None:
        return None
    box_xyxy = mask_to_box_xyxy(np.asarray(mask).astype(np.uint8), min_area=1)
    if box_xyxy is None:
        return None
    crop_box = CropBox(
        x0=int(box_xyxy[0]),
        y0=int(box_xyxy[1]),
        x1=int(box_xyxy[2]) + 1,
        y1=int(box_xyxy[3]) + 1,
    )
    return expand_crop_box(
        crop_box,
        image_shape=image_shape,
        left=int(margin_px) + int(left),
        right=int(margin_px) + int(right),
        top=int(margin_px) + int(top),
        bottom=int(margin_px) + int(bottom),
    )


def extract_rgb_crop(
    image: np.ndarray,
    crop_box: CropBox | None,
    *,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Extract a crop and optionally zero the background outside the mask.

    The masked version is what gets sent into DINOv2, so the encoder sees the
    segmented object instead of the larger heuristic rectangular ROI.
    """

    if crop_box is None:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    image_h, image_w = image.shape[:2]
    x0 = int(np.clip(crop_box.x0, 0, max(image_w - 1, 0)))
    y0 = int(np.clip(crop_box.y0, 0, max(image_h - 1, 0)))
    x1 = int(np.clip(crop_box.x1, x0 + 1, image_w))
    y1 = int(np.clip(crop_box.y1, y0 + 1, image_h))
    crop = np.asarray(image[y0:y1, x0:x1], dtype=np.uint8).copy()
    if crop.size == 0:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    if mask is not None:
        crop_mask = np.asarray(mask[y0:y1, x0:x1]).astype(bool)
        if crop_mask.shape[:2] == crop.shape[:2]:
            crop[~crop_mask] = 0
    return crop


def build_primary_crop_box_from_grasps(
    *,
    left_grasp_center_world: np.ndarray | None,
    right_grasp_center_world: np.ndarray | None,
    camera_pose_world: np.ndarray,
    intrinsics: np.ndarray,
    image_shape: tuple[int, int],
    margin_px: int,
    side_extra_margin_px: int,
    top_extra_margin_px: int,
    bottom_extra_margin_px: int,
) -> CropBox | None:
    if left_grasp_center_world is None or right_grasp_center_world is None:
        return None
    left_px = project_world_point_to_image(left_grasp_center_world, camera_pose_world, intrinsics)
    right_px = project_world_point_to_image(right_grasp_center_world, camera_pose_world, intrinsics)
    if left_px is None or right_px is None:
        return None

    cx = 0.5 * float(left_px[0] + right_px[0])
    cy = 0.5 * float(left_px[1] + right_px[1])
    span = max(abs(float(left_px[0] - right_px[0])), abs(float(left_px[1] - right_px[1])), 16.0)
    half_width = 0.62 * span + float(margin_px) + float(max(side_extra_margin_px, 0))
    top = cy - 0.20 * span - float(margin_px) - float(max(top_extra_margin_px, 0))
    bottom = cy + 0.62 * span + float(margin_px) + float(max(bottom_extra_margin_px, 0))

    height, width = image_shape
    x0 = int(np.clip(np.floor(cx - half_width), 0, max(width - 1, 0)))
    x1 = int(np.clip(np.ceil(cx + half_width), x0 + 1, width))
    y0 = int(np.clip(np.floor(top), 0, max(height - 1, 0)))
    y1 = int(np.clip(np.ceil(bottom), y0 + 1, height))
    return CropBox(x0=x0, y0=y0, x1=x1, y1=y1)


def maybe_build_dinov2_embedder(args: argparse.Namespace) -> DinoV2BoxEmbedder | None:
    if str(args.rgb_embed_backend) == "none":
        return None
    device = str(args.dinov2_device).strip() or None
    return DinoV2BoxEmbedder(
        model_name=str(args.dinov2_model),
        device=device,
        crop_size=int(args.dinov2_crop_size),
    )


def build_rgb_embedding(
    *,
    head_rgb: np.ndarray,
    primary_pose_world: np.ndarray,
    target_pose_world: np.ndarray,
    camera_pose_world: np.ndarray,
    intrinsics: np.ndarray,
    primary_left_grasp_center_world: np.ndarray | None,
    primary_right_grasp_center_world: np.ndarray | None,
    primary_local_corners: np.ndarray,
    target_local_corners: np.ndarray,
    margin_px: int,
    primary_extra_margin_px: int,
    primary_extra_top_margin_px: int,
    primary_extra_bottom_margin_px: int,
    primary_mask: np.ndarray | None,
    target_mask: np.ndarray | None,
    embedder: DinoV2BoxEmbedder | None,
) -> RGBModalities:
    # Prefer tight SAM3-derived boxes. If the mask bridge is unavailable we fall
    # back to the older grasp/pose heuristic boxes so collection still runs.
    image_shape = head_rgb.shape[:2]
    primary_crop = build_mask_crop_box(
        primary_mask,
        image_shape=image_shape,
        margin_px=margin_px,
        left=max(int(primary_extra_margin_px), 0),
        right=max(int(primary_extra_margin_px), 0),
        top=max(int(primary_extra_top_margin_px), 0),
        bottom=max(int(primary_extra_bottom_margin_px), 0),
    )
    if primary_crop is None:
        primary_crop = build_primary_crop_box_from_grasps(
            left_grasp_center_world=primary_left_grasp_center_world,
            right_grasp_center_world=primary_right_grasp_center_world,
            camera_pose_world=camera_pose_world,
            intrinsics=intrinsics,
            image_shape=image_shape,
            margin_px=margin_px,
            side_extra_margin_px=primary_extra_margin_px,
            top_extra_margin_px=primary_extra_top_margin_px,
            bottom_extra_margin_px=max(int(primary_extra_bottom_margin_px), 0),
        )
    if primary_crop is None:
        primary_crop = build_crop_box_from_pose(
            primary_pose_world,
            camera_pose_world=camera_pose_world,
            intrinsics=intrinsics,
            image_shape=image_shape,
            local_corners=primary_local_corners,
            margin_px=margin_px,
        )
        primary_crop = expand_crop_box(
            primary_crop,
            image_shape=image_shape,
            left=max(int(primary_extra_margin_px), 0),
            right=max(int(primary_extra_margin_px), 0),
            top=max(int(primary_extra_top_margin_px), 0),
            bottom=max(int(primary_extra_bottom_margin_px), 0),
        )
    target_crop = build_mask_crop_box(
        target_mask,
        image_shape=image_shape,
        margin_px=margin_px,
    )
    if target_crop is None:
        target_crop = build_crop_box_from_pose(
            target_pose_world,
            camera_pose_world=camera_pose_world,
            intrinsics=intrinsics,
            image_shape=image_shape,
            local_corners=target_local_corners,
            margin_px=margin_px,
        )

    primary_crop_rgb = extract_rgb_crop(head_rgb, primary_crop, mask=primary_mask)
    target_crop_rgb = extract_rgb_crop(head_rgb, target_crop, mask=target_mask)
    embeddings = (
        embedder.encode_images([head_rgb, primary_crop_rgb, target_crop_rgb])
        if embedder is not None
        else np.zeros((0, 0), dtype=np.float32)
    )
    return RGBModalities(
        embedding=embeddings.reshape(-1).astype(np.float32),
        primary_crop_rgb=primary_crop_rgb,
        target_crop_rgb=target_crop_rgb,
        primary_crop_box=primary_crop,
        target_crop_box=target_crop,
    )


def _sample_points_fixed(points_world: np.ndarray, *, count: int, role_value: float) -> np.ndarray:
    sampled = np.zeros((max(int(count), 0), 4), dtype=np.float32)
    if sampled.shape[0] == 0 or points_world.size == 0:
        sampled[:, 3] = float(role_value)
        return sampled
    points_world = np.asarray(points_world, dtype=np.float32)
    if points_world.shape[0] >= sampled.shape[0]:
        idx = np.linspace(0, points_world.shape[0] - 1, num=sampled.shape[0], dtype=np.int64)
        sampled[:, :3] = points_world[idx]
    else:
        sampled[: points_world.shape[0], :3] = points_world
        sampled[points_world.shape[0] :, :3] = points_world[-1]
    sampled[:, 3] = float(role_value)
    return sampled


def build_pointcloud_observation(
    *,
    head_depth: np.ndarray,
    primary_pose_world: np.ndarray,
    target_pose_world: np.ndarray,
    camera_pose_world: np.ndarray,
    intrinsics: np.ndarray,
    primary_left_grasp_center_world: np.ndarray | None,
    primary_right_grasp_center_world: np.ndarray | None,
    primary_local_corners: np.ndarray,
    target_local_corners: np.ndarray,
    margin_px: int,
    primary_extra_margin_px: int,
    primary_extra_top_margin_px: int,
    primary_extra_bottom_margin_px: int,
    points_per_box: int,
    primary_mask: np.ndarray | None,
    target_mask: np.ndarray | None,
) -> PointCloudModalities:
    image_shape = head_depth.shape[:2]
    primary_mask_used = np.asarray(primary_mask).astype(np.uint8) if primary_mask is not None else None
    if primary_mask_used is None:
        primary_crop = build_primary_crop_box_from_grasps(
            left_grasp_center_world=primary_left_grasp_center_world,
            right_grasp_center_world=primary_right_grasp_center_world,
            camera_pose_world=camera_pose_world,
            intrinsics=intrinsics,
            image_shape=image_shape,
            margin_px=margin_px,
            side_extra_margin_px=primary_extra_margin_px,
            top_extra_margin_px=primary_extra_top_margin_px,
            bottom_extra_margin_px=max(int(primary_extra_bottom_margin_px), 0),
        )
    else:
        primary_crop = None
    if primary_crop is None and primary_mask_used is None:
        primary_crop = build_crop_box_from_pose(
            primary_pose_world,
            camera_pose_world=camera_pose_world,
            intrinsics=intrinsics,
            image_shape=image_shape,
            local_corners=primary_local_corners,
            margin_px=margin_px,
        )
        primary_crop = expand_crop_box(
            primary_crop,
            image_shape=image_shape,
            left=max(int(primary_extra_margin_px), 0),
            right=max(int(primary_extra_margin_px), 0),
            top=max(int(primary_extra_top_margin_px), 0),
            bottom=max(int(primary_extra_bottom_margin_px), 0),
        )
    target_mask_used = np.asarray(target_mask).astype(np.uint8) if target_mask is not None else None
    if target_mask_used is None:
        target_crop = build_crop_box_from_pose(
            target_pose_world,
            camera_pose_world=camera_pose_world,
            intrinsics=intrinsics,
            image_shape=image_shape,
            local_corners=target_local_corners,
            margin_px=margin_px,
        )
    else:
        target_crop = None
    primary_mask_used = primary_mask_used if primary_mask_used is not None else crop_box_to_mask(primary_crop, image_shape=image_shape)
    target_mask_used = target_mask_used if target_mask_used is not None else crop_box_to_mask(target_crop, image_shape=image_shape)
    primary_points = backproject_mask_to_world_points(head_depth, primary_mask_used, camera_pose_world, intrinsics)
    target_points = backproject_mask_to_world_points(head_depth, target_mask_used, camera_pose_world, intrinsics)
    primary_sampled = _sample_points_fixed(primary_points, count=points_per_box, role_value=1.0)
    target_sampled = _sample_points_fixed(target_points, count=points_per_box, role_value=0.0)
    return PointCloudModalities(
        concatenated=np.concatenate([primary_sampled, target_sampled], axis=0).reshape(-1).astype(np.float32),
        primary_sampled=primary_sampled.astype(np.float32),
        target_sampled=target_sampled.astype(np.float32),
    )


def backproject_mask_to_world_points(
    depth_image: np.ndarray,
    mask: np.ndarray,
    camera_pose_world: np.ndarray,
    intrinsics: np.ndarray,
) -> np.ndarray:
    depth = np.asarray(depth_image, dtype=np.float32)
    mask_bool = np.asarray(mask).astype(bool)
    valid = mask_bool & np.isfinite(depth) & (depth > 1e-4)
    if not bool(valid.any()):
        return np.zeros((0, 3), dtype=np.float32)

    ys, xs = np.nonzero(valid)
    z = depth[ys, xs]
    fx = float(intrinsics[0, 0])
    fy = float(intrinsics[1, 1])
    cx = float(intrinsics[0, 2])
    cy = float(intrinsics[1, 2])
    x_cam = (xs.astype(np.float32) - cx) * z / max(fx, 1e-6)
    y_cam = (ys.astype(np.float32) - cy) * z / max(fy, 1e-6)
    points_cam = np.stack([x_cam, y_cam, z], axis=1).astype(np.float32)

    rot_w_from_c = quat_wxyz_to_rotmat(camera_pose_world[3:7])
    cam_pos_w = camera_pose_world[:3].astype(np.float32)
    return (points_cam @ rot_w_from_c.T + cam_pos_w[None, :]).astype(np.float32)


def alpha_blend_binary_mask(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    color_rgb: tuple[int, int, int],
    alpha: float,
) -> np.ndarray:
    output = np.asarray(image, dtype=np.float32).copy()
    mask_bool = np.asarray(mask).astype(bool)
    if not bool(mask_bool.any()):
        return np.asarray(image, dtype=np.uint8)
    color = np.asarray(color_rgb, dtype=np.float32)
    output[mask_bool] = (1.0 - float(alpha)) * output[mask_bool] + float(alpha) * color
    return np.clip(output, 0.0, 255.0).astype(np.uint8)


def render_pose_overlay(
    image: np.ndarray,
    *,
    camera_pose_world: np.ndarray,
    intrinsics: np.ndarray,
    primary_local_center: np.ndarray,
    primary_local_corners: np.ndarray,
    target_local_center: np.ndarray,
    target_local_corners: np.ndarray,
    primary_estimate: PoseEstimate,
    target_estimate: PoseEstimate,
    backend_name: str,
    primary_crop_box: CropBox | None = None,
    target_crop_box: CropBox | None = None,
    primary_mask: np.ndarray | None = None,
    target_mask: np.ndarray | None = None,
) -> np.ndarray:
    blended = image.copy()

    primary_mask_overlay = primary_mask
    if primary_mask_overlay is None and primary_estimate.confidence > 0.0:
        primary_mask_overlay = build_bootstrap_mask(
            primary_estimate.pose_world,
            camera_pose_world,
            intrinsics,
            image.shape[:2],
            local_corners=primary_local_corners,
            margin_px=8,
        )
    if primary_mask_overlay is not None:
        blended = alpha_blend_binary_mask(
            blended,
            primary_mask_overlay,
            color_rgb=(255, 64, 64),
            alpha=0.32,
        )

    target_mask_overlay = target_mask
    if target_mask_overlay is None and target_estimate.confidence > 0.0:
        target_mask_overlay = build_bootstrap_mask(
            target_estimate.pose_world,
            camera_pose_world,
            intrinsics,
            image.shape[:2],
            local_corners=target_local_corners,
            margin_px=8,
        )
    if target_mask_overlay is not None:
        blended = alpha_blend_binary_mask(
            blended,
            target_mask_overlay,
            color_rgb=(64, 255, 128),
            alpha=0.28,
        )

    canvas = Image.fromarray(blended)
    draw = ImageDraw.Draw(canvas)

    def _draw_crop_box(crop_box: CropBox | None, color_rgb: tuple[int, int, int], label: str):
        if crop_box is None:
            return
        x0 = float(crop_box.x0)
        y0 = float(crop_box.y0)
        x1 = float(crop_box.x1)
        y1 = float(crop_box.y1)
        draw.rectangle((x0, y0, x1, y1), outline=color_rgb, width=3)
        draw.text((x0 + 4, max(0.0, y0 - 18)), label, fill=color_rgb)

    def _draw_pose_marker(
        pose_world: np.ndarray,
        *,
        label: str,
        color_rgb: tuple[int, int, int],
        local_center: np.ndarray,
    ) -> None:
        center_pose_world = root_pose_to_center_pose_world(pose_world, local_center)
        center_px = project_world_point_to_image(center_pose_world[:3], camera_pose_world, intrinsics)
        if center_px is None:
            return
        cx = float(center_px[0])
        cy = float(center_px[1])
        r = 5.0
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color_rgb, outline=(255, 255, 255), width=1)
        draw.text((cx + 8.0, max(0.0, cy - 18.0)), label, fill=color_rgb)

    def _paste_crop_preview(
        crop_box: CropBox | None,
        *,
        panel_top: int,
        color_rgb: tuple[int, int, int],
        label: str,
    ) -> None:
        if crop_box is None:
            return
        image_h, image_w = image.shape[:2]
        x0 = int(np.clip(crop_box.x0, 0, max(image_w - 1, 0)))
        y0 = int(np.clip(crop_box.y0, 0, max(image_h - 1, 0)))
        x1 = int(np.clip(crop_box.x1, x0 + 1, image_w))
        y1 = int(np.clip(crop_box.y1, y0 + 1, image_h))
        crop = image[y0:y1, x0:x1]
        if crop.size == 0:
            return
        preview_size = 112
        panel_margin = 16
        panel_left = max(canvas.width - preview_size - panel_margin, 0)
        preview = Image.fromarray(crop).resize((preview_size, preview_size), Image.BILINEAR)
        canvas.paste(preview, (panel_left, panel_top))
        draw.rectangle(
            (panel_left - 2, panel_top - 20, panel_left + preview_size + 2, panel_top + preview_size + 2),
            outline=color_rgb,
            width=3,
        )
        draw.text((panel_left, max(panel_top - 18, 0)), label, fill=color_rgb)

    if primary_estimate.confidence > 0.0:
        _draw_pose_marker(
            primary_estimate.pose_world,
            label=f"primary mask {primary_estimate.confidence:.2f}",
            color_rgb=(255, 96, 96),
            local_center=primary_local_center,
        )
    if target_estimate.confidence > 0.0:
        _draw_pose_marker(
            target_estimate.pose_world,
            label=f"target mask {target_estimate.confidence:.2f}",
            color_rgb=(96, 255, 160),
            local_center=target_local_center,
        )

    _draw_crop_box(primary_crop_box, (255, 215, 0), "primary dino crop")
    _draw_crop_box(target_crop_box, (0, 255, 255), "target dino crop")
    _paste_crop_preview(target_crop_box, panel_top=48, color_rgb=(0, 255, 255), label="target crop")
    _paste_crop_preview(primary_crop_box, panel_top=188, color_rgb=(255, 215, 0), label="primary crop")
    draw.text((16, 16), f"Perception: {backend_name} | live primary/target masks", fill=(255, 255, 255))
    return np.asarray(canvas, dtype=np.uint8)


class RecognitionOverlayUI:
    def __init__(self, *, enabled: bool):
        self.enabled = enabled
        self.window = None
        self._ui = None
        self.provider = None
        self.status_label = None
        if not self.enabled:
            return
        try:
            import omni.ui as ui
        except ImportError:
            self.enabled = False
            return
        self._ui = ui
        self._build_window()

    def _set_image(self, image: np.ndarray):
        rgba = np.ascontiguousarray(image)
        if rgba.ndim == 2:
            rgba = np.repeat(rgba[..., None], 3, axis=-1)
        alpha = np.full((rgba.shape[0], rgba.shape[1], 1), 255, dtype=np.uint8)
        rgba = np.ascontiguousarray(np.concatenate([rgba, alpha], axis=-1))
        self.provider.set_bytes_data(rgba.flatten().data, [rgba.shape[1], rgba.shape[0]])

    def _build_window(self):
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        self.provider = self._ui.ByteImageProvider()
        self._set_image(blank)
        self.window = self._ui.Window("Diffusion Perception", width=900, height=720)
        with self.window.frame:
            with self._ui.VStack(spacing=6):
                self._ui.Label("Head Camera Recognition Overlay", height=24)
                self.status_label = self._ui.Label("Perception idle", height=20)
                with self._ui.Frame(width=860, height=620):
                    self._ui.ImageWithProvider(self.provider)

    def update(self, image: np.ndarray, status_text: str):
        if not self.enabled:
            return
        self._set_image(image)
        if self.status_label is not None:
            self.status_label.text = status_text


class PerceptionPipeline:
    def __init__(self, env: RLEnv, args: argparse.Namespace):
        self.env = env
        self.requested_backend = str(args.perception_backend)
        self.rgb_embed_backend = str(args.rgb_embed_backend)
        self.rgb_crop_margin = int(args.rgb_crop_margin)
        self.primary_crop_extra_margin = int(args.primary_crop_extra_margin)
        self.primary_crop_extra_top_margin = int(args.primary_crop_extra_top_margin)
        self.primary_crop_extra_bottom_margin = int(args.primary_crop_extra_bottom_margin)
        self.pos_noise_std = float(args.perception_pos_noise_std)
        self.yaw_noise_deg = float(args.perception_yaw_noise_deg)
        self.target_latch_confidence = float(args.target_latch_confidence)
        self.rng = np.random.default_rng(int(args.seed) + 17)
        self.primary_local_center = CRATE_XY_LOCAL_CENTER.copy()
        self.primary_local_corners = CRATE_XY_LOCAL_CORNERS.copy()
        self.target_local_center = TARGET_CRATE_XY_LOCAL_CENTER.copy()
        self.target_local_corners = TARGET_CRATE_XY_LOCAL_CORNERS.copy()
        self.mask_visualization_backend = str(args.mask_visualization_backend)
        self.mask_text_prompt = str(args.mask_text_prompt)
        self.mask_primary_max_dist = float(args.mask_primary_max_dist)
        self.mask_table_z_min = float(args.mask_table_z_min)
        self.mask_table_z_max = float(args.mask_table_z_max)
        self.mask_client = (
            MaskRPCClient(
                host=str(args.mask_server_host),
                port=int(args.mask_server_port),
                timeout_sec=float(args.mask_server_timeout_sec),
            )
            if self.mask_visualization_backend == "sam3_socket"
            else None
        )
        self._last_mask_status = "mask=off"
        self.latest_masks = MaskSelection()
        self.latched_target_estimate: PoseEstimate | None = None
        self.latched_primary_estimate: PoseEstimate | None = None
        self.active_backend = self._resolve_backend()
        self.ui = RecognitionOverlayUI(
            enabled=(not bool(args.disable_perception_ui)) and (not bool(getattr(args, "headless", False)))
        )
        print(
            f"[Perception] requested={self.requested_backend} | active={self.active_backend} "
            f"| rgb_embed_backend={self.rgb_embed_backend} | mask_viz={self.mask_visualization_backend}"
        )

    def _resolve_backend(self) -> str:
        if self.requested_backend in {"none", "task_context"}:
            return self.requested_backend
        if self.requested_backend == "sim_proxy":
            print("[Perception] WARNING: sim_proxy uses simulator truth and is not real-world clean.")
            return "sim_proxy"
        raise ValueError(f"Unsupported perception backend '{self.requested_backend}'.")

    def reset(self):
        self.latched_target_estimate = None
        self.latched_primary_estimate = None
        self._last_mask_status = "mask=idle"
        self.latest_masks = MaskSelection(source="idle")

    @property
    def needs_head_depth(self) -> bool:
        # SAM3 needs depth to decide which segmented box is the in-hand primary
        # object and which one is the table target.
        return self.mask_visualization_backend == "sam3_socket"

    def _request_remote_masks(
        self,
        *,
        head_rgb_np: np.ndarray,
        head_depth_np: np.ndarray,
        camera_pose_world: np.ndarray,
        intrinsics: np.ndarray,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        if self.mask_client is None:
            self._last_mask_status = "mask=off"
            self.latest_masks = MaskSelection(source="off")
            return None, None

        left_grasp_center_w, right_grasp_center_w = self.env.get_current_grasp_centers_world()
        gripper_center_world = (
            0.5 * (left_grasp_center_w.astype(np.float32) + right_grasp_center_w.astype(np.float32))
        ).astype(np.float32)
        response = self.mask_client.infer(
            image_rgb=head_rgb_np,
            depth_map=head_depth_np,
            camera_pose_world=camera_pose_world.astype(np.float32),
            intrinsics=intrinsics.astype(np.float32),
            gripper_center_world=gripper_center_world,
            text_prompt=self.mask_text_prompt,
            primary_max_dist=self.mask_primary_max_dist,
            table_z_min=self.mask_table_z_min,
            table_z_max=self.mask_table_z_max,
        )
        if not bool(response.get("ok", False)):
            self._last_mask_status = f"mask=offline ({response.get('error', 'unknown')})"
            self.latest_masks = MaskSelection(source="offline")
            return None, None

        primary_mask = response.get("primary_mask")
        target_mask = response.get("target_mask")
        primary_score = float(response.get("primary_score", 0.0))
        target_score = float(response.get("target_score", 0.0))
        num_candidates = int(response.get("num_candidates", 0))
        primary_crop_box = build_mask_crop_box(
            primary_mask,
            image_shape=head_rgb_np.shape[:2],
            margin_px=self.rgb_crop_margin,
            left=max(self.primary_crop_extra_margin, 0),
            right=max(self.primary_crop_extra_margin, 0),
            top=max(self.primary_crop_extra_top_margin, 0),
            bottom=max(self.primary_crop_extra_bottom_margin, 0),
        )
        target_crop_box = build_mask_crop_box(
            target_mask,
            image_shape=head_rgb_np.shape[:2],
            margin_px=self.rgb_crop_margin,
        )
        self.latest_masks = MaskSelection(
            primary_mask=None if primary_mask is None else np.asarray(primary_mask, dtype=np.uint8),
            target_mask=None if target_mask is None else np.asarray(target_mask, dtype=np.uint8),
            primary_crop_box=primary_crop_box,
            target_crop_box=target_crop_box,
            primary_score=primary_score,
            target_score=target_score,
            source="sam3_socket",
        )
        self._last_mask_status = (
            f"mask=sam3 candidates={num_candidates} "
            f"p={primary_score:.2f} t={target_score:.2f}"
        )
        return primary_mask, target_mask

    def _primary_grasp_context_estimate(self, box_quat_wxyz: np.ndarray | None = None) -> PoseEstimate:
        left_center_w, right_center_w = self.env.get_current_grasp_centers_world()
        box_center_w = 0.5 * (left_center_w.astype(np.float32) + right_center_w.astype(np.float32))
        if box_quat_wxyz is None:
            left_pose_w, _ = self.env.get_current_ee_poses_world()
            box_quat_w = quat_normalize(left_pose_w[3:7].astype(np.float32))
        else:
            box_quat_w = quat_normalize(np.asarray(box_quat_wxyz, dtype=np.float32))
        grasp_pose_world = np.concatenate([box_center_w, box_quat_w], axis=0)
        root_pose_world = center_pose_to_root_pose_world(grasp_pose_world, CRATE_XY_LOCAL_GRASP_REFERENCE)
        return PoseEstimate(
            pose_world=self._apply_proxy_noise(root_pose_world),
            confidence=1.0,
            visible=True,
            label="primary",
            source="grasp_context",
        )

    def _target_task_context_estimate(self, target_box_prior_pose_world: np.ndarray | None) -> PoseEstimate:
        if target_box_prior_pose_world is None:
            if self.latched_target_estimate is not None:
                return PoseEstimate(
                    pose_world=self.latched_target_estimate.pose_world.astype(np.float32).copy(),
                    confidence=float(self.latched_target_estimate.confidence),
                    visible=bool(self.latched_target_estimate.visible),
                    label="target",
                    source="latched_target",
                )
            return PoseEstimate(np.zeros(7, dtype=np.float32), 0.0, False, "target", "task_context_missing")
        return PoseEstimate(
            pose_world=self._apply_proxy_noise(np.asarray(target_box_prior_pose_world, dtype=np.float32).copy()),
            confidence=1.0,
            visible=True,
            label="target",
            source="task_context",
        )


    def _apply_proxy_noise(self, pose_world: np.ndarray) -> np.ndarray:
        pose = pose_world.astype(np.float32).copy()
        if self.pos_noise_std > 0.0:
            pose[:3] += self.rng.normal(0.0, self.pos_noise_std, size=3).astype(np.float32)
        if self.yaw_noise_deg > 0.0:
            yaw_noise = np.deg2rad(self.rng.normal(0.0, self.yaw_noise_deg))
            pose[3:7] = quat_normalize(quat_multiply(yaw_quat_wxyz(yaw_noise), pose[3:7]))
        return pose

    def estimate(
        self,
        *,
        primary_box_pose_world: np.ndarray,
        target_box_pose_world: np.ndarray,
        target_box_prior_pose_world: np.ndarray | None,
        head_rgb: torch.Tensor | None,
        head_depth: torch.Tensor | None,
    ) -> tuple[PoseEstimate, PoseEstimate, np.ndarray, np.ndarray]:
        camera_pose_world = get_head_camera_pose_world(self.env)
        intrinsics = get_head_camera_intrinsics(self.env)
        if head_rgb is not None and head_depth is not None and self.mask_visualization_backend == "sam3_socket":
            head_rgb_np_for_masks = tensor_to_uint8_image(head_rgb)
            head_depth_np_for_masks = np.asarray(head_depth.detach().cpu().numpy(), dtype=np.float32).squeeze()
            self._request_remote_masks(
                head_rgb_np=head_rgb_np_for_masks,
                head_depth_np=head_depth_np_for_masks,
                camera_pose_world=camera_pose_world,
                intrinsics=intrinsics,
            )
        if self.active_backend == "none":
            primary = PoseEstimate(np.zeros(7, dtype=np.float32), 0.0, False, "primary", "none")
            target = PoseEstimate(np.zeros(7, dtype=np.float32), 0.0, False, "target", "none")
            return primary, target, camera_pose_world, intrinsics

        if self.active_backend == "task_context":
            target = self._target_task_context_estimate(target_box_prior_pose_world)
            primary = self._primary_grasp_context_estimate()
        else:
            primary_pose_est = self._apply_proxy_noise(primary_box_pose_world)
            target_pose_est = self._apply_proxy_noise(target_box_pose_world)
            primary = PoseEstimate(primary_pose_est, 1.0, True, "primary", "sim_proxy")
            target = PoseEstimate(target_pose_est, 1.0, True, "target", "sim_proxy")

        if primary.confidence > 0.0:
            self.latched_primary_estimate = PoseEstimate(
                pose_world=primary.pose_world.astype(np.float32).copy(),
                confidence=float(primary.confidence),
                visible=bool(primary.visible),
                label=primary.label,
                source=primary.source,
            )
        elif self.latched_primary_estimate is not None:
            primary = PoseEstimate(
                pose_world=self.latched_primary_estimate.pose_world.astype(np.float32).copy(),
                confidence=float(self.latched_primary_estimate.confidence),
                visible=bool(self.latched_primary_estimate.visible),
                label=primary.label,
                source="latched_primary",
            )

        if target.confidence >= self.target_latch_confidence:
            self.latched_target_estimate = PoseEstimate(
                pose_world=target.pose_world.astype(np.float32).copy(),
                confidence=float(target.confidence),
                visible=bool(target.visible),
                label=target.label,
                source=target.source,
            )
        elif self.latched_target_estimate is not None:
            target = PoseEstimate(
                pose_world=self.latched_target_estimate.pose_world.astype(np.float32).copy(),
                confidence=float(self.latched_target_estimate.confidence),
                visible=bool(self.latched_target_estimate.visible),
                label=target.label,
                source="latched_target",
            )

        if head_rgb is not None and self.ui.enabled:
            head_rgb_np = tensor_to_uint8_image(head_rgb)
            head_depth_np = (
                np.asarray(head_depth.detach().cpu().numpy(), dtype=np.float32).squeeze()
                if head_depth is not None
                else None
            )
            image_shape = head_rgb_np.shape[:2]
            show_dino_crops = self.rgb_embed_backend == "dinov2"
            left_grasp_center_w, right_grasp_center_w = self.env.get_current_grasp_centers_world()
            primary_crop_box = build_primary_crop_box_from_grasps(
                left_grasp_center_world=left_grasp_center_w,
                right_grasp_center_world=right_grasp_center_w,
                camera_pose_world=camera_pose_world,
                intrinsics=intrinsics,
                image_shape=image_shape,
                margin_px=self.rgb_crop_margin,
                side_extra_margin_px=self.primary_crop_extra_margin,
                top_extra_margin_px=self.primary_crop_extra_top_margin,
                bottom_extra_margin_px=self.primary_crop_extra_bottom_margin,
            ) if show_dino_crops and primary.confidence > 0.0 else None
            if primary_crop_box is None and show_dino_crops and primary.confidence > 0.0:
                primary_crop_box = build_crop_box_from_pose(
                    primary.pose_world,
                    camera_pose_world=camera_pose_world,
                    intrinsics=intrinsics,
                    image_shape=image_shape,
                    local_corners=self.primary_local_corners,
                    margin_px=self.rgb_crop_margin,
                )
                primary_crop_box = expand_crop_box(
                    primary_crop_box,
                    image_shape=image_shape,
                    left=max(self.primary_crop_extra_margin, 0),
                    right=max(self.primary_crop_extra_margin, 0),
                    top=max(self.primary_crop_extra_top_margin, 0),
                    bottom=max(self.primary_crop_extra_bottom_margin, 0),
                )
            target_crop_box = build_crop_box_from_pose(
                target.pose_world,
                camera_pose_world=camera_pose_world,
                intrinsics=intrinsics,
                image_shape=image_shape,
                local_corners=self.target_local_corners,
                margin_px=self.rgb_crop_margin,
            ) if show_dino_crops and target.confidence > 0.0 else None
            remote_primary_mask = self.latest_masks.primary_mask
            remote_target_mask = self.latest_masks.target_mask
            overlay = render_pose_overlay(
                head_rgb_np,
                camera_pose_world=camera_pose_world,
                intrinsics=intrinsics,
                primary_local_center=self.primary_local_center,
                primary_local_corners=self.primary_local_corners,
                target_local_center=self.target_local_center,
                target_local_corners=self.target_local_corners,
                primary_estimate=primary,
                target_estimate=target,
                backend_name=self.active_backend,
                primary_crop_box=primary_crop_box,
                target_crop_box=target_crop_box,
                primary_mask=remote_primary_mask,
                target_mask=remote_target_mask,
            )
            self.ui.update(
                overlay,
                status_text=(
                    f"primary={primary.source}:{primary.confidence:.2f} | target={target.source}:{target.confidence:.2f} "
                    f"| backend={self.active_backend} | {self._last_mask_status}"
                ),
            )
        return primary, target, camera_pose_world, intrinsics


class AutoIKSolver:
    def __init__(self, env: RLEnv):
        self.env = env
        self.robot = env.robot
        self.device = env.device
        self._left_arm_joint_ids, _ = self.robot.find_joints(env.cfg.left_arm_joint_names)
        self._right_arm_joint_ids, _ = self.robot.find_joints(env.cfg.right_arm_joint_names)
        self._elevator_joint_ids, _ = self.robot.find_joints(env.cfg.elevator_joint_names)
        soft_limits = self.robot.data.soft_joint_pos_limits[0]
        elevator_limits = soft_limits[self._elevator_joint_ids]
        left_limits = soft_limits[self._left_arm_joint_ids]
        right_limits = soft_limits[self._right_arm_joint_ids]
        self._elevator_lower = elevator_limits[:, 0].detach().cpu().numpy().astype(np.float32)
        self._elevator_upper = elevator_limits[:, 1].detach().cpu().numpy().astype(np.float32)
        self._left_lower = left_limits[:, 0].detach().cpu().numpy().astype(np.float32)
        self._left_upper = left_limits[:, 1].detach().cpu().numpy().astype(np.float32)
        self._right_lower = right_limits[:, 0].detach().cpu().numpy().astype(np.float32)
        self._right_upper = right_limits[:, 1].detach().cpu().numpy().astype(np.float32)
        left_ee_ids, _ = self.robot.find_bodies(env.cfg.left_ee_body_name)
        right_ee_ids, _ = self.robot.find_bodies(env.cfg.right_ee_body_name)
        self._left_ee_body_id = int(left_ee_ids[0])
        self._right_ee_body_id = int(right_ee_ids[0])

        if self.robot.is_fixed_base:
            self._left_jacobi_idx = self._left_ee_body_id - 1
            self._right_jacobi_idx = self._right_ee_body_id - 1
            self._jacobi_joint_offset = 0
        else:
            self._left_jacobi_idx = self._left_ee_body_id
            self._right_jacobi_idx = self._right_ee_body_id
            self._jacobi_joint_offset = 6
        self._left_jac_col_ids = [idx + self._jacobi_joint_offset for idx in self._left_arm_joint_ids]
        self._right_jac_col_ids = [idx + self._jacobi_joint_offset for idx in self._right_arm_joint_ids]

        ik_cfg = DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=False,
            ik_method="dls",
            ik_params={"lambda_val": 0.3},
        )
        self.left_ik = DifferentialIKController(ik_cfg, num_envs=1, device=self.device)
        self.right_ik = DifferentialIKController(ik_cfg, num_envs=1, device=self.device)
        self._max_joint_delta = 0.05
        self._workspace_rel_min = torch.tensor([-1.0, -1.0, 0.3], device=self.device)
        self._workspace_rel_max = torch.tensor([1.0, 1.0, 2.0], device=self.device)

    def _clamp_joint_delta(self, target: torch.Tensor, current: torch.Tensor, *, max_delta: float | None = None) -> torch.Tensor:
        limit = float(self._max_joint_delta if max_delta is None else max_delta)
        return current + torch.clamp(target - current, -limit, limit)

    def _clamp_workspace_body(self, target_pos_b: torch.Tensor) -> torch.Tensor:
        return torch.clamp(target_pos_b, self._workspace_rel_min, self._workspace_rel_max)

    def get_current_ee_poses_body(self) -> tuple[np.ndarray, np.ndarray]:
        return self.env.get_current_ee_poses_body()

    def current_joint_pos(self) -> np.ndarray:
        joint_pos = self.robot.data.joint_pos[0]
        elevator = joint_pos[self._elevator_joint_ids].detach().cpu().numpy()
        left = joint_pos[self._left_arm_joint_ids].detach().cpu().numpy()
        right = joint_pos[self._right_arm_joint_ids].detach().cpu().numpy()
        return np.concatenate([elevator, left, right], axis=0).astype(np.float32)

    def current_joint_vel(self) -> np.ndarray:
        joint_vel = self.robot.data.joint_vel[0]
        elevator = joint_vel[self._elevator_joint_ids].detach().cpu().numpy()
        left = joint_vel[self._left_arm_joint_ids].detach().cpu().numpy()
        right = joint_vel[self._right_arm_joint_ids].detach().cpu().numpy()
        return np.concatenate([elevator, left, right], axis=0).astype(np.float32)

    def current_efforts(self) -> np.ndarray:
        efforts = self.robot.data.applied_torque[0]
        elevator = efforts[self._elevator_joint_ids].detach().cpu().numpy()
        left = efforts[self._left_arm_joint_ids].detach().cpu().numpy()
        right = efforts[self._right_arm_joint_ids].detach().cpu().numpy()
        return np.concatenate([elevator, left, right], axis=0).astype(np.float32)

    def solve_joint_targets(
        self,
        left_joint_target_np: np.ndarray,
        right_joint_target_np: np.ndarray,
        *,
        elevator: float,
        grip_state: float | None,
        max_joint_delta: float | None = None,
    ) -> np.ndarray:
        """Send direct arm joint targets with the same delta clamp as IK."""

        left_joint_pos = self.robot.data.joint_pos[:, self._left_arm_joint_ids]
        right_joint_pos = self.robot.data.joint_pos[:, self._right_arm_joint_ids]
        left_joint_target_np = np.clip(
            np.asarray(left_joint_target_np, dtype=np.float32),
            self._left_lower,
            self._left_upper,
        )
        right_joint_target_np = np.clip(
            np.asarray(right_joint_target_np, dtype=np.float32),
            self._right_lower,
            self._right_upper,
        )
        elevator = float(np.clip(float(elevator), self._elevator_lower[0], self._elevator_upper[0]))
        left_joint_target = torch.tensor(left_joint_target_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        right_joint_target = torch.tensor(right_joint_target_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        left_joint_target = self._clamp_joint_delta(left_joint_target, left_joint_pos, max_delta=max_joint_delta)
        right_joint_target = self._clamp_joint_delta(right_joint_target, right_joint_pos, max_delta=max_joint_delta)

        elevator_target = torch.tensor([[elevator]], dtype=torch.float32, device=self.device)
        self.robot.set_joint_position_target(elevator_target, joint_ids=self._elevator_joint_ids)
        self.robot.set_joint_position_target(left_joint_target, joint_ids=self._left_arm_joint_ids)
        self.robot.set_joint_position_target(right_joint_target, joint_ids=self._right_arm_joint_ids)
        if grip_state is not None:
            self.env.set_gripper_state(grip_state, grip_state)

        action = np.zeros(13, dtype=np.float32)
        action[0] = float(elevator)
        action[1:7] = left_joint_target[0].detach().cpu().numpy()
        action[7:13] = right_joint_target[0].detach().cpu().numpy()
        return action

    def solve(
        self,
        left_target_b: np.ndarray,
        right_target_b: np.ndarray,
        *,
        elevator: float,
        grip_state: float | None,
    ) -> np.ndarray:
        jacobians = self.robot.root_physx_view.get_jacobians()
        root_pose_w = self.robot.data.root_pose_w
        root_pos = root_pose_w[:, 0:3]
        root_quat = root_pose_w[:, 3:7]

        w = root_quat[:, 0:1]
        x = root_quat[:, 1:2]
        y = root_quat[:, 2:3]
        z = root_quat[:, 3:4]
        rot_w_to_b = torch.stack(
            [
                1 - 2 * (y * y + z * z),
                2 * (x * y + w * z),
                2 * (x * z - w * y),
                2 * (x * y - w * z),
                1 - 2 * (x * x + z * z),
                2 * (y * z + w * x),
                2 * (x * z + w * y),
                2 * (y * z - w * x),
                1 - 2 * (x * x + y * y),
            ],
            dim=-1,
        ).reshape(-1, 3, 3)

        left_target_tensor = torch.tensor(left_target_b, dtype=torch.float32, device=self.device).unsqueeze(0)
        right_target_tensor = torch.tensor(right_target_b, dtype=torch.float32, device=self.device).unsqueeze(0)
        left_target_tensor[:, 0:3] = self._clamp_workspace_body(left_target_tensor[:, 0:3])
        right_target_tensor[:, 0:3] = self._clamp_workspace_body(right_target_tensor[:, 0:3])

        left_ee_pose_w = self.robot.data.body_pose_w[:, self._left_ee_body_id]
        left_ee_pos_b, left_ee_quat_b = subtract_frame_transforms(
            root_pos, root_quat, left_ee_pose_w[:, 0:3], left_ee_pose_w[:, 3:7]
        )
        left_jacobian_w = jacobians[:, self._left_jacobi_idx, :, self._left_jac_col_ids]
        left_jacobian_b = left_jacobian_w.clone()
        left_jacobian_b[:, 0:3, :] = torch.bmm(rot_w_to_b, left_jacobian_w[:, 0:3, :])
        left_jacobian_b[:, 3:6, :] = torch.bmm(rot_w_to_b, left_jacobian_w[:, 3:6, :])
        left_joint_pos = self.robot.data.joint_pos[:, self._left_arm_joint_ids]
        self.left_ik.reset()
        self.left_ik.set_command(torch.cat([left_target_tensor[:, 0:3], left_target_tensor[:, 3:7]], dim=-1))
        left_joint_target = self.left_ik.compute(left_ee_pos_b, left_ee_quat_b, left_jacobian_b, left_joint_pos)
        left_joint_target = self._clamp_joint_delta(left_joint_target, left_joint_pos)

        right_ee_pose_w = self.robot.data.body_pose_w[:, self._right_ee_body_id]
        right_ee_pos_b, right_ee_quat_b = subtract_frame_transforms(
            root_pos, root_quat, right_ee_pose_w[:, 0:3], right_ee_pose_w[:, 3:7]
        )
        right_jacobian_w = jacobians[:, self._right_jacobi_idx, :, self._right_jac_col_ids]
        right_jacobian_b = right_jacobian_w.clone()
        right_jacobian_b[:, 0:3, :] = torch.bmm(rot_w_to_b, right_jacobian_w[:, 0:3, :])
        right_jacobian_b[:, 3:6, :] = torch.bmm(rot_w_to_b, right_jacobian_w[:, 3:6, :])
        right_joint_pos = self.robot.data.joint_pos[:, self._right_arm_joint_ids]
        self.right_ik.reset()
        self.right_ik.set_command(torch.cat([right_target_tensor[:, 0:3], right_target_tensor[:, 3:7]], dim=-1))
        right_joint_target = self.right_ik.compute(right_ee_pos_b, right_ee_quat_b, right_jacobian_b, right_joint_pos)
        right_joint_target = self._clamp_joint_delta(right_joint_target, right_joint_pos)

        elevator = float(np.clip(float(elevator), self._elevator_lower[0], self._elevator_upper[0]))
        elevator_target = torch.tensor([[elevator]], dtype=torch.float32, device=self.device)
        self.robot.set_joint_position_target(elevator_target, joint_ids=self._elevator_joint_ids)
        self.robot.set_joint_position_target(left_joint_target, joint_ids=self._left_arm_joint_ids)
        self.robot.set_joint_position_target(right_joint_target, joint_ids=self._right_arm_joint_ids)
        if grip_state is not None:
            self.env.set_gripper_state(grip_state, grip_state)

        action = np.zeros(13, dtype=np.float32)
        action[0] = elevator
        action[1:7] = left_joint_target[0].detach().cpu().numpy()
        action[7:13] = right_joint_target[0].detach().cpu().numpy()
        return action


class EpisodeWriter:
    def __init__(
        self,
        episode_dir: Path,
        *,
        save_rgbd: bool,
        save_wrist_rgb: bool,
        camera_subsample: int,
        depth_max_dist: float,
    ):
        self.episode_dir = episode_dir
        self.episode_dir.mkdir(parents=True, exist_ok=True)
        self.save_rgbd = save_rgbd
        self.save_wrist_rgb = save_wrist_rgb
        self.camera_subsample = max(int(camera_subsample), 1)
        self.depth_max_dist = float(depth_max_dist)
        # These auxiliary modalities are part of the training dataset even when
        # full-scene RGB saving is disabled.
        self.save_aux_modalities = True

        self.timestamps = []
        self.actions = []
        self.prev_actions = []
        self.action_delta = []
        self.actor_observations = []
        self.rgb_embedding = []
        self.partial_depth_or_point_cloud = []
        self.primary_point_cloud = []
        self.target_point_cloud = []
        self.joint_pos = []
        self.joint_vel = []
        self.joint_torque = []
        self.full_joint_pos = []
        self.full_joint_vel = []
        self.full_joint_torque = []
        self.body_elevation = []
        self.elevator_joint_pos = []
        self.elevator_joint_vel = []
        self.elevator_joint_torque = []
        self.ee_pose_body = []
        self.ee_pose_world = []
        self.primary_box_pose_world = []
        self.target_box_pose_world = []
        self.primary_box_pose_est_world = []
        self.target_box_pose_est_world = []
        self.primary_box_est_confidence = []
        self.target_box_est_confidence = []
        self.head_camera_pose_world = []
        self.head_camera_intrinsics = None
        self.target_point_world = []
        self.phase = []
        self.stage = []
        self.reward = []
        self.success = []
        self.camera_steps = []

        if self.save_rgbd:
            (self.episode_dir / "head_rgb").mkdir(exist_ok=True)
            (self.episode_dir / "head_depth_raw").mkdir(exist_ok=True)
            (self.episode_dir / "head_depth_vis").mkdir(exist_ok=True)
        if self.save_aux_modalities:
            (self.episode_dir / "primary_rgb_crop").mkdir(exist_ok=True)
            (self.episode_dir / "target_rgb_crop").mkdir(exist_ok=True)
            (self.episode_dir / "primary_mask").mkdir(exist_ok=True)
            (self.episode_dir / "target_mask").mkdir(exist_ok=True)
        if self.save_wrist_rgb:
            (self.episode_dir / "left_wrist_rgb").mkdir(exist_ok=True)
            (self.episode_dir / "right_wrist_rgb").mkdir(exist_ok=True)

    def should_capture_images(self, step: int) -> bool:
        if not self.save_rgbd and not self.save_wrist_rgb and not self.save_aux_modalities:
            return False
        return step % self.camera_subsample == 0

    def maybe_write_images(
        self,
        step: int,
        *,
        head_rgb: torch.Tensor | None,
        head_depth: torch.Tensor | None,
        left_wrist_rgb: torch.Tensor | None,
        right_wrist_rgb: torch.Tensor | None,
        primary_crop_rgb: np.ndarray | None,
        target_crop_rgb: np.ndarray | None,
        primary_mask: np.ndarray | None,
        target_mask: np.ndarray | None,
    ):
        if step % self.camera_subsample != 0:
            return
        if not self.save_rgbd and not self.save_wrist_rgb and not self.save_aux_modalities:
            return

        self.camera_steps.append(step)
        if self.save_rgbd and head_rgb is not None:
            Image.fromarray(tensor_to_uint8_image(head_rgb)).save(self.episode_dir / "head_rgb" / f"frame_{step:05d}.png")
        if self.save_rgbd and head_depth is not None:
            depth_np = head_depth.detach().cpu().numpy()
            np.save(self.episode_dir / "head_depth_raw" / f"depth_{step:05d}.npy", depth_np.astype(np.float32))
            Image.fromarray(process_depth_image(depth_np, self.depth_max_dist)).save(
                self.episode_dir / "head_depth_vis" / f"depth_{step:05d}.png"
            )
        if self.save_aux_modalities:
            frame_shape = None
            if head_rgb is not None:
                frame_shape = tensor_to_uint8_image(head_rgb).shape[:2]
            elif head_depth is not None:
                frame_shape = np.asarray(head_depth.detach().cpu().numpy()).squeeze().shape[:2]
            elif primary_mask is not None:
                frame_shape = np.asarray(primary_mask).shape[:2]
            elif target_mask is not None:
                frame_shape = np.asarray(target_mask).shape[:2]
            if frame_shape is None:
                frame_shape = (1, 1)
            Image.fromarray(
                np.asarray(primary_crop_rgb if primary_crop_rgb is not None else np.zeros((1, 1, 3), dtype=np.uint8), dtype=np.uint8)
            ).save(self.episode_dir / "primary_rgb_crop" / f"frame_{step:05d}.png")
            Image.fromarray(
                np.asarray(target_crop_rgb if target_crop_rgb is not None else np.zeros((1, 1, 3), dtype=np.uint8), dtype=np.uint8)
            ).save(self.episode_dir / "target_rgb_crop" / f"frame_{step:05d}.png")
            Image.fromarray(mask_to_uint8_image(primary_mask, image_shape=frame_shape)).save(
                self.episode_dir / "primary_mask" / f"frame_{step:05d}.png"
            )
            Image.fromarray(mask_to_uint8_image(target_mask, image_shape=frame_shape)).save(
                self.episode_dir / "target_mask" / f"frame_{step:05d}.png"
            )
        if self.save_wrist_rgb and left_wrist_rgb is not None:
            Image.fromarray(tensor_to_uint8_image(left_wrist_rgb)).save(
                self.episode_dir / "left_wrist_rgb" / f"frame_{step:05d}.png"
            )
        if self.save_wrist_rgb and right_wrist_rgb is not None:
            Image.fromarray(tensor_to_uint8_image(right_wrist_rgb)).save(
                self.episode_dir / "right_wrist_rgb" / f"frame_{step:05d}.png"
            )

    def add(
        self,
        *,
        timestamp: float,
        action: np.ndarray,
        prev_action: np.ndarray,
        action_delta: np.ndarray,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        joint_torque: np.ndarray,
        full_joint_pos: np.ndarray,
        full_joint_vel: np.ndarray,
        full_joint_torque: np.ndarray,
        body_elevation: np.ndarray,
        ee_pose_body: np.ndarray,
        ee_pose_world: np.ndarray,
        rgb_embedding: np.ndarray,
        partial_depth_or_point_cloud: np.ndarray,
        primary_point_cloud: np.ndarray,
        target_point_cloud: np.ndarray,
        primary_box_pose_world: np.ndarray,
        target_box_pose_world: np.ndarray,
        primary_box_pose_est_world: np.ndarray,
        target_box_pose_est_world: np.ndarray,
        primary_box_est_confidence: float,
        target_box_est_confidence: float,
        head_camera_pose_world: np.ndarray,
        head_camera_intrinsics: np.ndarray,
        target_point_world: np.ndarray,
        phase: int,
        stage: int,
        reward: float,
        success: bool,
    ):
        actor_obs = np.concatenate(
            [joint_pos, ee_pose_body, body_elevation, prev_action, joint_torque],
            axis=0,
        ).astype(np.float32)

        self.timestamps.append(float(timestamp))
        self.actions.append(action.astype(np.float32).copy())
        self.prev_actions.append(prev_action.astype(np.float32).copy())
        self.action_delta.append(action_delta.astype(np.float32).copy())
        self.actor_observations.append(actor_obs)
        self.rgb_embedding.append(rgb_embedding.astype(np.float32).copy())
        self.partial_depth_or_point_cloud.append(partial_depth_or_point_cloud.astype(np.float32).copy())
        self.primary_point_cloud.append(primary_point_cloud.astype(np.float32).copy())
        self.target_point_cloud.append(target_point_cloud.astype(np.float32).copy())
        self.joint_pos.append(joint_pos.astype(np.float32).copy())
        self.joint_vel.append(joint_vel.astype(np.float32).copy())
        self.joint_torque.append(joint_torque.astype(np.float32).copy())
        self.full_joint_pos.append(full_joint_pos.astype(np.float32).copy())
        self.full_joint_vel.append(full_joint_vel.astype(np.float32).copy())
        self.full_joint_torque.append(full_joint_torque.astype(np.float32).copy())
        self.body_elevation.append(body_elevation.astype(np.float32).copy())
        self.elevator_joint_pos.append(np.asarray([joint_pos[0]], dtype=np.float32))
        self.elevator_joint_vel.append(np.asarray([joint_vel[0]], dtype=np.float32))
        self.elevator_joint_torque.append(np.asarray([joint_torque[0]], dtype=np.float32))
        self.ee_pose_body.append(ee_pose_body.astype(np.float32).copy())
        self.ee_pose_world.append(ee_pose_world.astype(np.float32).copy())
        self.primary_box_pose_world.append(primary_box_pose_world.astype(np.float32).copy())
        self.target_box_pose_world.append(target_box_pose_world.astype(np.float32).copy())
        self.primary_box_pose_est_world.append(primary_box_pose_est_world.astype(np.float32).copy())
        self.target_box_pose_est_world.append(target_box_pose_est_world.astype(np.float32).copy())
        self.primary_box_est_confidence.append(float(primary_box_est_confidence))
        self.target_box_est_confidence.append(float(target_box_est_confidence))
        self.head_camera_pose_world.append(head_camera_pose_world.astype(np.float32).copy())
        if self.head_camera_intrinsics is None:
            self.head_camera_intrinsics = head_camera_intrinsics.astype(np.float32).copy()
        self.target_point_world.append(target_point_world.astype(np.float32).copy())
        self.phase.append(int(phase))
        self.stage.append(int(stage))
        self.reward.append(float(reward))
        self.success.append(bool(success))

    def finalize(self, metadata: dict):
        np.save(self.episode_dir / "timestamps.npy", np.asarray(self.timestamps, dtype=np.float32))
        np.save(self.episode_dir / "action.npy", np.asarray(self.actions, dtype=np.float32))
        np.save(self.episode_dir / "prev_action.npy", np.asarray(self.prev_actions, dtype=np.float32))
        np.save(self.episode_dir / "action_delta.npy", np.asarray(self.action_delta, dtype=np.float32))
        np.save(self.episode_dir / "actor_observation.npy", np.asarray(self.actor_observations, dtype=np.float32))
        np.save(self.episode_dir / "rgb_embedding.npy", np.asarray(self.rgb_embedding, dtype=np.float32))
        np.save(
            self.episode_dir / "partial_depth_or_point_cloud.npy",
            np.asarray(self.partial_depth_or_point_cloud, dtype=np.float32),
        )
        np.save(self.episode_dir / "primary_point_cloud.npy", np.asarray(self.primary_point_cloud, dtype=np.float32))
        np.save(self.episode_dir / "target_point_cloud.npy", np.asarray(self.target_point_cloud, dtype=np.float32))
        np.save(self.episode_dir / "joint_pos.npy", np.asarray(self.joint_pos, dtype=np.float32))
        np.save(self.episode_dir / "joint_vel.npy", np.asarray(self.joint_vel, dtype=np.float32))
        np.save(self.episode_dir / "joint_torque.npy", np.asarray(self.joint_torque, dtype=np.float32))
        np.save(self.episode_dir / "full_joint_pos.npy", np.asarray(self.full_joint_pos, dtype=np.float32))
        np.save(self.episode_dir / "full_joint_vel.npy", np.asarray(self.full_joint_vel, dtype=np.float32))
        np.save(self.episode_dir / "full_joint_torque.npy", np.asarray(self.full_joint_torque, dtype=np.float32))
        np.save(self.episode_dir / "body_elevation.npy", np.asarray(self.body_elevation, dtype=np.float32))
        np.save(self.episode_dir / "elevator_joint_pos.npy", np.asarray(self.elevator_joint_pos, dtype=np.float32))
        np.save(self.episode_dir / "elevator_joint_vel.npy", np.asarray(self.elevator_joint_vel, dtype=np.float32))
        np.save(self.episode_dir / "elevator_joint_torque.npy", np.asarray(self.elevator_joint_torque, dtype=np.float32))
        np.save(self.episode_dir / "ee_pose_body.npy", np.asarray(self.ee_pose_body, dtype=np.float32))
        np.save(self.episode_dir / "ee_pose_world.npy", np.asarray(self.ee_pose_world, dtype=np.float32))
        np.save(self.episode_dir / "primary_box_pose_world.npy", np.asarray(self.primary_box_pose_world, dtype=np.float32))
        np.save(self.episode_dir / "target_box_pose_world.npy", np.asarray(self.target_box_pose_world, dtype=np.float32))
        np.save(self.episode_dir / "primary_box_pose_est_world.npy", np.asarray(self.primary_box_pose_est_world, dtype=np.float32))
        np.save(self.episode_dir / "target_box_pose_est_world.npy", np.asarray(self.target_box_pose_est_world, dtype=np.float32))
        np.save(self.episode_dir / "primary_box_est_confidence.npy", np.asarray(self.primary_box_est_confidence, dtype=np.float32))
        np.save(self.episode_dir / "target_box_est_confidence.npy", np.asarray(self.target_box_est_confidence, dtype=np.float32))
        np.save(self.episode_dir / "head_camera_pose_world.npy", np.asarray(self.head_camera_pose_world, dtype=np.float32))
        if self.head_camera_intrinsics is not None:
            np.save(self.episode_dir / "head_camera_intrinsics.npy", np.asarray(self.head_camera_intrinsics, dtype=np.float32))
        np.save(self.episode_dir / "target_point_world.npy", np.asarray(self.target_point_world, dtype=np.float32))
        np.save(self.episode_dir / "phase.npy", np.asarray(self.phase, dtype=np.int32))
        np.save(self.episode_dir / "stage.npy", np.asarray(self.stage, dtype=np.int32))
        np.save(self.episode_dir / "reward.npy", np.asarray(self.reward, dtype=np.float32))
        np.save(self.episode_dir / "success.npy", np.asarray(self.success, dtype=np.bool_))
        np.save(self.episode_dir / "camera_steps.npy", np.asarray(self.camera_steps, dtype=np.int32))
        with open(self.episode_dir / "metadata.json", "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)


def current_ee_pose_world(env: RLEnv) -> np.ndarray:
    left_pose, right_pose = env.get_current_ee_poses_world()
    return np.concatenate([left_pose, right_pose], axis=0).astype(np.float32)


def compute_phase(error_xyz: np.ndarray) -> int:
    xy_norm = float(np.linalg.norm(error_xyz[:2]))
    z_err = float(error_xyz[2])
    if xy_norm > 0.02:
        return 0
    if abs(z_err) > 0.03:
        return 1
    return 2


def make_stage_name(stage: int) -> str:
    return STACK_STAGE_NAMES.get(int(stage), f"unknown_{int(stage)}")


def bounded_progress(value: float, *, good: float, bad: float) -> float:
    """Map an error metric into a [0, 1] progress score.

    We store a scalar reward alongside the raw modalities as a lightweight
    training label. This is intentionally a smooth progress proxy rather than
    the environment's true RL reward.
    """

    value = float(value)
    good = max(float(good), 1e-6)
    bad = max(float(bad), good + 1e-6)
    if value <= good:
        return 1.0
    if value >= bad:
        return 0.0
    return float(1.0 - (value - good) / (bad - good))


def compute_box_alignment_progress(
    *,
    error_world: np.ndarray,
    xy_tol: float,
    z_tol: float,
    orientation_error_deg: float | None = None,
    orientation_tol_deg: float = 10.0,
) -> float:
    xy_norm = float(np.linalg.norm(np.asarray(error_world, dtype=np.float32)[:2]))
    z_err = abs(float(np.asarray(error_world, dtype=np.float32)[2]))
    xy_progress = bounded_progress(xy_norm, good=xy_tol, bad=max(0.18, 8.0 * xy_tol))
    z_progress = bounded_progress(z_err, good=z_tol, bad=max(0.12, 8.0 * z_tol))
    if orientation_error_deg is None:
        orientation_progress = 1.0
    else:
        orientation_progress = bounded_progress(
            float(orientation_error_deg),
            good=orientation_tol_deg,
            bad=max(45.0, 3.0 * orientation_tol_deg),
        )
    return float(0.45 * xy_progress + 0.35 * z_progress + 0.20 * orientation_progress)


def compute_joint_target_progress(
    *,
    current_action_joint_pos: np.ndarray,
    target_action_joint_pos: np.ndarray | None,
    joint_tol: float,
) -> float:
    if target_action_joint_pos is None:
        return 0.0
    current = np.asarray(current_action_joint_pos, dtype=np.float32)
    target = np.asarray(target_action_joint_pos, dtype=np.float32)
    if current.shape != target.shape:
        return 0.0
    max_error = float(np.max(np.abs(current - target)))
    return bounded_progress(max_error, good=joint_tol, bad=max(0.25, 6.0 * joint_tol))


def compute_demo_reward(
    *,
    stage: int,
    box_error_world: np.ndarray,
    final_stack_error_world: np.ndarray,
    orientation_error_deg: float,
    stage_progress_steps: int,
    release_hold_steps: int,
    joint_pos: np.ndarray,
    retreat_action_target: np.ndarray | None,
    success_xy_tol: float,
    success_z_tol: float,
    stack_orientation_tol_deg: float,
    retreat_joint_tol: float,
    episode_success: bool,
) -> float:
    """Produce a smooth scalar in [0, 1] that tracks stage progress.

    The recorded reward is meant as an auxiliary trajectory label for later
    diffusion training, not as a replacement for the environment reward.
    """

    carry_progress = compute_box_alignment_progress(
        error_world=box_error_world,
        xy_tol=success_xy_tol,
        z_tol=success_z_tol,
    )
    stack_progress = compute_box_alignment_progress(
        error_world=final_stack_error_world,
        xy_tol=success_xy_tol,
        z_tol=success_z_tol,
        orientation_error_deg=orientation_error_deg,
        orientation_tol_deg=stack_orientation_tol_deg,
    )
    release_progress = min(float(stage_progress_steps) / max(float(release_hold_steps), 1.0), 1.0)
    retreat_progress = compute_joint_target_progress(
        current_action_joint_pos=joint_pos,
        target_action_joint_pos=retreat_action_target,
        joint_tol=retreat_joint_tol,
    )
    if stage == STACK_STAGE_TRANSPORT:
        reward = 0.35 * carry_progress
    elif stage == STACK_STAGE_DESCEND:
        reward = 0.35 + 0.35 * stack_progress
    elif stage == STACK_STAGE_RELEASE:
        reward = 0.70 + 0.15 * max(stack_progress, release_progress)
    else:
        reward = 0.85 + 0.15 * min(1.0, 0.5 * stack_progress + 0.5 * retreat_progress)
    if episode_success:
        return 1.0
    return float(np.clip(reward, 0.0, 1.0))


def mask_to_uint8_image(mask: np.ndarray | None, *, image_shape: tuple[int, int]) -> np.ndarray:
    if mask is None:
        return np.zeros(image_shape, dtype=np.uint8)
    mask_uint8 = np.asarray(mask, dtype=np.uint8)
    if mask_uint8.ndim != 2 or tuple(mask_uint8.shape[:2]) != tuple(image_shape):
        return np.zeros(image_shape, dtype=np.uint8)
    return np.where(mask_uint8 > 0, 255, 0).astype(np.uint8)


def compute_coupled_carry_targets(
    env: RLEnv,
    left_target_b: np.ndarray,
    right_target_b: np.ndarray,
    *,
    squeeze_dist: float,
    lift_dist: float,
) -> tuple[np.ndarray, np.ndarray]:
    active_left_target = left_target_b.copy()
    active_right_target = right_target_b.copy()

    crate_xy_local_center = np.array([0.0, 0.0, 0.095], dtype=np.float32)
    box_root_pos = env.primary_box.data.root_pos_w[0].detach().cpu().numpy()
    box_quat_w = env.primary_box.data.root_quat_w[0].detach().cpu().numpy()
    box_rot = quat_wxyz_to_rotmat(box_quat_w)
    true_box_center_w = box_root_pos + box_rot @ crate_xy_local_center

    root_pos_w = env.robot.data.root_pos_w[0].detach().cpu().numpy()
    root_quat_w = env.robot.data.root_quat_w[0].detach().cpu().numpy()
    rot_w_from_b = quat_wxyz_to_rotmat(root_quat_w)
    true_box_center_b = rot_w_from_b.T @ (true_box_center_w - root_pos_w)

    left_to_box_y = float(true_box_center_b[1] - left_target_b[1])
    right_to_box_y = float(true_box_center_b[1] - right_target_b[1])
    dir_left_y = np.sign(left_to_box_y) if abs(left_to_box_y) > 1e-6 else 1.0
    dir_right_y = np.sign(right_to_box_y) if abs(right_to_box_y) > 1e-6 else -1.0

    active_left_target[1] += dir_left_y * float(squeeze_dist)
    active_right_target[1] += dir_right_y * float(squeeze_dist)
    active_left_target[2] += float(lift_dist)
    active_right_target[2] += float(lift_dist)
    return active_left_target, active_right_target


def hold_current_pose(
    env: RLEnv,
    solver: AutoIKSolver,
    left_target_b: np.ndarray,
    right_target_b: np.ndarray,
    elevator_state: float,
    grip_state: float,
    *,
    render: bool = True,
    app_update: bool = True,
):
    solver.solve(
        left_target_b,
        right_target_b,
        elevator=elevator_state,
        grip_state=grip_state,
    )
    env.scene.write_data_to_sim()
    env.sim.step()
    env.scene.update(env.sim.get_physics_dt())
    if render:
        env.sim.render()
    if app_update:
        simulation_app.update()


def compute_release_wrist_targets(
    left_target_b: np.ndarray,
    right_target_b: np.ndarray,
    *,
    left_wrist_z_dir: float,
    right_wrist_z_dir: float,
    wrist_rot_delta: float,
) -> tuple[np.ndarray, np.ndarray]:
    active_left_target = left_target_b.copy()
    active_right_target = right_target_b.copy()
    active_left_target[3:7] = apply_local_axis_rotation_wxyz(
        active_left_target[3:7], "z", float(left_wrist_z_dir), float(wrist_rot_delta)
    )
    active_right_target[3:7] = apply_local_axis_rotation_wxyz(
        active_right_target[3:7], "z", float(right_wrist_z_dir), float(wrist_rot_delta)
    )
    return active_left_target, active_right_target


def main() -> int:
    args = CLI_ARGS
    output_root = (REPO_ROOT / args.output_dir).resolve() if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    print(
        f"[Collector] Saving demos to {output_root} | episodes={int(args.num_episodes)} "
        f"| rgbd={not bool(args.disable_rgbd)} | wrist_rgb={bool(args.save_wrist_rgb)}"
    )

    rng = np.random.default_rng(args.seed)

    cfg = RLEnvCfg()
    # 240 physics Hz / 12 = 20 Control Hz (50ms per step)
    cfg.decimation = 12 
    cfg.sim.render_interval = 1
    cfg.teleop_mode = True
    cfg.episode_length_s = max(cfg.episode_length_s, 60.0)
    if hasattr(cfg, "seed"):
        cfg.seed = int(args.seed)
    env = RLEnv(cfg)
    solver = AutoIKSolver(env)
    perception = PerceptionPipeline(env, args)
    rgb_embedder = maybe_build_dinov2_embedder(args)
    use_pointcloud_branch = int(args.pointcloud_points_per_box) > 0
    dt = float(env.sim.get_physics_dt())

    target_box_z = float(args.target_box_z) if args.target_box_z is not None else float(cfg.secondary_box_init_pos[2])
    target_quat_wxyz = quat_normalize(
        np.array(
            [
                float(args.target_quat_w),
                float(args.target_quat_x),
                float(args.target_quat_y),
                float(args.target_quat_z),
            ],
            dtype=np.float32,
        )
    )
    controller_cfg = ControllerConfig(
        elevator_min=float(args.elevator_min),
        elevator_max=float(args.elevator_max),
        xy_gain=float(args.xy_gain),
        z_gain=float(args.z_gain),
        xy_step_limit=float(args.xy_step_limit),
        z_step_limit=float(args.z_step_limit),
        elevator_z_fraction=float(args.elevator_z_fraction),
        arm_z_fraction=float(args.arm_z_fraction),
        elevator_z_sign=float(args.elevator_z_sign),
        descent_slowdown_radius=float(args.descent_slowdown_radius),
        success_xy_tol=float(args.success_xy_tol),
        success_z_tol=float(args.success_z_tol),
        success_hold_steps=int(args.success_hold_steps),
        coupled_carry_squeeze_dist=float(args.coupled_carry_squeeze_dist),
        coupled_carry_lift_dist=float(args.coupled_carry_lift_dist),
    )

    try:
        for episode_idx in range(int(args.num_episodes)):
            if not simulation_app.is_running():
                break

            episode_name = f"episode_{episode_idx:05d}"
            episode_dir = output_root / episode_name
            writer = EpisodeWriter(
                episode_dir,
                save_rgbd=not bool(args.disable_rgbd),
                save_wrist_rgb=bool(args.save_wrist_rgb),
                camera_subsample=int(args.camera_subsample),
                depth_max_dist=float(args.depth_max_dist),
            )

            env.reset()
            perception.reset()

            jitter_xy = rng.uniform(-float(args.xy_jitter), float(args.xy_jitter), size=2).astype(np.float32)
            target_box_position = (
                float(args.target_point_x + jitter_xy[0]),
                float(args.target_point_y + jitter_xy[1]),
                float(target_box_z),
            )
            env.place_secondary_box_on_table(position=target_box_position, quat=tuple(float(v) for v in target_quat_wxyz))
            target_box_pose_world = env.get_secondary_box_pose_world()
            final_stack_target = compute_stacked_primary_root_target(
                target_box_pose_world,
                target_quat_wxyz,
                fit_inset_z=float(args.stack_fit_inset_z),
            )
            pre_stack_target = final_stack_target.copy()
            pre_stack_target[2] += float(args.handoff_height_above_stack)
            target_box_prior_pose_world = np.concatenate(
                [
                    target_box_pose_world[:3].astype(np.float32),
                    target_box_pose_world[3:7].astype(np.float32),
                ],
                axis=0,
            )

            left_target_b, right_target_b = solver.get_current_ee_poses_body()
            left_target_b = left_target_b.astype(np.float32)
            right_target_b = right_target_b.astype(np.float32)
            elevator_state = float(solver.current_joint_pos()[0])
            carry_grip_state = float(np.clip(float(args.grip_state), 0.0, 1.0))
            release_grip_state = (
                None
                if float(args.release_grip_state) < 0.0
                else float(np.clip(float(args.release_grip_state), 0.0, 1.0))
            )
            retreat_home_elevator_state = float(elevator_state)
            retreat_left_arm_joint_target = DEFAULT_RETREAT_LEFT_ARM_JOINTS.copy()
            retreat_right_arm_joint_target = DEFAULT_RETREAT_RIGHT_ARM_JOINTS.copy()
            retreat_action_target = make_retreat_action_target(
                retreat_home_elevator_state,
                retreat_left_arm_joint_target,
                retreat_right_arm_joint_target,
            )

            settle_steps = max(0, int(round(float(args.settle_seconds) / max(dt, 1e-6))))
            print(
                f"[Collector] {episode_name} start | dir={episode_dir} | settle_steps={settle_steps} "
                f"| pre_stack_point=({pre_stack_target[0]:+.3f}, {pre_stack_target[1]:+.3f}, {pre_stack_target[2]:+.3f})"
                f" | final_stack_z={final_stack_target[2]:+.3f}"
                f" | target_quat=({target_quat_wxyz[0]:+.4f}, {target_quat_wxyz[1]:+.4f}, {target_quat_wxyz[2]:+.4f}, {target_quat_wxyz[3]:+.4f})"
            ,
                flush=True,
            )
            settle_render = not bool(getattr(args, "headless", False))
            for _ in range(settle_steps):
                settle_idx = _ + 1
                active_left_target_b, active_right_target_b = compute_coupled_carry_targets(
                    env,
                    left_target_b,
                    right_target_b,
                    squeeze_dist=controller_cfg.coupled_carry_squeeze_dist,
                    lift_dist=controller_cfg.coupled_carry_lift_dist,
                )
                hold_current_pose(
                    env,
                    solver,
                    active_left_target_b,
                    active_right_target_b,
                    elevator_state,
                    carry_grip_state,
                    render=settle_render,
                    app_update=settle_render,
                )
                if settle_idx == 1 or settle_idx == settle_steps or settle_idx % max(int(args.settle_log_every), 1) == 0:
                    print(f"[Collector] {episode_name} settling {settle_idx}/{settle_steps}", flush=True)
            print(f"[Collector] {episode_name} settle complete", flush=True)

            prev_action = np.zeros(13, dtype=np.float32)
            episode_success = False
            final_error = None
            stage = STACK_STAGE_TRANSPORT
            stage_progress_counter = 0

            for step in range(int(args.max_steps)):
                joint_pos = solver.current_joint_pos()
                joint_vel = solver.current_joint_vel()
                joint_torque = solver.current_efforts()
                # Save the full robot joint state as well so later training can
                # learn release/retreat behavior from every articulated DoF,
                # not just the reduced 13-DoF control slice.
                full_joint_pos = env.robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float32)
                full_joint_vel = env.robot.data.joint_vel[0].detach().cpu().numpy().astype(np.float32)
                full_joint_torque = env.robot.data.applied_torque[0].detach().cpu().numpy().astype(np.float32)
                body_elevation = np.array([joint_pos[0]], dtype=np.float32)

                left_pose_b, right_pose_b = env.get_current_ee_poses_body()
                ee_pose_body = np.concatenate([left_pose_b, right_pose_b], axis=0).astype(np.float32)
                ee_pose_world = current_ee_pose_world(env)

                primary_box_pose_world = env.get_primary_box_pose_world()
                target_box_pose_world = env.get_secondary_box_pose_world()
                controller_target_world = pre_stack_target if stage == STACK_STAGE_TRANSPORT else final_stack_target
                box_error_world = controller_target_world - primary_box_pose_world[:3]
                final_stack_error_world = final_stack_target - primary_box_pose_world[:3]
                final_error = final_stack_error_world.copy()
                orientation_error_deg = quat_angle_deg(primary_box_pose_world[3:7], target_quat_wxyz)
                xy_norm = float(np.linalg.norm(box_error_world[:2]))
                phase = compute_phase(box_error_world) if stage in {STACK_STAGE_TRANSPORT, STACK_STAGE_DESCEND} else int(stage)

                # The controller is now a small stage machine:
                # 1. move above the stack target while still using coupled carry
                # 2. descend to the exact stack pose
                # 3. open the grippers and briefly settle so the box can release
                # 4. retreat both arms away in direct joint space
                if stage == STACK_STAGE_TRANSPORT:
                    at_pre_stack = (
                        xy_norm < controller_cfg.success_xy_tol
                        and abs(float(box_error_world[2])) < controller_cfg.success_z_tol
                    )
                    stage_progress_counter = stage_progress_counter + 1 if at_pre_stack else 0
                    if stage_progress_counter >= controller_cfg.success_hold_steps:
                        stage = STACK_STAGE_DESCEND
                        stage_progress_counter = 0
                        print(
                            f"[Collector] {episode_name} transition -> {make_stage_name(stage)} "
                            f"at step={step + 1}",
                            flush=True,
                        )
                elif stage == STACK_STAGE_DESCEND:
                    # Do not use a relaxed "good enough" gate here. Only
                    # release once the primary box is actually stacked on the
                    # target according to the configured final-stack criteria.
                    at_final_stack = (
                        float(np.linalg.norm(final_stack_error_world[:2])) < controller_cfg.success_xy_tol
                        and abs(float(final_stack_error_world[2])) < controller_cfg.success_z_tol
                        and orientation_error_deg < float(args.stack_orientation_tol_deg)
                    )
                    stage_progress_counter = stage_progress_counter + 1 if at_final_stack else 0
                    if stage_progress_counter >= controller_cfg.success_hold_steps:
                        stage = STACK_STAGE_RELEASE
                        stage_progress_counter = 0
                        # Latch the current elevator state, then switch
                        # directly into the measured joint-space release pose.
                        left_target_b = left_pose_b.astype(np.float32).copy()
                        right_target_b = right_pose_b.astype(np.float32).copy()
                        retreat_home_elevator_state = float(joint_pos[0])
                        retreat_action_target = make_retreat_action_target(
                            retreat_home_elevator_state,
                            retreat_left_arm_joint_target,
                            retreat_right_arm_joint_target,
                        )
                        print(
                            f"[Collector] {episode_name} transition -> {make_stage_name(stage)} "
                            f"at step={step + 1}",
                            flush=True,
                        )
                elif stage == STACK_STAGE_RELEASE:
                    stage_progress_counter += 1
                    if stage_progress_counter >= int(args.release_hold_steps):
                        stage = STACK_STAGE_RETREAT
                        stage_progress_counter = 0
                        print(
                            f"[Collector] {episode_name} transition -> {make_stage_name(stage)} "
                            f"at step={step + 1}",
                            flush=True,
                        )
                else:
                    retreat_progress = compute_joint_target_progress(
                        current_action_joint_pos=joint_pos,
                        target_action_joint_pos=retreat_action_target,
                        joint_tol=float(args.retreat_joint_tol),
                    )
                    stacked_success = (
                        float(np.linalg.norm(final_stack_error_world[:2])) < controller_cfg.success_xy_tol
                        and abs(float(final_stack_error_world[2])) < controller_cfg.success_z_tol
                        and orientation_error_deg < float(args.stack_orientation_tol_deg)
                    )
                    at_retreat = retreat_progress >= 0.999
                    stage_progress_counter = stage_progress_counter + 1 if (stacked_success and at_retreat) else 0
                    episode_success = stage_progress_counter >= int(args.retreat_hold_steps)

                # Recompute the active box target after any stage transition so
                # the logged target and the control update stay in sync.
                controller_target_world = pre_stack_target if stage == STACK_STAGE_TRANSPORT else final_stack_target
                box_error_world = controller_target_world - primary_box_pose_world[:3]
                final_stack_error_world = final_stack_target - primary_box_pose_world[:3]
                final_error = final_stack_error_world.copy()
                xy_norm = float(np.linalg.norm(box_error_world[:2]))
                phase = compute_phase(box_error_world) if stage in {STACK_STAGE_TRANSPORT, STACK_STAGE_DESCEND} else int(stage)

                capture_images = writer.should_capture_images(step)
                need_head_rgb = (
                    capture_images
                    or rgb_embedder is not None
                    or perception.ui.enabled
                )
                need_mask_inference = perception.mask_visualization_backend == "sam3_socket" and (
                    need_head_rgb or use_pointcloud_branch
                )
                need_head_depth = (
                    (capture_images and writer.save_rgbd)
                    or use_pointcloud_branch
                    or need_mask_inference
                )
                head_rgb_tensor = env.get_rgb(0) if need_head_rgb else None
                head_depth_tensor = env.get_depth(0) if need_head_depth else None
                left_wrist_rgb_tensor = env.get_left_wrist_rgb(0) if capture_images and writer.save_wrist_rgb else None
                right_wrist_rgb_tensor = env.get_right_wrist_rgb(0) if capture_images and writer.save_wrist_rgb else None

                primary_estimate, target_estimate, head_camera_pose_world, head_camera_intrinsics = perception.estimate(
                    primary_box_pose_world=primary_box_pose_world,
                    target_box_pose_world=target_box_pose_world,
                    target_box_prior_pose_world=target_box_prior_pose_world,
                    head_rgb=head_rgb_tensor,
                    head_depth=head_depth_tensor,
                )
                left_grasp_center_w, right_grasp_center_w = env.get_current_grasp_centers_world()
                head_rgb_np = tensor_to_uint8_image(head_rgb_tensor) if head_rgb_tensor is not None else None
                head_depth_np = (
                    np.asarray(head_depth_tensor.detach().cpu().numpy(), dtype=np.float32).squeeze()
                    if head_depth_tensor is not None
                    else None
                )
                primary_mask = perception.latest_masks.primary_mask
                target_mask = perception.latest_masks.target_mask
                if head_rgb_np is not None:
                    rgb_modalities = build_rgb_embedding(
                        head_rgb=head_rgb_np,
                        primary_pose_world=primary_estimate.pose_world,
                        target_pose_world=target_estimate.pose_world,
                        camera_pose_world=head_camera_pose_world,
                        intrinsics=head_camera_intrinsics,
                        primary_left_grasp_center_world=left_grasp_center_w,
                        primary_right_grasp_center_world=right_grasp_center_w,
                        primary_local_corners=perception.primary_local_corners,
                        target_local_corners=perception.target_local_corners,
                        margin_px=int(args.rgb_crop_margin),
                        primary_extra_margin_px=int(args.primary_crop_extra_margin),
                        primary_extra_top_margin_px=int(args.primary_crop_extra_top_margin),
                        primary_extra_bottom_margin_px=int(args.primary_crop_extra_bottom_margin),
                        primary_mask=primary_mask,
                        target_mask=target_mask,
                        embedder=rgb_embedder,
                    )
                else:
                    rgb_modalities = RGBModalities(
                        embedding=np.zeros((0,), dtype=np.float32),
                        primary_crop_rgb=np.zeros((1, 1, 3), dtype=np.uint8),
                        target_crop_rgb=np.zeros((1, 1, 3), dtype=np.uint8),
                        primary_crop_box=None,
                        target_crop_box=None,
                    )
                if use_pointcloud_branch and head_depth_np is not None:
                    pointcloud_modalities = build_pointcloud_observation(
                        head_depth=head_depth_np,
                        primary_pose_world=primary_estimate.pose_world,
                        target_pose_world=target_estimate.pose_world,
                        camera_pose_world=head_camera_pose_world,
                        intrinsics=head_camera_intrinsics,
                        primary_left_grasp_center_world=left_grasp_center_w,
                        primary_right_grasp_center_world=right_grasp_center_w,
                        primary_local_corners=perception.primary_local_corners,
                        target_local_corners=perception.target_local_corners,
                        margin_px=int(args.pointcloud_crop_margin),
                        primary_extra_margin_px=int(args.primary_crop_extra_margin),
                        primary_extra_top_margin_px=int(args.primary_crop_extra_top_margin),
                        primary_extra_bottom_margin_px=int(args.primary_crop_extra_bottom_margin),
                        points_per_box=int(args.pointcloud_points_per_box),
                        primary_mask=primary_mask,
                        target_mask=target_mask,
                    )
                else:
                    empty_points = np.zeros((0, 4), dtype=np.float32)
                    pointcloud_modalities = PointCloudModalities(
                        concatenated=np.zeros((0,), dtype=np.float32),
                        primary_sampled=empty_points.copy(),
                        target_sampled=empty_points.copy(),
                    )

                if capture_images:
                    writer.maybe_write_images(
                        step,
                        head_rgb=head_rgb_tensor,
                        head_depth=head_depth_tensor,
                        left_wrist_rgb=left_wrist_rgb_tensor if writer.save_wrist_rgb else None,
                        right_wrist_rgb=right_wrist_rgb_tensor if writer.save_wrist_rgb else None,
                        primary_crop_rgb=rgb_modalities.primary_crop_rgb,
                        target_crop_rgb=rgb_modalities.target_crop_rgb,
                        primary_mask=primary_mask,
                        target_mask=target_mask,
                    )

                root_quat_w = env.robot.data.root_quat_w[0].detach().cpu().numpy()
                rot_w_from_b = quat_wxyz_to_rotmat(root_quat_w)

                if stage in {STACK_STAGE_TRANSPORT, STACK_STAGE_DESCEND}:
                    xy_step_world = np.clip(
                        controller_cfg.xy_gain * box_error_world[:2],
                        -controller_cfg.xy_step_limit,
                        controller_cfg.xy_step_limit,
                    )
                    descent_gate = np.clip(
                        1.0 - min(xy_norm, controller_cfg.descent_slowdown_radius) / max(controller_cfg.descent_slowdown_radius, 1e-6),
                        0.2,
                        1.0,
                    )
                    dz_total = float(
                        np.clip(
                            controller_cfg.z_gain * float(box_error_world[2]) * descent_gate,
                            -controller_cfg.z_step_limit,
                            controller_cfg.z_step_limit,
                        )
                    )
                    arm_delta_world = np.array(
                        [
                            float(xy_step_world[0]),
                            float(xy_step_world[1]),
                            float(controller_cfg.arm_z_fraction * dz_total),
                        ],
                        dtype=np.float32,
                    )
                    arm_delta_body = rot_w_from_b.T @ arm_delta_world

                    left_target_b[:3] += arm_delta_body
                    right_target_b[:3] += arm_delta_body
                    if stage == STACK_STAGE_DESCEND:
                        # During the final descend we softly steer the wrists
                        # toward the box-goal orientation instead of hard
                        # locking them. This keeps the transport stable while
                        # still helping the crate settle flush on the target.
                        desired_left_quat_b, desired_right_quat_b = compute_locked_ee_body_quats_for_box_goal(
                            env,
                            target_quat_wxyz,
                        )
                        left_target_b[3:7] = quat_nlerp_wxyz(
                            left_target_b[3:7],
                            desired_left_quat_b,
                            float(args.descend_orientation_blend),
                        )
                        right_target_b[3:7] = quat_nlerp_wxyz(
                            right_target_b[3:7],
                            desired_right_quat_b,
                            float(args.descend_orientation_blend),
                        )
                    elevator_state = float(
                        np.clip(
                            elevator_state + controller_cfg.elevator_z_sign * controller_cfg.elevator_z_fraction * dz_total,
                            controller_cfg.elevator_min,
                            controller_cfg.elevator_max,
                        )
                    )
                    active_left_target_b, active_right_target_b = compute_coupled_carry_targets(
                        env,
                        left_target_b,
                        right_target_b,
                        squeeze_dist=(
                            controller_cfg.coupled_carry_squeeze_dist
                            if stage == STACK_STAGE_TRANSPORT
                            else controller_cfg.coupled_carry_squeeze_dist * max(float(args.descend_squeeze_scale), 1.0)
                        ),
                        lift_dist=(
                            controller_cfg.coupled_carry_lift_dist
                            if stage == STACK_STAGE_TRANSPORT
                            else 0.0
                        ),
                    )
                elif stage == STACK_STAGE_RELEASE:
                    left_target_b, right_target_b = compute_release_wrist_targets(
                        left_target_b,
                        right_target_b,
                        left_wrist_z_dir=float(args.release_left_wrist_z_dir),
                        right_wrist_z_dir=float(args.release_right_wrist_z_dir),
                        wrist_rot_delta=float(args.release_wrist_rot_delta),
                    )
                    active_left_target_b = left_target_b.copy()
                    active_right_target_b = right_target_b.copy()
                else:
                    active_left_target_b = left_target_b.copy()
                    active_right_target_b = right_target_b.copy()

                # Keep the carry squeeze during transport/descend. Once the
                # stack is placed, let the arms retreat without forcing any
                # extra finger motion unless the user explicitly requested it.
                active_grip_state = (
                    carry_grip_state
                    if stage in {STACK_STAGE_TRANSPORT, STACK_STAGE_DESCEND}
                    else release_grip_state
                )
                active_elevator_state = (
                    elevator_state
                    if stage in {STACK_STAGE_TRANSPORT, STACK_STAGE_DESCEND}
                    else float(retreat_home_elevator_state)
                )

                if stage == STACK_STAGE_RETREAT:
                    action = solver.solve_joint_targets(
                        retreat_left_arm_joint_target,
                        retreat_right_arm_joint_target,
                        elevator=active_elevator_state,
                        grip_state=active_grip_state,
                        max_joint_delta=float(args.retreat_joint_step_limit),
                    )
                else:
                    action = solver.solve(
                        active_left_target_b,
                        active_right_target_b,
                        elevator=active_elevator_state,
                        grip_state=active_grip_state,
                    )

                action_delta = (action - prev_action).astype(np.float32)
                reward = compute_demo_reward(
                    stage=stage,
                    box_error_world=box_error_world,
                    final_stack_error_world=final_stack_error_world,
                    orientation_error_deg=orientation_error_deg,
                    stage_progress_steps=stage_progress_counter,
                    release_hold_steps=int(args.release_hold_steps),
                    joint_pos=joint_pos,
                    retreat_action_target=retreat_action_target,
                    success_xy_tol=controller_cfg.success_xy_tol,
                    success_z_tol=controller_cfg.success_z_tol,
                    stack_orientation_tol_deg=float(args.stack_orientation_tol_deg),
                    retreat_joint_tol=float(args.retreat_joint_tol),
                    episode_success=episode_success,
                )
                writer.add(
                    timestamp=float(step * dt),
                    action=action,
                    prev_action=prev_action,
                    action_delta=action_delta,
                    joint_pos=joint_pos,
                    joint_vel=joint_vel,
                    joint_torque=joint_torque,
                    full_joint_pos=full_joint_pos,
                    full_joint_vel=full_joint_vel,
                    full_joint_torque=full_joint_torque,
                    body_elevation=body_elevation,
                    ee_pose_body=ee_pose_body,
                    ee_pose_world=ee_pose_world,
                    rgb_embedding=rgb_modalities.embedding,
                    partial_depth_or_point_cloud=pointcloud_modalities.concatenated,
                    primary_point_cloud=pointcloud_modalities.primary_sampled,
                    target_point_cloud=pointcloud_modalities.target_sampled,
                    primary_box_pose_world=primary_box_pose_world,
                    target_box_pose_world=target_box_pose_world,
                    primary_box_pose_est_world=primary_estimate.pose_world,
                    target_box_pose_est_world=target_estimate.pose_world,
                    primary_box_est_confidence=primary_estimate.confidence,
                    target_box_est_confidence=target_estimate.confidence,
                    head_camera_pose_world=head_camera_pose_world,
                    head_camera_intrinsics=head_camera_intrinsics,
                    target_point_world=controller_target_world,
                    phase=phase,
                    stage=stage,
                    reward=reward,
                    success=episode_success,
                )

                env.scene.write_data_to_sim()
                env.sim.step()
                env.scene.update(dt)
                env.sim.render()
                simulation_app.update()

                prev_action = action.copy()
                log_every = max(int(args.log_every), 1)
                if step == 0 or episode_success or (step + 1) % log_every == 0:
                    print(
                        f"[Collector] {episode_name} step={step + 1}/{int(args.max_steps)} "
                        f"| stage={make_stage_name(stage)} | phase={phase} "
                        f"| xy_err={xy_norm:.4f} | z_err={float(box_error_world[2]):+.4f} "
                        f"| orient_err={orientation_error_deg:.2f}deg "
                        f"| stage_hold={stage_progress_counter}",
                        flush=True,
                    )
                if episode_success:
                    break

            metadata = {
                "episode_name": episode_name,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "success": bool(episode_success),
                "num_steps": len(writer.actions),
                "seed": int(args.seed),
                "xy_jitter": float(args.xy_jitter),
                "sampled_target_offset_xy": jitter_xy.tolist(),
                "target_box_position": list(target_box_position),
                "target_quat_world": target_quat_wxyz.tolist(),
                "pre_stack_target_world": pre_stack_target.tolist(),
                "final_stack_target_world": final_stack_target.tolist(),
                "handoff_height_above_stack": float(args.handoff_height_above_stack),
                "stack_fit_inset_z": float(args.stack_fit_inset_z),
                "primary_box_init_pos": list(cfg.primary_box_init_pos),
                "secondary_box_init_pos": list(cfg.secondary_box_init_pos),
                "robot_joint_names": list(env.robot.joint_names),
                "controller": {
                    "xy_gain": controller_cfg.xy_gain,
                    "z_gain": controller_cfg.z_gain,
                    "xy_step_limit": controller_cfg.xy_step_limit,
                    "z_step_limit": controller_cfg.z_step_limit,
                    "elevator_z_fraction": controller_cfg.elevator_z_fraction,
                    "arm_z_fraction": controller_cfg.arm_z_fraction,
                    "elevator_z_sign": controller_cfg.elevator_z_sign,
                    "descent_slowdown_radius": controller_cfg.descent_slowdown_radius,
                    "coupled_carry_squeeze_dist": controller_cfg.coupled_carry_squeeze_dist,
                    "coupled_carry_lift_dist": controller_cfg.coupled_carry_lift_dist,
                    "stack_orientation_tol_deg": float(args.stack_orientation_tol_deg),
                    "release_hold_steps": int(args.release_hold_steps),
                    "retreat_joint_tol": float(args.retreat_joint_tol),
                    "retreat_joint_step_limit": float(args.retreat_joint_step_limit),
                    "retreat_hold_steps": int(args.retreat_hold_steps),
                    "carry_grip_state": carry_grip_state,
                    "release_grip_state": release_grip_state,
                    "release_wrist_rot_delta": float(args.release_wrist_rot_delta),
                    "release_left_wrist_z_dir": float(args.release_left_wrist_z_dir),
                    "release_right_wrist_z_dir": float(args.release_right_wrist_z_dir),
                    "retreat_left_arm_joint_target": retreat_left_arm_joint_target.tolist(),
                    "retreat_right_arm_joint_target": retreat_right_arm_joint_target.tolist(),
                    "stages": [make_stage_name(idx) for idx in sorted(STACK_STAGE_NAMES)],
                },
                "final_error_world": None if final_error is None else final_error.astype(np.float32).tolist(),
                "camera_subsample": int(args.camera_subsample),
                "save_rgbd": not bool(args.disable_rgbd),
                "save_wrist_rgb": bool(args.save_wrist_rgb),
                "perception": {
                    "requested_backend": perception.requested_backend,
                    "active_backend": perception.active_backend,
                    "rgb_embed_backend": str(args.rgb_embed_backend),
                    "dinov2_model": str(args.dinov2_model),
                    "dinov2_device": str(args.dinov2_device),
                    "dinov2_crop_size": int(args.dinov2_crop_size),
                    "rgb_crop_margin": int(args.rgb_crop_margin),
                    "primary_crop_extra_margin": int(args.primary_crop_extra_margin),
                    "primary_crop_extra_top_margin": int(args.primary_crop_extra_top_margin),
                    "primary_crop_extra_bottom_margin": int(args.primary_crop_extra_bottom_margin),
                    "dino_overlay_enabled": str(args.rgb_embed_backend) == "dinov2",
                    "mask_visualization_backend": perception.mask_visualization_backend,
                    "mask_server_host": str(args.mask_server_host),
                    "mask_server_port": int(args.mask_server_port),
                    "mask_text_prompt": str(args.mask_text_prompt),
                    "mask_primary_max_dist": float(args.mask_primary_max_dist),
                    "mask_table_z_min": float(args.mask_table_z_min),
                    "mask_table_z_max": float(args.mask_table_z_max),
                    "rgb_embedding_dim": None if rgb_embedder is None else int(rgb_embedder.feature_dim * 3),
                    "pointcloud_points_per_box": int(args.pointcloud_points_per_box),
                    "pointcloud_crop_margin": int(args.pointcloud_crop_margin),
                    "pointcloud_observation_dim": int(2 * int(args.pointcloud_points_per_box) * 4),
                    "perception_pos_noise_std": perception.pos_noise_std,
                    "perception_yaw_noise_deg": perception.yaw_noise_deg,
                    "mask_guided_modalities": True,
                },
                "observation_layout": {
                    "actor_observation": [
                        "joint_pos(13)",
                        "ee_pose_body(14)",
                        "body_elevation(1)",
                        "prev_action(13)",
                        "joint_torque(13)",
                    ],
                    "rgb_embedding": "concat(full_scene_dinov2, primary_dinov2, target_dinov2) where primary/target crops come from SAM3 masks when available",
                    "partial_depth_or_point_cloud": "concat(primary_points_xyzr, target_points_xyzr) sampled from SAM3 masks when available, else fallback crop boxes",
                    "action": "elevator(1)+left_arm_joint_targets(6)+right_arm_joint_targets(6)",
                    "action_delta": "action[t]-action[t-1]",
                    "reward": "smooth progress label in [0, 1] across transport, descend, decouple, and retreat stages",
                    "stage": [make_stage_name(idx) for idx in sorted(STACK_STAGE_NAMES)],
                    "saved_image_dirs": [
                        "head_rgb",
                        "primary_rgb_crop",
                        "target_rgb_crop",
                        "primary_mask",
                        "target_mask",
                    ],
                    "saved_point_clouds": [
                        "primary_point_cloud.npy",
                        "target_point_cloud.npy",
                    ],
                    "saved_elevator_channels": [
                        "elevator_joint_pos.npy",
                        "elevator_joint_vel.npy",
                        "elevator_joint_torque.npy",
                    ],
                    "saved_full_joint_state": [
                        "full_joint_pos.npy",
                        "full_joint_vel.npy",
                        "full_joint_torque.npy",
                    ],
                },
                "training_note": "Raw per-modality tensors are saved separately so future multimodal diffusion training can apply time-by-modality noise schedules without re-exporting the dataset.",
            }
            writer.finalize(metadata)
            print(
                f"[Collector] {episode_name} | success={episode_success} | steps={len(writer.actions)} "
                f"| target_offset=({jitter_xy[0]:+.3f}, {jitter_xy[1]:+.3f}) | saved={episode_dir}",
                flush=True,
            )
    finally:
        env.close()
        simulation_app.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
