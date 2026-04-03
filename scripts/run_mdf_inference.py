#!/usr/bin/env python3
"""Run MDF-lite inference in the Fuwei stack env.

This script intentionally mirrors the ``collect_diffusion_demos.py`` framework:
- same environment bootstrapping
- same perception pipeline / live recognition overlay
- same low-dimensional observation encoding used during data collection

The important difference is the control path:
- ``collect_diffusion_demos.py`` used a hand-written auto-descent controller + IK
- this script can run the trained diffusion model in three modes:
  ``policy_only`` (raw 13D joint targets), ``hybrid`` (blend policy with the
  collector-style structured controller), or ``reference_only`` (controller only)

The diffusion model was trained on collector episodes where:
- ``actor_observation.npy`` = [joint_pos, ee_pose_body, body_elevation, prev_action, joint_torque]
- ``rgb_embedding.npy`` = concat(full-scene DINO embedding, primary DINO crop embedding, target DINO crop embedding)
- ``partial_depth_or_point_cloud.npy`` = aligned point samples from those same crop ROIs

Legacy checkpoints may still use structured box-state channels such as
``target_box_observation`` or ``estimated_box_observation``.

We rebuild those same tensors online below so inference matches training as closely as possible.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import deque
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
    parser = argparse.ArgumentParser(description="Run MDF-lite policy inference in the Fuwei stack env.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/mdf_smoke/best.pt")
    parser.add_argument("--output-dir", type=str, default="data/mdf_inference_rollouts")
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy-device", type=str, default=None)
    parser.add_argument("--settle-seconds", type=float, default=0.5)
    parser.add_argument("--max-steps", type=int, default=220)
    parser.add_argument("--xy-jitter", type=float, default=0.05)
    parser.add_argument("--target-point-x", type=float, default=-0.7)
    parser.add_argument("--target-point-y", type=float, default=0.0)
    parser.add_argument("--target-point-z", type=float, default=0.685)
    parser.add_argument("--target-quat-w", type=float, default=0.70710678)
    parser.add_argument("--target-quat-x", type=float, default=0.0)
    parser.add_argument("--target-quat-y", type=float, default=0.0)
    parser.add_argument("--target-quat-z", type=float, default=0.70710678)
    parser.add_argument("--handoff-height-above-stack", type=float, default=0.05)
    parser.add_argument("--target-box-z", type=float, default=None)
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
    parser.add_argument("--grip-state", type=float, default=0.10)
    parser.add_argument(
        "--control-mode",
        type=str,
        default="policy_only",
        choices=["policy_only", "hybrid", "reference_only"],
        help="How to combine the diffusion policy with the collector-style structured controller.",
    )
    parser.add_argument(
        "--policy-blend-weight",
        type=float,
        default=0.20,
        help="In hybrid mode, weight on the policy action. 0=reference only, 1=policy only.",
    )
    parser.add_argument(
        "--reference-elevator-max-offset",
        type=float,
        default=0.01,
        help="Clamp the commanded elevator target around the structured reference by at most this amount.",
    )
    parser.add_argument(
        "--reference-arm-joint-max-offset",
        type=float,
        default=0.02,
        help="Clamp each arm joint target around the structured reference by at most this amount.",
    )
    parser.add_argument(
        "--guidance-source",
        type=str,
        default="estimate",
        choices=["estimate", "truth"],
        help="Whether structured guidance tracks the estimated or simulator-truth primary box pose.",
    )
    parser.add_argument("--elevator-min", type=float, default=-0.34)
    parser.add_argument("--elevator-max", type=float, default=0.24)
    parser.add_argument("--elevator-delta-limit", type=float, default=0.02)
    parser.add_argument("--arm-joint-delta-limit", type=float, default=0.05)
    parser.add_argument("--xy-gain", type=float, default=0.55)
    parser.add_argument("--z-gain", type=float, default=0.6)
    parser.add_argument("--xy-step-limit", type=float, default=0.004)
    parser.add_argument("--z-step-limit", type=float, default=0.004)
    parser.add_argument("--elevator-z-fraction", type=float, default=0.35)
    parser.add_argument("--arm-z-fraction", type=float, default=0.65)
    parser.add_argument("--elevator-z-sign", type=float, default=-1.0)
    parser.add_argument("--descent-slowdown-radius", type=float, default=0.05)
    parser.add_argument("--coupled-carry-squeeze-dist", type=float, default=0.02)
    parser.add_argument("--coupled-carry-lift-dist", type=float, default=0.015)
    parser.add_argument("--slip-position-threshold", type=float, default=0.03)
    parser.add_argument("--slip-z-drop-threshold", type=float, default=0.012)
    parser.add_argument("--slip-recovery-hold-steps", type=int, default=18)
    parser.add_argument("--slip-recovery-squeeze-multiplier", type=float, default=1.5)
    parser.add_argument("--slip-recovery-lift-multiplier", type=float, default=1.5)
    parser.add_argument("--success-xy-tol", type=float, default=0.01)
    parser.add_argument("--success-z-tol", type=float, default=0.01)
    parser.add_argument("--success-hold-steps", type=int, default=8)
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

from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.utils.math import subtract_frame_transforms
from rm65_stack_lab.envs.fuwei_stack import RLEnv, RLEnvCfg
from rm65_stack_lab.models.mdf_lite import MDFLite
from rm65_stack_lab.perception import DinoV2BoxEmbedder
from rm65_stack_lab.perception.dinov2_embedder import CropBox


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


def quat_normalize(quat_wxyz: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat_wxyz, dtype=np.float32)
    norm = float(np.linalg.norm(quat))
    if norm <= 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return quat / norm


def quat_conjugate(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in quat_wxyz]
    return np.array([w, -x, -y, -z], dtype=np.float32)


def quat_inverse(quat_wxyz: np.ndarray) -> np.ndarray:
    return quat_conjugate(quat_normalize(quat_wxyz))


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


def quat_angle_deg(lhs_wxyz: np.ndarray, rhs_wxyz: np.ndarray) -> float:
    lhs = quat_normalize(lhs_wxyz)
    rhs = quat_normalize(rhs_wxyz)
    dot = float(np.clip(np.abs(np.dot(lhs, rhs)), 0.0, 1.0))
    return float(np.degrees(2.0 * np.arccos(dot)))


def quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in quat_normalize(quat_wxyz)]
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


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

    box_root_pos = env.primary_box.data.root_pos_w[0].detach().cpu().numpy()
    box_quat_w = env.primary_box.data.root_quat_w[0].detach().cpu().numpy()
    box_rot = quat_wxyz_to_rotmat(box_quat_w)
    true_box_center_w = box_root_pos + box_rot @ CRATE_XY_LOCAL_CENTER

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


@dataclass
class CollectorControllerConfig:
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
    coupled_carry_squeeze_dist: float
    coupled_carry_lift_dist: float
    slip_position_threshold: float
    slip_z_drop_threshold: float
    slip_recovery_hold_steps: int
    slip_recovery_squeeze_multiplier: float
    slip_recovery_lift_multiplier: float


def pose_world_to_matrix(pose_world: np.ndarray) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = quat_wxyz_to_rotmat(pose_world[3:7])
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


@dataclass
class PoseEstimate:
    pose_world: np.ndarray
    confidence: float
    visible: bool
    label: str
    source: str = "vision"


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
    embedder: DinoV2BoxEmbedder | None,
) -> np.ndarray:
    if embedder is None:
        return np.zeros((0,), dtype=np.float32)
    image_shape = head_rgb.shape[:2]
    full_scene_crop = CropBox(x0=0, y0=0, x1=int(image_shape[1]), y1=int(image_shape[0]))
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
    target_crop = build_crop_box_from_pose(
        target_pose_world,
        camera_pose_world=camera_pose_world,
        intrinsics=intrinsics,
        image_shape=image_shape,
        local_corners=target_local_corners,
        margin_px=margin_px,
    )
    embeddings = embedder.encode_crops(head_rgb, [full_scene_crop, primary_crop, target_crop])
    return embeddings.reshape(-1).astype(np.float32)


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
) -> np.ndarray:
    image_shape = head_depth.shape[:2]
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
    target_crop = build_crop_box_from_pose(
        target_pose_world,
        camera_pose_world=camera_pose_world,
        intrinsics=intrinsics,
        image_shape=image_shape,
        local_corners=target_local_corners,
        margin_px=margin_px,
    )
    primary_mask = crop_box_to_mask(primary_crop, image_shape=image_shape)
    target_mask = crop_box_to_mask(target_crop, image_shape=image_shape)
    primary_points = backproject_mask_to_world_points(head_depth, primary_mask, camera_pose_world, intrinsics)
    target_points = backproject_mask_to_world_points(head_depth, target_mask, camera_pose_world, intrinsics)
    primary_sampled = _sample_points_fixed(primary_points, count=points_per_box, role_value=1.0)
    target_sampled = _sample_points_fixed(target_points, count=points_per_box, role_value=0.0)
    return np.concatenate([primary_sampled, target_sampled], axis=0).reshape(-1).astype(np.float32)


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
) -> np.ndarray:
    canvas = Image.fromarray(image.copy())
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

    _draw_crop_box(primary_crop_box, (255, 215, 0), "primary dino crop")
    _draw_crop_box(target_crop_box, (0, 255, 255), "target dino crop")
    _paste_crop_preview(target_crop_box, panel_top=48, color_rgb=(0, 255, 255), label="target crop")
    _paste_crop_preview(primary_crop_box, panel_top=188, color_rgb=(255, 215, 0), label="primary crop")
    draw.text((16, 16), f"Perception: {backend_name} | DINO crops", fill=(255, 255, 255))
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
        self.window = self._ui.Window("MDF Perception", width=900, height=720)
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
        self.latched_target_estimate: PoseEstimate | None = None
        self.latched_primary_estimate: PoseEstimate | None = None
        self.active_backend = self._resolve_backend()
        self.ui = RecognitionOverlayUI(
            enabled=(not bool(args.disable_perception_ui)) and (not bool(getattr(args, "headless", False)))
        )
        print(
            f"[Perception] requested={self.requested_backend} | active={self.active_backend} "
            f"| rgb_embed_backend={self.rgb_embed_backend}"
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
            pose[3:7] = quat_normalize(quat_multiply(np.array([np.cos(yaw_noise / 2.0), 0.0, 0.0, np.sin(yaw_noise / 2.0)], dtype=np.float32), pose[3:7]))
        return pose

    def estimate(
        self,
        *,
        primary_box_pose_world: np.ndarray,
        target_box_pose_world: np.ndarray,
        target_box_prior_pose_world: np.ndarray | None,
        head_rgb: torch.Tensor | None,
    ) -> tuple[PoseEstimate, PoseEstimate, np.ndarray, np.ndarray]:
        camera_pose_world = get_head_camera_pose_world(self.env)
        intrinsics = get_head_camera_intrinsics(self.env)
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
            )
            self.ui.update(
                overlay,
                status_text=(
                    f"primary={primary.source}:{primary.confidence:.2f} | target={target.source}:{target.confidence:.2f} "
                    f"| backend={self.active_backend}"
                ),
            )
        return primary, target, camera_pose_world, intrinsics


class JointTargetRuntime:
    """Applies the 13D collector action directly as absolute joint targets.

    This is intentionally different from the collector's auto IK controller.
    The diffusion model predicts the same 13D action layout that was recorded:
    ``[elevator, left_arm_joint_targets(6), right_arm_joint_targets(6)]``.
    """

    def __init__(self, env: RLEnv, *, elevator_delta_limit: float, arm_joint_delta_limit: float):
        self.env = env
        self.robot = env.robot
        self.device = env.device
        self.elevator_delta_limit = float(elevator_delta_limit)
        self.arm_joint_delta_limit = float(arm_joint_delta_limit)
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

    def apply_action(self, action: np.ndarray, *, grip_state: float) -> np.ndarray:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape[0] != 13:
            raise ValueError(f"Expected 13D action, got shape {action.shape}")

        current = self.current_joint_pos()
        applied = action.copy()

        if self.elevator_delta_limit > 0.0:
            applied[0] = np.clip(
                applied[0],
                current[0] - self.elevator_delta_limit,
                current[0] + self.elevator_delta_limit,
            )
        if self.arm_joint_delta_limit > 0.0:
            applied[1:7] = np.clip(
                applied[1:7],
                current[1:7] - self.arm_joint_delta_limit,
                current[1:7] + self.arm_joint_delta_limit,
            )
            applied[7:13] = np.clip(
                applied[7:13],
                current[7:13] - self.arm_joint_delta_limit,
                current[7:13] + self.arm_joint_delta_limit,
            )

        applied[0] = np.clip(applied[0], self._elevator_lower[0], self._elevator_upper[0])
        applied[1:7] = np.clip(applied[1:7], self._left_lower, self._left_upper)
        applied[7:13] = np.clip(applied[7:13], self._right_lower, self._right_upper)

        elevator_target = torch.as_tensor(applied[0:1], device=self.device, dtype=torch.float32).unsqueeze(0)
        left_target = torch.as_tensor(applied[1:7], device=self.device, dtype=torch.float32).unsqueeze(0)
        right_target = torch.as_tensor(applied[7:13], device=self.device, dtype=torch.float32).unsqueeze(0)

        self.robot.set_joint_position_target(elevator_target, joint_ids=self._elevator_joint_ids)
        self.robot.set_joint_position_target(left_target, joint_ids=self._left_arm_joint_ids)
        self.robot.set_joint_position_target(right_target, joint_ids=self._right_arm_joint_ids)
        self.env.set_gripper_state(grip_state, grip_state)
        return applied.astype(np.float32)

    def hold_current_targets(self, *, grip_state: float) -> np.ndarray:
        current = self.current_joint_pos()
        return self.apply_action(current, grip_state=grip_state)


class GuidedIKSolver:
    """Mirror the collector IK path so inference can reuse the same structured priors."""

    def __init__(self, env: RLEnv):
        self.env = env
        self.robot = env.robot
        self.device = env.device
        self._left_arm_joint_ids, _ = self.robot.find_joints(env.cfg.left_arm_joint_names)
        self._right_arm_joint_ids, _ = self.robot.find_joints(env.cfg.right_arm_joint_names)
        self._elevator_joint_ids, _ = self.robot.find_joints(env.cfg.elevator_joint_names)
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

    def get_current_ee_poses_body(self) -> tuple[np.ndarray, np.ndarray]:
        return self.env.get_current_ee_poses_body()

    def current_joint_pos(self) -> np.ndarray:
        joint_pos = self.robot.data.joint_pos[0]
        elevator = joint_pos[self._elevator_joint_ids].detach().cpu().numpy()
        left = joint_pos[self._left_arm_joint_ids].detach().cpu().numpy()
        right = joint_pos[self._right_arm_joint_ids].detach().cpu().numpy()
        return np.concatenate([elevator, left, right], axis=0).astype(np.float32)

    def _clamp_joint_delta(self, target: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        return current + torch.clamp(target - current, -self._max_joint_delta, self._max_joint_delta)

    def _clamp_workspace_body(self, target_pos_b: torch.Tensor) -> torch.Tensor:
        return torch.clamp(target_pos_b, self._workspace_rel_min, self._workspace_rel_max)

    def solve(
        self,
        left_target_b: np.ndarray,
        right_target_b: np.ndarray,
        *,
        elevator: float,
        grip_state: float,
        apply_targets: bool = False,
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

        action = np.zeros(13, dtype=np.float32)
        action[0] = elevator
        action[1:7] = left_joint_target[0].detach().cpu().numpy()
        action[7:13] = right_joint_target[0].detach().cpu().numpy()

        if apply_targets:
            elevator_target = torch.tensor([[elevator]], dtype=torch.float32, device=self.device)
            self.robot.set_joint_position_target(elevator_target, joint_ids=self._elevator_joint_ids)
            self.robot.set_joint_position_target(left_joint_target, joint_ids=self._left_arm_joint_ids)
            self.robot.set_joint_position_target(right_joint_target, joint_ids=self._right_arm_joint_ids)
            self.env.set_gripper_state(grip_state, grip_state)

        return action


class StructuredGuidanceController:
    def __init__(
        self,
        env: RLEnv,
        *,
        target_quat_wxyz: np.ndarray,
        controller_cfg: CollectorControllerConfig,
    ):
        self.env = env
        self.target_quat_wxyz = quat_normalize(target_quat_wxyz)
        self.controller_cfg = controller_cfg
        self.ik_solver = GuidedIKSolver(env)
        self.left_target_b: np.ndarray | None = None
        self.right_target_b: np.ndarray | None = None
        self.locked_left_quat: np.ndarray | None = None
        self.locked_right_quat: np.ndarray | None = None
        self.elevator_state = 0.0
        self.prev_box_to_midpoint_w: np.ndarray | None = None
        self.prev_box_center_z: float | None = None
        self.recovery_steps_remaining = 0

    def _box_center_world_from_pose(self, pose_world: np.ndarray) -> np.ndarray:
        rotation = quat_wxyz_to_rotmat(pose_world[3:7])
        return pose_world[:3].astype(np.float32) + rotation @ CRATE_XY_LOCAL_CENTER

    def _ee_midpoint_world(self) -> np.ndarray:
        left_pose_w, right_pose_w = self.env.get_current_ee_poses_world()
        return 0.5 * (left_pose_w[:3].astype(np.float32) + right_pose_w[:3].astype(np.float32))

    def reset(self):
        left_target_b, right_target_b = self.ik_solver.get_current_ee_poses_body()
        self.left_target_b = left_target_b.astype(np.float32)
        self.right_target_b = right_target_b.astype(np.float32)
        self.locked_left_quat, self.locked_right_quat = compute_locked_ee_body_quats_for_box_goal(
            self.env,
            self.target_quat_wxyz,
        )
        self.elevator_state = float(self.ik_solver.current_joint_pos()[0])
        box_center_w = self._box_center_world_from_pose(self.env.get_primary_box_pose_world())
        ee_midpoint_w = self._ee_midpoint_world()
        self.prev_box_to_midpoint_w = (box_center_w - ee_midpoint_w).astype(np.float32)
        self.prev_box_center_z = float(box_center_w[2])
        self.recovery_steps_remaining = 0

    def _recovery_active(self) -> bool:
        return self.recovery_steps_remaining > 0

    def observe_slip(self, primary_box_pose_world: np.ndarray) -> bool:
        box_center_w = self._box_center_world_from_pose(primary_box_pose_world)
        ee_midpoint_w = self._ee_midpoint_world()
        current_offset = (box_center_w - ee_midpoint_w).astype(np.float32)
        current_z = float(box_center_w[2])

        if self.prev_box_to_midpoint_w is None or self.prev_box_center_z is None:
            self.prev_box_to_midpoint_w = current_offset
            self.prev_box_center_z = current_z
            return False

        if self._recovery_active():
            self.prev_box_to_midpoint_w = current_offset
            self.prev_box_center_z = current_z
            return False

        offset_delta = float(np.linalg.norm(current_offset - self.prev_box_to_midpoint_w))
        z_drop = float(self.prev_box_center_z - current_z)

        slipped = (
            offset_delta > self.controller_cfg.slip_position_threshold
            or z_drop > self.controller_cfg.slip_z_drop_threshold
        )
        if slipped:
            self.recovery_steps_remaining = max(
                self.recovery_steps_remaining,
                int(self.controller_cfg.slip_recovery_hold_steps),
            )
        self.prev_box_to_midpoint_w = current_offset
        self.prev_box_center_z = current_z
        return slipped

    def _active_targets(self) -> tuple[np.ndarray, np.ndarray]:
        if self.left_target_b is None or self.right_target_b is None:
            raise RuntimeError("Structured guidance controller was not reset.")
        if self.locked_left_quat is None or self.locked_right_quat is None:
            raise RuntimeError("Structured guidance controller is missing locked wrist quaternions.")
        left_target_b = self.left_target_b.copy()
        right_target_b = self.right_target_b.copy()
        left_target_b[3:7] = self.locked_left_quat
        right_target_b[3:7] = self.locked_right_quat
        squeeze_dist = self.controller_cfg.coupled_carry_squeeze_dist
        lift_dist = self.controller_cfg.coupled_carry_lift_dist
        if self._recovery_active():
            squeeze_dist *= self.controller_cfg.slip_recovery_squeeze_multiplier
            lift_dist *= self.controller_cfg.slip_recovery_lift_multiplier
        return compute_coupled_carry_targets(
            self.env,
            left_target_b,
            right_target_b,
            squeeze_dist=squeeze_dist,
            lift_dist=lift_dist,
        )

    def hold_action(self, *, grip_state: float) -> np.ndarray:
        active_left_target_b, active_right_target_b = self._active_targets()
        return self.ik_solver.solve(
            active_left_target_b,
            active_right_target_b,
            elevator=self.elevator_state,
            grip_state=grip_state,
            apply_targets=False,
        )

    def tracking_action(
        self,
        *,
        primary_box_pose_world: np.ndarray,
        target_point_world: np.ndarray,
        grip_state: float,
    ) -> np.ndarray:
        if self.left_target_b is None or self.right_target_b is None:
            raise RuntimeError("Structured guidance controller was not reset.")

        if self._recovery_active():
            self.recovery_steps_remaining = max(self.recovery_steps_remaining - 1, 0)
            return self.hold_action(grip_state=grip_state)

        error_world = target_point_world.astype(np.float32) - primary_box_pose_world[:3].astype(np.float32)
        xy_norm = float(np.linalg.norm(error_world[:2]))

        root_quat_w = self.env.robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float32)
        rot_w_from_b = quat_wxyz_to_rotmat(root_quat_w)

        xy_step_world = np.clip(
            self.controller_cfg.xy_gain * error_world[:2],
            -self.controller_cfg.xy_step_limit,
            self.controller_cfg.xy_step_limit,
        )
        descent_gate = np.clip(
            1.0 - min(xy_norm, self.controller_cfg.descent_slowdown_radius) / max(self.controller_cfg.descent_slowdown_radius, 1e-6),
            0.2,
            1.0,
        )
        dz_total = float(
            np.clip(
                self.controller_cfg.z_gain * float(error_world[2]) * descent_gate,
                -self.controller_cfg.z_step_limit,
                self.controller_cfg.z_step_limit,
            )
        )
        arm_delta_world = np.array(
            [
                float(xy_step_world[0]),
                float(xy_step_world[1]),
                float(self.controller_cfg.arm_z_fraction * dz_total),
            ],
            dtype=np.float32,
        )
        arm_delta_body = rot_w_from_b.T @ arm_delta_world

        self.left_target_b[:3] += arm_delta_body
        self.right_target_b[:3] += arm_delta_body
        self.elevator_state = float(
            np.clip(
                self.elevator_state + self.controller_cfg.elevator_z_sign * self.controller_cfg.elevator_z_fraction * dz_total,
                self.controller_cfg.elevator_min,
                self.controller_cfg.elevator_max,
            )
        )

        active_left_target_b, active_right_target_b = self._active_targets()
        return self.ik_solver.solve(
            active_left_target_b,
            active_right_target_b,
            elevator=self.elevator_state,
            grip_state=grip_state,
            apply_targets=False,
        )


class MDFPolicy:
    """Loads the trained MDF-lite checkpoint and samples the action window.

    The model was trained on normalized full trajectory windows. Online, we only know:
    - the recent history of actor/box observations
    - the current perception estimate

    To stay close to the training layout, we build a full window as:
    - first ``history_steps`` slots: the real recent history
    - future ``prediction_horizon`` slots: repeat the latest observation as a placeholder

    We then perform diffusion only over the ``action`` modality while keeping the
    observed modalities fixed at diffusion step 0.
    """

    def __init__(self, checkpoint_path: Path, *, device: torch.device):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        cfg = checkpoint["config"]
        self.checkpoint_path = checkpoint_path
        self.cfg = cfg
        self.device = device
        self.modalities = list(checkpoint["dataset_modalities"])
        self.modality_dims = dict(checkpoint["dataset_modality_dims"])
        self.window_steps = int(checkpoint["dataset_window_steps"])
        self.history_steps = int(cfg["dataset"]["history_steps"])
        self.prediction_horizon = int(cfg["dataset"]["prediction_horizon"])
        self.diffusion_steps = int(cfg["training"]["diffusion_steps"])

        self.model = MDFLite.from_dims(
            modality_dims=self.modality_dims,
            window_steps=self.window_steps,
            diffusion_steps=self.diffusion_steps,
            model_dim=int(cfg["model"]["model_dim"]),
            encoder_hidden_dim=int(cfg["model"]["encoder_hidden_dim"]),
            decoder_hidden_dim=int(cfg["model"]["decoder_hidden_dim"]),
            num_layers=int(cfg["model"]["num_layers"]),
            num_heads=int(cfg["model"]["num_heads"]),
            dropout=float(cfg["model"]["dropout"]),
        ).to(device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.norm_stats: dict[str, dict[str, torch.Tensor]] = {}
        for modality, values in checkpoint["norm_stats"].items():
            self.norm_stats[modality] = {
                "mean": torch.as_tensor(values["mean"], device=device, dtype=torch.float32),
                "std": torch.as_tensor(values["std"], device=device, dtype=torch.float32),
            }

        required = {"actor_observation", "action"}
        missing = required.difference(self.modalities)
        if missing:
            raise ValueError(f"Checkpoint is missing required modalities: {sorted(missing)}")
        self.action_modality_idx = self.model.modality_to_idx["action"]
        self.condition_modalities = [name for name in self.modalities if name != "action"]
        self.execute_index = self.history_steps - 1

    def _normalize(self, modality: str, array: np.ndarray) -> torch.Tensor:
        stats = self.norm_stats[modality]
        tensor = torch.as_tensor(array, dtype=torch.float32, device=self.device)
        return (tensor - stats["mean"]) / stats["std"]

    def _denormalize(self, modality: str, tensor: torch.Tensor) -> torch.Tensor:
        stats = self.norm_stats[modality]
        return tensor * stats["std"] + stats["mean"]

    @torch.no_grad()
    def sample_action_window(self, *, observation_windows: dict[str, np.ndarray]) -> np.ndarray:
        missing = [name for name in self.condition_modalities if name not in observation_windows]
        if missing:
            raise ValueError(f"Missing conditioning windows for modalities: {missing}")
        encoded_observations: dict[str, torch.Tensor] = {}
        for modality in self.condition_modalities:
            window = observation_windows[modality]
            expected_shape = (self.window_steps, self.modality_dims[modality])
            if window.shape != expected_shape:
                raise ValueError(
                    f"{modality} window shape {window.shape} does not match {expected_shape}"
                )
            norm = self._normalize(modality, window).unsqueeze(0)
            encoded_observations[modality] = self.model.encoders[modality](norm)

        # Only the action modality is diffused at inference time.
        action_tokens = torch.randn(
            1,
            self.window_steps,
            self.model.model_dim,
            device=self.device,
            dtype=torch.float32,
        )

        for step in range(self.diffusion_steps, 0, -1):
            full_tokens = torch.zeros(
                1,
                self.window_steps,
                self.model.num_modalities,
                self.model.model_dim,
                device=self.device,
                dtype=torch.float32,
            )
            step_ids = torch.zeros(
                1,
                self.window_steps,
                self.model.num_modalities,
                device=self.device,
                dtype=torch.long,
            )
            for modality, encoded in encoded_observations.items():
                full_tokens[:, :, self.model.modality_to_idx[modality], :] = encoded
            full_tokens[:, :, self.action_modality_idx, :] = action_tokens
            step_ids[:, :, self.action_modality_idx] = step

            pred_noise = self.model.forward_tokens(full_tokens, step_ids)[:, :, self.action_modality_idx, :]
            sqrt_ab_t = self.model.sqrt_alpha_bars[step]
            sqrt_omb_t = self.model.sqrt_one_minus_alpha_bars[step]
            x0_action = (action_tokens - sqrt_omb_t * pred_noise) / torch.clamp(sqrt_ab_t, min=1e-6)

            if step > 1:
                sqrt_ab_prev = self.model.sqrt_alpha_bars[step - 1]
                sqrt_omb_prev = self.model.sqrt_one_minus_alpha_bars[step - 1]
                # DDIM-style deterministic update. The observations stay fixed at t=0,
                # and only the action tokens march backward through diffusion time.
                action_tokens = sqrt_ab_prev * x0_action + sqrt_omb_prev * pred_noise
            else:
                action_tokens = x0_action

        clean_tokens = torch.zeros(
            1,
            self.window_steps,
            self.model.num_modalities,
            self.model.model_dim,
            device=self.device,
            dtype=torch.float32,
        )
        for modality, encoded in encoded_observations.items():
            clean_tokens[:, :, self.model.modality_to_idx[modality], :] = encoded
        clean_tokens[:, :, self.action_modality_idx, :] = action_tokens
        decoded = self.model.decode_tokens(clean_tokens)
        action_window = self._denormalize("action", decoded["action"])[0]
        return action_window.detach().cpu().numpy().astype(np.float32)


class InferenceRolloutWriter:
    def __init__(self, episode_dir: Path):
        self.episode_dir = episode_dir
        self.episode_dir.mkdir(parents=True, exist_ok=True)
        self.timestamps = []
        self.actor_observation = []
        self.target_box_observation = []
        self.estimated_box_observation = []
        self.rgb_embedding = []
        self.partial_depth_or_point_cloud = []
        self.predicted_action_window = []
        self.applied_action = []
        self.primary_box_pose_world = []
        self.target_box_pose_world = []
        self.primary_box_pose_est_world = []
        self.target_box_pose_est_world = []
        self.primary_box_est_confidence = []
        self.target_box_est_confidence = []
        self.target_point_world = []
        self.phase = []
        self.success = []

    def add(
        self,
        *,
        timestamp: float,
        actor_observation: np.ndarray,
        target_box_observation: np.ndarray | None,
        estimated_box_observation: np.ndarray | None,
        rgb_embedding: np.ndarray,
        partial_depth_or_point_cloud: np.ndarray,
        predicted_action_window: np.ndarray,
        applied_action: np.ndarray,
        primary_box_pose_world: np.ndarray,
        target_box_pose_world: np.ndarray,
        primary_box_pose_est_world: np.ndarray,
        target_box_pose_est_world: np.ndarray,
        primary_box_est_confidence: float,
        target_box_est_confidence: float,
        target_point_world: np.ndarray,
        phase: int,
        success: bool,
    ):
        self.timestamps.append(float(timestamp))
        self.actor_observation.append(actor_observation.astype(np.float32).copy())
        if target_box_observation is not None:
            self.target_box_observation.append(target_box_observation.astype(np.float32).copy())
        if estimated_box_observation is not None:
            self.estimated_box_observation.append(estimated_box_observation.astype(np.float32).copy())
        self.rgb_embedding.append(rgb_embedding.astype(np.float32).copy())
        self.partial_depth_or_point_cloud.append(partial_depth_or_point_cloud.astype(np.float32).copy())
        self.predicted_action_window.append(predicted_action_window.astype(np.float32).copy())
        self.applied_action.append(applied_action.astype(np.float32).copy())
        self.primary_box_pose_world.append(primary_box_pose_world.astype(np.float32).copy())
        self.target_box_pose_world.append(target_box_pose_world.astype(np.float32).copy())
        self.primary_box_pose_est_world.append(primary_box_pose_est_world.astype(np.float32).copy())
        self.target_box_pose_est_world.append(target_box_pose_est_world.astype(np.float32).copy())
        self.primary_box_est_confidence.append(float(primary_box_est_confidence))
        self.target_box_est_confidence.append(float(target_box_est_confidence))
        self.target_point_world.append(target_point_world.astype(np.float32).copy())
        self.phase.append(int(phase))
        self.success.append(bool(success))

    def finalize(self, metadata: dict):
        np.save(self.episode_dir / "timestamps.npy", np.asarray(self.timestamps, dtype=np.float32))
        np.save(self.episode_dir / "actor_observation.npy", np.asarray(self.actor_observation, dtype=np.float32))
        if self.target_box_observation:
            np.save(self.episode_dir / "target_box_observation.npy", np.asarray(self.target_box_observation, dtype=np.float32))
        if self.estimated_box_observation:
            np.save(self.episode_dir / "estimated_box_observation.npy", np.asarray(self.estimated_box_observation, dtype=np.float32))
        np.save(self.episode_dir / "rgb_embedding.npy", np.asarray(self.rgb_embedding, dtype=np.float32))
        np.save(
            self.episode_dir / "partial_depth_or_point_cloud.npy",
            np.asarray(self.partial_depth_or_point_cloud, dtype=np.float32),
        )
        np.save(self.episode_dir / "predicted_action_window.npy", np.asarray(self.predicted_action_window, dtype=np.float32))
        np.save(self.episode_dir / "applied_action.npy", np.asarray(self.applied_action, dtype=np.float32))
        np.save(self.episode_dir / "primary_box_pose_world.npy", np.asarray(self.primary_box_pose_world, dtype=np.float32))
        np.save(self.episode_dir / "target_box_pose_world.npy", np.asarray(self.target_box_pose_world, dtype=np.float32))
        np.save(self.episode_dir / "primary_box_pose_est_world.npy", np.asarray(self.primary_box_pose_est_world, dtype=np.float32))
        np.save(self.episode_dir / "target_box_pose_est_world.npy", np.asarray(self.target_box_pose_est_world, dtype=np.float32))
        np.save(self.episode_dir / "primary_box_est_confidence.npy", np.asarray(self.primary_box_est_confidence, dtype=np.float32))
        np.save(self.episode_dir / "target_box_est_confidence.npy", np.asarray(self.target_box_est_confidence, dtype=np.float32))
        np.save(self.episode_dir / "target_point_world.npy", np.asarray(self.target_point_world, dtype=np.float32))
        np.save(self.episode_dir / "phase.npy", np.asarray(self.phase, dtype=np.int32))
        np.save(self.episode_dir / "success.npy", np.asarray(self.success, dtype=np.bool_))
        with open(self.episode_dir / "metadata.json", "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)


def build_actor_observation(
    *,
    joint_pos: np.ndarray,
    ee_pose_body: np.ndarray,
    prev_action: np.ndarray,
    joint_torque: np.ndarray,
) -> np.ndarray:
    """Rebuild the exact collector-side actor observation layout.

    This must stay aligned with:
    - collect_diffusion_demos.py -> EpisodeWriter.add()
    - training/mdf_dataset.py -> actor_observation modality
    """
    body_elevation = np.array([joint_pos[0]], dtype=np.float32)
    return np.concatenate(
        [joint_pos, ee_pose_body, body_elevation, prev_action, joint_torque],
        axis=0,
    ).astype(np.float32)


def build_estimated_box_observation(
    *,
    primary_estimate: PoseEstimate,
    target_estimate: PoseEstimate,
) -> np.ndarray:
    """Rebuild the derived perception input used during MDF training.

    This mirrors ``training/mdf_dataset.py``:
    estimated_box_observation =
        [primary_box_pose_est_world, primary_box_est_confidence,
         target_box_pose_est_world, target_box_est_confidence]
    """
    return np.concatenate(
        [
            primary_estimate.pose_world.astype(np.float32),
            np.array([primary_estimate.confidence], dtype=np.float32),
            target_estimate.pose_world.astype(np.float32),
            np.array([target_estimate.confidence], dtype=np.float32),
        ],
        axis=0,
    ).astype(np.float32)


def build_target_box_observation(
    *,
    target_estimate: PoseEstimate,
) -> np.ndarray:
    """Rebuild the target-only structured state used by the current MDF config."""
    return np.concatenate(
        [
            target_estimate.pose_world.astype(np.float32),
            np.array([target_estimate.confidence], dtype=np.float32),
        ],
        axis=0,
    ).astype(np.float32)


def build_condition_window(history: deque[np.ndarray], *, history_steps: int, prediction_horizon: int) -> np.ndarray:
    if not history:
        raise ValueError("History is empty.")
    history_list = [item.astype(np.float32).copy() for item in history]
    if len(history_list) >= history_steps:
        observed = history_list[-history_steps:]
    else:
        observed = [history_list[0].copy() for _ in range(history_steps - len(history_list))] + history_list

    # At rollout time the future observations are not available yet. We repeat the
    # latest real observation as a simple placeholder so the model still receives
    # the full time window shape it saw during training.
    future = [observed[-1].copy() for _ in range(prediction_horizon)]
    return np.stack(observed + future, axis=0).astype(np.float32)


def compute_phase(error_xyz: np.ndarray) -> int:
    xy_norm = float(np.linalg.norm(error_xyz[:2]))
    z_err = float(error_xyz[2])
    if xy_norm > 0.02:
        return 0
    if abs(z_err) > 0.03:
        return 1
    return 2


def step_simulation(env: RLEnv, dt: float, *, render: bool, app_update: bool):
    env.scene.write_data_to_sim()
    env.sim.step()
    env.scene.update(dt)
    if render:
        env.sim.render()
    if app_update:
        simulation_app.update()


def find_fallback_checkpoint_paths() -> list[Path]:
    """Return candidate MDF checkpoints ordered by recency.

    We search the common persistent location first, then temporary smoke-run outputs.
    This makes the script friendlier when the user trained a quick model into ``/tmp``
    before saving a longer run into ``checkpoints/``.
    """
    patterns = [
        str(REPO_ROOT / "checkpoints" / "**" / "best.pt"),
        "/tmp/mdf*/best.pt",
        "/tmp/mdf_*/best.pt",
        "/tmp/*mdf*/best.pt",
    ]
    discovered: list[Path] = []
    for pattern in patterns:
        discovered.extend(Path(path).resolve() for path in glob.glob(pattern, recursive=True) if Path(path).is_file())

    unique: dict[str, Path] = {}
    for path in discovered:
        unique[str(path.resolve())] = path.resolve()
    return sorted(unique.values(), key=lambda path: path.stat().st_mtime, reverse=True)


def resolve_checkpoint_path(requested_path: str) -> Path:
    checkpoint_path = Path(requested_path)
    if not checkpoint_path.is_absolute():
        checkpoint_path = (REPO_ROOT / checkpoint_path).resolve()
    if checkpoint_path.exists():
        return checkpoint_path

    fallback_paths = find_fallback_checkpoint_paths()
    if fallback_paths:
        print(
            f"[Inference] Requested checkpoint not found: {checkpoint_path}\n"
            f"[Inference] Falling back to most recent available checkpoint: {fallback_paths[0]}",
            flush=True,
        )
        return fallback_paths[0]

    fallback_hint = (
        "No MDF checkpoint could be found.\n"
        "Expected something like:\n"
        f"  - {REPO_ROOT / 'checkpoints' / 'mdf_smoke' / 'best.pt'}\n"
        "or pass one explicitly with:\n"
        "  python3 scripts/run_mdf_inference.py --checkpoint /path/to/best.pt"
    )
    raise FileNotFoundError(f"{fallback_hint}\nRequested path: {checkpoint_path}")


def main() -> int:
    args = CLI_ARGS
    checkpoint_path = resolve_checkpoint_path(args.checkpoint)

    output_root = (REPO_ROOT / args.output_dir).resolve() if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.policy_device or ("cuda" if torch.cuda.is_available() else "cpu"))
    policy = MDFPolicy(checkpoint_path, device=device)
    print(
        f"[Inference] checkpoint={checkpoint_path} | device={device} "
        f"| history={policy.history_steps} | horizon={policy.prediction_horizon} | window={policy.window_steps}"
    )

    rng = np.random.default_rng(int(args.seed))
    cfg = RLEnvCfg()
    cfg.decimation = 1
    cfg.sim.render_interval = 1
    cfg.teleop_mode = True
    cfg.episode_length_s = max(cfg.episode_length_s, 60.0)
    if hasattr(cfg, "seed"):
        cfg.seed = int(args.seed)
    env = RLEnv(cfg)
    runtime = JointTargetRuntime(
        env,
        elevator_delta_limit=float(args.elevator_delta_limit),
        arm_joint_delta_limit=float(args.arm_joint_delta_limit),
    )
    perception = PerceptionPipeline(env, args)
    rgb_embedder = maybe_build_dinov2_embedder(args) if "rgb_embedding" in policy.condition_modalities else None
    use_pointcloud_branch = (
        "partial_depth_or_point_cloud" in policy.condition_modalities and int(args.pointcloud_points_per_box) > 0
    )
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
    control_mode = str(args.control_mode)
    if control_mode != "policy_only":
        print(
            f"[Inference] WARNING: control_mode={control_mode} uses the structured reference controller "
            "and is not pure policy deployment.",
            flush=True,
        )
    policy_blend_weight = float(np.clip(float(args.policy_blend_weight), 0.0, 1.0))
    reference_elevator_max_offset = max(float(args.reference_elevator_max_offset), 0.0)
    reference_arm_joint_max_offset = max(float(args.reference_arm_joint_max_offset), 0.0)
    controller_cfg = CollectorControllerConfig(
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
        coupled_carry_squeeze_dist=float(args.coupled_carry_squeeze_dist),
        coupled_carry_lift_dist=float(args.coupled_carry_lift_dist),
        slip_position_threshold=float(args.slip_position_threshold),
        slip_z_drop_threshold=float(args.slip_z_drop_threshold),
        slip_recovery_hold_steps=int(args.slip_recovery_hold_steps),
        slip_recovery_squeeze_multiplier=float(args.slip_recovery_squeeze_multiplier),
        slip_recovery_lift_multiplier=float(args.slip_recovery_lift_multiplier),
    )
    structured_guidance = (
        StructuredGuidanceController(
            env,
            target_quat_wxyz=target_quat_wxyz,
            controller_cfg=controller_cfg,
        )
        if control_mode != "policy_only"
        else None
    )

    try:
        for episode_idx in range(int(args.num_episodes)):
            if not simulation_app.is_running():
                break

            episode_name = f"episode_{episode_idx:05d}"
            episode_dir = output_root / episode_name
            writer = InferenceRolloutWriter(episode_dir)

            env.reset()
            perception.reset()
            if structured_guidance is not None:
                structured_guidance.reset()

            jitter_xy = rng.uniform(-float(args.xy_jitter), float(args.xy_jitter), size=2).astype(np.float32)
            target_box_position = (
                float(args.target_point_x + jitter_xy[0]),
                float(args.target_point_y + jitter_xy[1]),
                float(target_box_z),
            )
            final_stack_target = np.array(
                [
                    float(args.target_point_x + jitter_xy[0]),
                    float(args.target_point_y + jitter_xy[1]),
                    float(args.target_point_z),
                ],
                dtype=np.float32,
            )
            target_point = final_stack_target.copy()
            target_point[2] += float(args.handoff_height_above_stack)
            env.place_secondary_box_on_table(position=target_box_position, quat=tuple(float(v) for v in target_quat_wxyz))
            target_box_prior_pose_world = np.concatenate(
                [
                    np.asarray(target_box_position, dtype=np.float32),
                    target_quat_wxyz.astype(np.float32),
                ],
                axis=0,
            )
            if structured_guidance is not None:
                structured_guidance.reset()
                settle_hold_action = structured_guidance.hold_action(grip_state=float(args.grip_state))
            else:
                settle_hold_action = runtime.current_joint_pos().astype(np.float32)

            settle_steps = max(0, int(round(float(args.settle_seconds) / max(dt, 1e-6))))
            print(
                f"[Inference] {episode_name} start | dir={episode_dir} | settle_steps={settle_steps} "
                f"| handoff_point=({target_point[0]:+.3f}, {target_point[1]:+.3f}, {target_point[2]:+.3f}) "
                f"| checkpoint={checkpoint_path.name} | control_mode={control_mode}",
                flush=True,
            )

            settle_render = not bool(getattr(args, "headless", False))
            for settle_idx in range(settle_steps):
                runtime.apply_action(settle_hold_action, grip_state=float(args.grip_state))
                step_simulation(
                    env,
                    dt,
                    render=settle_render,
                    app_update=settle_render,
                )
                idx = settle_idx + 1
                if idx == 1 or idx == settle_steps or idx % max(int(args.settle_log_every), 1) == 0:
                    print(f"[Inference] {episode_name} settling {idx}/{settle_steps}", flush=True)
            print(f"[Inference] {episode_name} settle complete", flush=True)

            condition_histories: dict[str, deque[np.ndarray]] = {
                modality: deque(maxlen=policy.history_steps) for modality in policy.condition_modalities
            }
            prev_action = np.zeros(13, dtype=np.float32)
            success_counter = 0
            episode_success = False
            final_error = None

            for step in range(int(args.max_steps)):
                joint_pos = runtime.current_joint_pos()
                joint_torque = runtime.current_efforts()
                left_pose_b, right_pose_b = env.get_current_ee_poses_body()
                ee_pose_body = np.concatenate([left_pose_b, right_pose_b], axis=0).astype(np.float32)
                actor_observation = build_actor_observation(
                    joint_pos=joint_pos,
                    ee_pose_body=ee_pose_body,
                    prev_action=prev_action,
                    joint_torque=joint_torque,
                )

                primary_box_pose_world = env.get_primary_box_pose_world()
                target_box_pose_world = env.get_secondary_box_pose_world()
                error_world = target_point - primary_box_pose_world[:3]
                final_error = error_world.copy()

                xy_norm = float(np.linalg.norm(error_world[:2]))
                if xy_norm < float(args.success_xy_tol) and abs(float(error_world[2])) < float(args.success_z_tol):
                    success_counter += 1
                else:
                    success_counter = 0
                episode_success = success_counter >= int(args.success_hold_steps)
                phase = compute_phase(error_world)

                need_head_rgb = perception.ui.enabled or rgb_embedder is not None
                need_head_depth = use_pointcloud_branch
                head_rgb_tensor = env.get_rgb(0) if need_head_rgb else None
                head_depth_tensor = env.get_depth(0) if need_head_depth else None

                primary_estimate, target_estimate, head_camera_pose_world, head_camera_intrinsics = perception.estimate(
                    primary_box_pose_world=primary_box_pose_world,
                    target_box_pose_world=target_box_pose_world,
                    target_box_prior_pose_world=target_box_prior_pose_world,
                    head_rgb=head_rgb_tensor,
                )
                left_grasp_center_w, right_grasp_center_w = env.get_current_grasp_centers_world()
                estimated_box_observation = (
                    build_estimated_box_observation(
                        primary_estimate=primary_estimate,
                        target_estimate=target_estimate,
                    )
                    if "estimated_box_observation" in policy.condition_modalities
                    else None
                )
                target_box_observation = (
                    build_target_box_observation(
                        target_estimate=target_estimate,
                    )
                    if "target_box_observation" in policy.condition_modalities
                    else None
                )
                head_rgb_np = tensor_to_uint8_image(head_rgb_tensor) if head_rgb_tensor is not None else None
                head_depth_np = (
                    np.asarray(head_depth_tensor.detach().cpu().numpy(), dtype=np.float32).squeeze()
                    if head_depth_tensor is not None
                    else None
                )
                rgb_embedding = build_rgb_embedding(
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
                    embedder=rgb_embedder,
                ) if head_rgb_np is not None and rgb_embedder is not None else np.zeros((0,), dtype=np.float32)
                pointcloud_observation = build_pointcloud_observation(
                    head_depth=head_depth_np,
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
                    points_per_box=int(args.pointcloud_points_per_box),
                ) if (use_pointcloud_branch and head_depth_np is not None) else np.zeros((0,), dtype=np.float32)

                observation_values = {
                    "actor_observation": actor_observation,
                    "rgb_embedding": rgb_embedding,
                    "partial_depth_or_point_cloud": pointcloud_observation,
                }
                if target_box_observation is not None:
                    observation_values["target_box_observation"] = target_box_observation
                if estimated_box_observation is not None:
                    observation_values["estimated_box_observation"] = estimated_box_observation
                observation_windows: dict[str, np.ndarray] = {}
                for modality, history in condition_histories.items():
                    history.append(observation_values[modality])
                    observation_windows[modality] = build_condition_window(
                        history,
                        history_steps=policy.history_steps,
                        prediction_horizon=policy.prediction_horizon,
                    )
                predicted_action_window = policy.sample_action_window(
                    observation_windows=observation_windows,
                )
                # We execute the action aligned with the last *real* history slot.
                # The future horizon exists only as conditioning context / rollout plan.
                raw_action = predicted_action_window[policy.execute_index]
                reference_action = None
                slip_detected = False
                if structured_guidance is not None:
                    slip_detected = structured_guidance.observe_slip(primary_box_pose_world)
                    guidance_pose_world = (
                        primary_estimate.pose_world
                        if str(args.guidance_source) == "estimate"
                        else primary_box_pose_world
                    )
                    reference_action = structured_guidance.tracking_action(
                        primary_box_pose_world=guidance_pose_world,
                        target_point_world=target_point,
                        grip_state=float(args.grip_state),
                    )

                if control_mode == "policy_only":
                    commanded_action = raw_action
                elif control_mode == "reference_only":
                    if reference_action is None:
                        raise RuntimeError("Reference-only mode requires structured guidance.")
                    commanded_action = reference_action
                else:
                    if reference_action is None:
                        raise RuntimeError("Hybrid mode requires structured guidance.")
                    commanded_action = (
                        policy_blend_weight * raw_action.astype(np.float32)
                        + (1.0 - policy_blend_weight) * reference_action.astype(np.float32)
                    ).astype(np.float32)
                    if reference_elevator_max_offset > 0.0:
                        commanded_action[0] = np.clip(
                            commanded_action[0],
                            reference_action[0] - reference_elevator_max_offset,
                            reference_action[0] + reference_elevator_max_offset,
                        )
                    if reference_arm_joint_max_offset > 0.0:
                        commanded_action[1:7] = np.clip(
                            commanded_action[1:7],
                            reference_action[1:7] - reference_arm_joint_max_offset,
                            reference_action[1:7] + reference_arm_joint_max_offset,
                        )
                        commanded_action[7:13] = np.clip(
                            commanded_action[7:13],
                            reference_action[7:13] - reference_arm_joint_max_offset,
                            reference_action[7:13] + reference_arm_joint_max_offset,
                        )
                    if slip_detected:
                        commanded_action = reference_action.astype(np.float32)

                applied_action = runtime.apply_action(commanded_action, grip_state=float(args.grip_state))

                writer.add(
                    timestamp=float(step * dt),
                    actor_observation=actor_observation,
                    target_box_observation=target_box_observation,
                    estimated_box_observation=estimated_box_observation,
                    rgb_embedding=rgb_embedding,
                    partial_depth_or_point_cloud=pointcloud_observation,
                    predicted_action_window=predicted_action_window,
                    applied_action=applied_action,
                    primary_box_pose_world=primary_box_pose_world,
                    target_box_pose_world=target_box_pose_world,
                    primary_box_pose_est_world=primary_estimate.pose_world,
                    target_box_pose_est_world=target_estimate.pose_world,
                    primary_box_est_confidence=primary_estimate.confidence,
                    target_box_est_confidence=target_estimate.confidence,
                    target_point_world=target_point,
                    phase=phase,
                    success=episode_success,
                )

                step_simulation(env, dt, render=True, app_update=True)
                prev_action = applied_action.copy()

                log_every = max(int(args.log_every), 1)
                if step == 0 or episode_success or (step + 1) % log_every == 0:
                    print(
                        f"[Inference] {episode_name} step={step + 1}/{int(args.max_steps)} "
                        f"| phase={phase} | xy_err={xy_norm:.4f} | z_err={float(error_world[2]):+.4f} "
                        f"| primary_conf={primary_estimate.confidence:.2f} | target_conf={target_estimate.confidence:.2f} "
                        f"| elev={applied_action[0]:+.3f} | mode={control_mode}"
                        f"{' | slip_recovery=ON' if slip_detected else ''}",
                        flush=True,
                    )
                if episode_success:
                    break

            metadata = {
                "episode_name": episode_name,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "success": bool(episode_success),
                "num_steps": len(writer.applied_action),
                "seed": int(args.seed),
                "checkpoint": str(checkpoint_path),
                "history_steps": policy.history_steps,
                "prediction_horizon": policy.prediction_horizon,
                "window_steps": policy.window_steps,
                "execute_index": policy.execute_index,
                "conditioning_modalities": list(policy.condition_modalities),
                "control_mode": control_mode,
                "policy_blend_weight": policy_blend_weight,
                "guidance_source": str(args.guidance_source),
                "reference_elevator_max_offset": reference_elevator_max_offset,
                "reference_arm_joint_max_offset": reference_arm_joint_max_offset,
                "sampled_target_offset_xy": jitter_xy.tolist(),
                "target_box_position": list(target_box_position),
                "target_quat_world": target_quat_wxyz.tolist(),
                "target_point_world": target_point.tolist(),
                "final_stack_target_world": final_stack_target.tolist(),
                "handoff_height_above_stack": float(args.handoff_height_above_stack),
                "final_error_world": None if final_error is None else final_error.astype(np.float32).tolist(),
                "collector_guidance_controller": {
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
                    "slip_position_threshold": controller_cfg.slip_position_threshold,
                    "slip_z_drop_threshold": controller_cfg.slip_z_drop_threshold,
                    "slip_recovery_hold_steps": controller_cfg.slip_recovery_hold_steps,
                    "slip_recovery_squeeze_multiplier": controller_cfg.slip_recovery_squeeze_multiplier,
                    "slip_recovery_lift_multiplier": controller_cfg.slip_recovery_lift_multiplier,
                },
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
                    "rgb_embedding_dim": None if rgb_embedder is None else int(rgb_embedder.feature_dim * 3),
                    "pointcloud_points_per_box": int(args.pointcloud_points_per_box),
                    "pointcloud_crop_margin": int(args.pointcloud_crop_margin),
                    "pointcloud_observation_dim": int(2 * int(args.pointcloud_points_per_box) * 4),
                    "perception_pos_noise_std": perception.pos_noise_std,
                    "perception_yaw_noise_deg": perception.yaw_noise_deg,
                },
                "observation_layout": {
                    "actor_observation": [
                        "joint_pos(13)",
                        "ee_pose_body(14)",
                        "body_elevation(1)",
                        "prev_action(13)",
                        "joint_torque(13)",
                    ],
                    "rgb_embedding": "concat(full_scene_dinov2, primary_dinov2, target_dinov2)",
                    "partial_depth_or_point_cloud": "concat(primary_points_xyzr, target_points_xyzr) sampled from the same RGB crop ROIs",
                    "applied_action": "elevator(1)+left_arm_joint_targets(6)+right_arm_joint_targets(6)",
                },
                "notes": (
                    "Future actor/box slots in the conditioning window were filled by repeating the latest "
                    "observed state, and the action executed each step is the one aligned with the last "
                    "real history slot."
                ),
            }
            writer.finalize(metadata)
            print(
                f"[Inference] {episode_name} | success={episode_success} | steps={len(writer.applied_action)} "
                f"| target_offset=({jitter_xy[0]:+.3f}, {jitter_xy[1]:+.3f}) | saved={episode_dir}",
                flush=True,
            )
    finally:
        env.close()
        simulation_app.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
