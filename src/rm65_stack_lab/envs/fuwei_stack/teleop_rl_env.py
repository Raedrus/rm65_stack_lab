from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation as R

from isaaclab.app import AppLauncher


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Keyboard teleop for RLEnv using dual-arm IK.")
    parser.add_argument("--save_dir", type=str, default="data/teleop_rl_env")
    parser.add_argument("--disable_camera_monitor", action="store_true")
    parser.add_argument("--depth_max_dist", type=float, default=1.5)
    parser.add_argument("--camera_subsample", type=int, default=1)
    parser.add_argument("--place_primary_box", action="store_true")
    parser.add_argument("--primary_box_x", type=float, default=None)
    parser.add_argument("--primary_box_y", type=float, default=None)
    parser.add_argument("--primary_box_z", type=float, default=None)
    parser.add_argument("--place_primary_between_ee", action="store_true")
    parser.add_argument("--primary_y_offset", type=float, default=None)
    parser.add_argument("--primary_z_offset", type=float, default=None)
    AppLauncher.add_app_launcher_args(parser)
    return parser


_PARSER = _build_arg_parser()
_CLI_ARGS = _PARSER.parse_args()
if hasattr(_CLI_ARGS, "enable_cameras"):
    _CLI_ARGS.enable_cameras = True
if hasattr(_CLI_ARGS, "headless") and _CLI_ARGS.headless is None:
    _CLI_ARGS.headless = False
_APP_LAUNCHER = AppLauncher(_CLI_ARGS)
simulation_app = _APP_LAUNCHER.app

try:
    import matplotlib
except ImportError:
    matplotlib = None

from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.utils.math import subtract_frame_transforms

try:
    from .rl_env import RLEnv
    from .rl_env_cfg import RLEnvCfg
except ImportError:
    from rl_env import RLEnv
    from rl_env_cfg import RLEnvCfg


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


def resolve_primary_box_position(env: "RLEnv", args: argparse.Namespace) -> tuple[float, float, float]:
    x, y, z = [float(value) for value in env.cfg.primary_box_init_pos]
    if args.primary_box_x is not None:
        x = float(args.primary_box_x)
    if args.primary_box_y is not None:
        y = float(args.primary_box_y)
    elif args.primary_y_offset is not None:
        y += float(args.primary_y_offset)
    if args.primary_box_z is not None:
        z = float(args.primary_box_z)
    elif args.primary_z_offset is not None:
        z += float(args.primary_z_offset)
    return (x, y, z)


def save_initial_pose_to_config(env: "RLEnv", cfg_path: Path) -> bool:
    try:
        joint_pos = env.robot.data.joint_pos[0].detach().cpu().numpy()
        joint_names = env.robot.joint_names
        joint_pos_dict = {name: float(joint_pos[i]) for i, name in enumerate(joint_names)}

        print("\n" + "=" * 72)
        print("Saving Current Joint Pose To RL Startup Config")
        print("=" * 72)
        for name in (
            "elevator_joint",
            "head_pitch_joint",
            "left_arm_joint1",
            "left_arm_joint2",
            "left_arm_joint3",
            "left_arm_joint4",
            "left_arm_joint5",
            "left_arm_joint6",
            "right_arm_joint1",
            "right_arm_joint2",
            "right_arm_joint3",
            "right_arm_joint4",
            "right_arm_joint5",
            "right_arm_joint6",
        ):
            print(f"  {name}: {joint_pos_dict.get(name, 0.0):.6f}")

        content = cfg_path.read_text(encoding="utf-8")
        new_lines = [
            "RL_ROBOT_INIT_JOINT_POS = {",
            f'    "elevator_joint": {joint_pos_dict.get("elevator_joint", 0.0):.6f},',
            f'    "head_pitch_joint": {joint_pos_dict.get("head_pitch_joint", 0.0):.6f},',
            '    # 左臂初始姿态 (left_arm_joint1~6)',
            f'    "left_arm_joint1": {joint_pos_dict.get("left_arm_joint1", 0.0):.6f},',
            f'    "left_arm_joint2": {joint_pos_dict.get("left_arm_joint2", 0.0):.6f},',
            f'    "left_arm_joint3": {joint_pos_dict.get("left_arm_joint3", 0.0):.6f},',
            f'    "left_arm_joint4": {joint_pos_dict.get("left_arm_joint4", 0.0):.6f},',
            f'    "left_arm_joint5": {joint_pos_dict.get("left_arm_joint5", 0.0):.6f},',
            f'    "left_arm_joint6": {joint_pos_dict.get("left_arm_joint6", 0.0):.6f},',
            '    # 右臂初始姿态 (right_arm_joint1~6)',
            f'    "right_arm_joint1": {joint_pos_dict.get("right_arm_joint1", 0.0):.6f},',
            f'    "right_arm_joint2": {joint_pos_dict.get("right_arm_joint2", 0.0):.6f},',
            f'    "right_arm_joint3": {joint_pos_dict.get("right_arm_joint3", 0.0):.6f},',
            f'    "right_arm_joint4": {joint_pos_dict.get("right_arm_joint4", 0.0):.6f},',
            f'    "right_arm_joint5": {joint_pos_dict.get("right_arm_joint5", 0.0):.6f},',
            f'    "right_arm_joint6": {joint_pos_dict.get("right_arm_joint6", 0.0):.6f},',
            "}",
        ]
        new_block = "\n".join(new_lines)

        import re

        pattern = r"RL_ROBOT_INIT_JOINT_POS = \{.*?\n\}"
        if re.search(pattern, content, flags=re.DOTALL) is None:
            print(f"[Teleop] Couldn't find RL_ROBOT_INIT_JOINT_POS in {cfg_path}")
            return False

        cfg_path.write_text(re.sub(pattern, new_block, content, count=1, flags=re.DOTALL), encoding="utf-8")
        print("=" * 72)
        print(f"[Teleop] Saved startup pose to {cfg_path}")
        print("[Teleop] Restart the environment to use the new initial joint pose.")
        print("=" * 72 + "\n")
        return True
    except Exception as exc:
        print(f"[Teleop] Failed to save startup pose: {exc}")
        return False


_CRATE_XY_LOCAL_CENTER = np.array([0.0, 0.0, 0.095], dtype=np.float32)
_COUPLED_CARRY_SQUEEZE_DIST = 0.025
_COUPLED_CARRY_LIFT_DIST = 0.010
_DEFAULT_COUPLED_MODE = True


def compute_coupled_carry_targets(
    env: "RLEnv",
    left_target_b: np.ndarray,
    right_target_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    active_left_target = left_target_b.copy()
    active_right_target = right_target_b.copy()

    box_root_pos = env.primary_box.data.root_pos_w[0].detach().cpu().numpy()
    box_quat_w = env.primary_box.data.root_quat_w[0].detach().cpu().numpy()
    box_rot = R.from_quat([box_quat_w[1], box_quat_w[2], box_quat_w[3], box_quat_w[0]])
    true_box_center_w = box_root_pos + box_rot.apply(_CRATE_XY_LOCAL_CENTER)

    root_pos_w = env.robot.data.root_pos_w[0].detach().cpu().numpy()
    root_quat_w = env.robot.data.root_quat_w[0].detach().cpu().numpy()
    chassis_rot = R.from_quat([root_quat_w[1], root_quat_w[2], root_quat_w[3], root_quat_w[0]])
    true_box_center_b = chassis_rot.inv().apply(true_box_center_w - root_pos_w)

    left_to_box_y = float(true_box_center_b[1] - left_target_b[1])
    right_to_box_y = float(true_box_center_b[1] - right_target_b[1])
    dir_left_y = np.sign(left_to_box_y) if abs(left_to_box_y) > 1e-6 else 1.0
    dir_right_y = np.sign(right_to_box_y) if abs(right_to_box_y) > 1e-6 else -1.0

    active_left_target[1] += dir_left_y * _COUPLED_CARRY_SQUEEZE_DIST
    active_right_target[1] += dir_right_y * _COUPLED_CARRY_SQUEEZE_DIST
    active_left_target[2] += _COUPLED_CARRY_LIFT_DIST
    active_right_target[2] += _COUPLED_CARRY_LIFT_DIST
    return active_left_target, active_right_target


class LiveCameraMonitor:
    def __init__(self, enabled: bool, depth_max_dist: float):
        self.enabled = enabled
        self.depth_max_dist = float(depth_max_dist)
        self.window = None
        self._ui = None
        self.providers = {}
        self.depth_label = None
        if not self.enabled:
            return
        try:
            import omni.ui as ui
        except ImportError:
            self.enabled = False
            return
        self._ui = ui
        self._build_window()

    def _rgba(self, image: np.ndarray) -> np.ndarray:
        image = np.ascontiguousarray(image)
        if image.ndim == 2:
            image = np.repeat(image[..., None], 3, axis=-1)
        alpha = np.full((image.shape[0], image.shape[1], 1), 255, dtype=np.uint8)
        return np.ascontiguousarray(np.concatenate([image, alpha], axis=-1))

    def _set_image(self, key: str, image: np.ndarray):
        rgba = self._rgba(image)
        self.providers[key].set_bytes_data(rgba.flatten().data, [rgba.shape[1], rgba.shape[0]])

    def _panel(self, title: str, key: str, width: int, height: int):
        with self._ui.VStack(spacing=4):
            self._ui.Label(title, height=18)
            with self._ui.Frame(width=width, height=height):
                self._ui.ImageWithProvider(self.providers[key])

    def _build_window(self):
        self.providers = {
            "head_rgb": self._ui.ByteImageProvider(),
            "head_depth": self._ui.ByteImageProvider(),
            "left_wrist": self._ui.ByteImageProvider(),
            "right_wrist": self._ui.ByteImageProvider(),
        }
        blank_head = np.zeros((480, 640, 3), dtype=np.uint8)
        blank_wrist = np.zeros((224, 224, 3), dtype=np.uint8)
        self._set_image("head_rgb", blank_head)
        self._set_image("head_depth", blank_head)
        self._set_image("left_wrist", blank_wrist)
        self._set_image("right_wrist", blank_wrist)

        self.window = self._ui.Window("RL Env Teleop Cameras", width=1500, height=980)
        with self.window.frame:
            with self._ui.VStack(spacing=8):
                self._ui.Label("Head RGB / Head Depth / Left Wrist / Right Wrist", height=24)
                self.depth_label = self._ui.Label(
                    f"Head depth clipped to {self.depth_max_dist:.2f} m",
                    height=20,
                )
                with self._ui.HStack(spacing=8):
                    self._panel("Head RGB", "head_rgb", 720, 520)
                    self._panel("Head Depth", "head_depth", 720, 520)
                with self._ui.HStack(spacing=8):
                    self._panel("Left Wrist", "left_wrist", 360, 360)
                    self._panel("Right Wrist", "right_wrist", 360, 360)

    def update(self, env: RLEnv):
        if not self.enabled:
            return
        head_rgb = env.get_rgb(0)
        head_depth = env.get_depth(0)
        left_wrist = env.get_left_wrist_rgb(0)
        right_wrist = env.get_right_wrist_rgb(0)
        if head_rgb is not None:
            self._set_image("head_rgb", tensor_to_uint8_image(head_rgb))
        if head_depth is not None:
            head_depth_np = head_depth.detach().cpu().numpy()
            self._set_image("head_depth", process_depth_image(head_depth_np, self.depth_max_dist))
            finite = head_depth_np[np.isfinite(head_depth_np)]
            if finite.size > 0 and self.depth_label is not None:
                self.depth_label.text = (
                    f"Head depth clipped to {self.depth_max_dist:.2f} m. "
                    f"Current finite range: {finite.min():.3f} m to {finite.max():.3f} m."
                )
        if left_wrist is not None:
            self._set_image("left_wrist", tensor_to_uint8_image(left_wrist))
        if right_wrist is not None:
            self._set_image("right_wrist", tensor_to_uint8_image(right_wrist))


class TeleopKeyboardController:
    def __init__(self):
        import carb
        import carb.input
        import omni.appwindow

        self._carb = carb
        self.pressed_keys: set[str] = set()
        self.recording = False
        self.should_save = False
        self.should_save_pose = False
        self.should_print_primary_box_pose = False
        self.should_reset = False
        self.should_clear = False
        self.should_exit = False
        self.orientation_locked = False
        self.coupled_mode = _DEFAULT_COUPLED_MODE

        self.pos_delta = 0.008
        self.rot_delta = 0.025
        self.gripper_delta = 0.05
        self.elevator_delta = 0.005
        self.elevator_min = -0.34
        self.elevator_max = 0.24

        self.left_ee_target = None
        self.right_ee_target = None
        self.locked_left_quat = None
        self.locked_right_quat = None
        self.left_gripper_state = 0.10
        self.right_gripper_state = 0.10
        self.elevator_state = 0.0

        self.left_pos_keys = {
            "W": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "S": np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            "A": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "D": np.array([0.0, -1.0, 0.0], dtype=np.float32),
            "Q": np.array([0.0, 0.0, 1.0], dtype=np.float32),
            "E": np.array([0.0, 0.0, -1.0], dtype=np.float32),
        }
        self.right_pos_keys = {
            "I": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "K": np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            "J": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "L": np.array([0.0, -1.0, 0.0], dtype=np.float32),
            "U": np.array([0.0, 0.0, 1.0], dtype=np.float32),
            "O": np.array([0.0, 0.0, -1.0], dtype=np.float32),
        }
        self.left_rot_keys = {
            "KEY_1": ("z", 1.0),
            "KEY_2": ("z", -1.0),
            "KEY_3": ("x", 1.0),
            "KEY_4": ("x", -1.0),
            "KEY_5": ("y", 1.0),
            "KEY_6": ("y", -1.0),
        }
        self.right_rot_keys = {
            "KEY_7": ("z", 1.0),
            "KEY_8": ("z", -1.0),
            "KEY_9": ("x", 1.0),
            "KEY_0": ("x", -1.0),
            "P": ("y", 1.0),
            "SEMICOLON": ("y", -1.0),
        }
        self.elevator_keys = {"T": -1.0, "G": 1.0}
        self.gripper_keys = {
            "Z": ("left", 1.0),
            "X": ("left", -1.0),
            "N": ("right", 1.0),
            "M": ("right", -1.0),
        }

        self._app_window = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._app_window.get_keyboard()
        self._sub = self._input.subscribe_to_keyboard_events(self._keyboard, self._on_key)
        self._print_help()

    def _print_help(self):
        print("\n" + "=" * 72)
        print("RL Env Teleoperation")
        print("=" * 72)
        print("Left arm  : W/S A/D Q/E + 1/2 3/4 5/6")
        print("Right arm : I/K J/L U/O + 7/8 9/0 P/;")
        print("Grippers  : Z/X (left)  N/M (right)")
        print("Elevator  : T/G")
        coupled_default = "ON" if self.coupled_mode else "OFF"
        print(
            "Controls  : R toggle recording | ENTER save | BACKSPACE reset | C clear | "
            f"V lock ori | B coupled carry (default {coupled_default}) | F9 save pose | F10 print box | ESC exit"
        )
        print("=" * 72 + "\n")

    def _apply_rotation(self, quat_wxyz: np.ndarray, axis: str, direction: float) -> np.ndarray:
        current = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
        delta = R.from_euler(axis, direction * self.rot_delta)
        new_quat = (delta * current).as_quat()
        return np.array([new_quat[3], new_quat[0], new_quat[1], new_quat[2]], dtype=np.float32)

    def _on_key(self, event):
        key = str(event.input).split(".")[-1]
        if event.type == self._carb.input.KeyboardEventType.KEY_PRESS:
            if key == "R":
                self.recording = not self.recording
                print(f"[Teleop] Recording {'ON' if self.recording else 'OFF'}")
            elif key in {"ENTER", "NUMPAD_ENTER"}:
                self.should_save = True
            elif key == "BACKSPACE":
                self.should_reset = True
            elif key == "C":
                self.should_clear = True
            elif key == "F9":
                self.should_save_pose = True
                print("[Teleop] Saving current joint pose to rl_env_cfg.py")
            elif key == "F10":
                self.should_print_primary_box_pose = True
            elif key == "V":
                self.orientation_locked = not self.orientation_locked
                if self.orientation_locked and self.left_ee_target is not None and self.right_ee_target is not None:
                    self.locked_left_quat = self.left_ee_target[3:7].copy()
                    self.locked_right_quat = self.right_ee_target[3:7].copy()
                status = "LOCKED (locking current wrist orientations)" if self.orientation_locked else "UNLOCKED (free rotation)"
                print(f"[Teleop] Orientation mode: {status}")
            elif key == "B":
                self.coupled_mode = not self.coupled_mode
                status = "ON (right arm follows left-arm translation)" if self.coupled_mode else "OFF (arms move independently)"
                print(f"[Teleop] Coupled carry mode: {status}")
            elif key == "ESCAPE":
                self.should_exit = True
            else:
                self.pressed_keys.add(key)
        elif event.type == self._carb.input.KeyboardEventType.KEY_RELEASE:
            self.pressed_keys.discard(key)
        elif event.type == self._carb.input.KeyboardEventType.KEY_REPEAT:
            self.pressed_keys.add(key)
        return True

    def initialize_targets_body(self, left_pose_b: np.ndarray, right_pose_b: np.ndarray, elevator_state: float):
        self.left_ee_target = left_pose_b.copy().astype(np.float32)
        self.right_ee_target = right_pose_b.copy().astype(np.float32)
        self.locked_left_quat = self.left_ee_target[3:7].copy()
        self.locked_right_quat = self.right_ee_target[3:7].copy()
        self.elevator_state = float(elevator_state)

    def update_targets(self):
        if self.left_ee_target is None or self.right_ee_target is None:
            return

        left_delta = np.zeros(3, dtype=np.float32)
        right_delta = np.zeros(3, dtype=np.float32)
        for key, direction in self.left_pos_keys.items():
            if key in self.pressed_keys:
                left_delta += direction * self.pos_delta
        for key, direction in self.right_pos_keys.items():
            if key in self.pressed_keys:
                right_delta += direction * self.pos_delta
        if self.coupled_mode:
            self.left_ee_target[:3] += left_delta
            self.right_ee_target[:3] += left_delta
        else:
            self.left_ee_target[:3] += left_delta
            self.right_ee_target[:3] += right_delta

        if self.orientation_locked:
            self.left_ee_target[3:7] = self.locked_left_quat
            self.right_ee_target[3:7] = self.locked_right_quat
        else:
            for key, (axis, direction) in self.left_rot_keys.items():
                if key in self.pressed_keys:
                    self.left_ee_target[3:7] = self._apply_rotation(self.left_ee_target[3:7], axis, direction)
            for key, (axis, direction) in self.right_rot_keys.items():
                if key in self.pressed_keys:
                    self.right_ee_target[3:7] = self._apply_rotation(self.right_ee_target[3:7], axis, direction)

        for key, direction in self.elevator_keys.items():
            if key in self.pressed_keys:
                self.elevator_state = float(
                    np.clip(self.elevator_state + direction * self.elevator_delta, self.elevator_min, self.elevator_max)
                )

        for key, (side, direction) in self.gripper_keys.items():
            if key in self.pressed_keys:
                if side == "left":
                    self.left_gripper_state = float(np.clip(self.left_gripper_state + direction * self.gripper_delta, 0.0, 1.0))
                else:
                    self.right_gripper_state = float(np.clip(self.right_gripper_state + direction * self.gripper_delta, 0.0, 1.0))


class DualArmIKTeleopSolver:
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
        self._left_jac_col_ids = [i + self._jacobi_joint_offset for i in self._left_arm_joint_ids]
        self._right_jac_col_ids = [i + self._jacobi_joint_offset for i in self._right_arm_joint_ids]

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

    def get_current_ee_poses_body(self):
        return self.env.get_current_ee_poses_body()

    def _clamp_joint_delta(self, target: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        delta = torch.clamp(target - current, -self._max_joint_delta, self._max_joint_delta)
        return current + delta

    def _clamp_workspace_body(self, target_pos_b: torch.Tensor) -> torch.Tensor:
        return torch.clamp(target_pos_b, self._workspace_rel_min, self._workspace_rel_max)

    def solve(
        self,
        left_target_b: np.ndarray,
        right_target_b: np.ndarray,
        *,
        left_gripper: float,
        right_gripper: float,
        elevator: float,
    ) -> np.ndarray:
        jacobians = self.robot.root_physx_view.get_jacobians()
        root_pose_w = self.robot.data.root_pose_w
        root_pos = root_pose_w[:, 0:3]
        root_quat = root_pose_w[:, 3:7]

        w = root_quat[:, 0:1]
        x = root_quat[:, 1:2]
        y = root_quat[:, 2:3]
        z = root_quat[:, 3:4]
        r_w2b = torch.stack(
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
        left_jacobian_b[:, 0:3, :] = torch.bmm(r_w2b, left_jacobian_w[:, 0:3, :])
        left_jacobian_b[:, 3:6, :] = torch.bmm(r_w2b, left_jacobian_w[:, 3:6, :])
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
        right_jacobian_b[:, 0:3, :] = torch.bmm(r_w2b, right_jacobian_w[:, 0:3, :])
        right_jacobian_b[:, 3:6, :] = torch.bmm(r_w2b, right_jacobian_w[:, 3:6, :])
        right_joint_pos = self.robot.data.joint_pos[:, self._right_arm_joint_ids]
        self.right_ik.reset()
        self.right_ik.set_command(torch.cat([right_target_tensor[:, 0:3], right_target_tensor[:, 3:7]], dim=-1))
        right_joint_target = self.right_ik.compute(right_ee_pos_b, right_ee_quat_b, right_jacobian_b, right_joint_pos)
        right_joint_target = self._clamp_joint_delta(right_joint_target, right_joint_pos)

        elevator_target = torch.tensor([[elevator]], dtype=torch.float32, device=self.device)
        self.robot.set_joint_position_target(elevator_target, joint_ids=self._elevator_joint_ids)
        self.robot.set_joint_position_target(left_joint_target, joint_ids=self._left_arm_joint_ids)
        self.robot.set_joint_position_target(right_joint_target, joint_ids=self._right_arm_joint_ids)
        self.env.set_gripper_state(left_gripper, right_gripper)

        action = np.zeros(13, dtype=np.float32)
        action[0] = elevator
        action[1:7] = left_joint_target[0].detach().cpu().numpy()
        action[7:13] = right_joint_target[0].detach().cpu().numpy()
        return action

    def current_qpos(self) -> np.ndarray:
        joint_pos = self.robot.data.joint_pos[0]
        elevator = joint_pos[self._elevator_joint_ids].detach().cpu().numpy()
        left = joint_pos[self._left_arm_joint_ids].detach().cpu().numpy()
        right = joint_pos[self._right_arm_joint_ids].detach().cpu().numpy()
        return np.concatenate([elevator, left, right], axis=0).astype(np.float32)

    def current_efforts(self) -> np.ndarray:
        efforts = self.robot.data.applied_torque[0]
        elevator = efforts[self._elevator_joint_ids].detach().cpu().numpy()
        left = efforts[self._left_arm_joint_ids].detach().cpu().numpy()
        right = efforts[self._right_arm_joint_ids].detach().cpu().numpy()
        return np.concatenate([elevator, left, right], axis=0).astype(np.float32)


class TeleopRecorder:
    def __init__(self, save_dir: str):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.reset()

    def reset(self):
        self.states = []
        self.actions = []
        self.qpos = []
        self.efforts = []
        self.ee_targets = []
        self.gripper_states = []
        self.images = []
        self.depth_raw = []
        self.left_wrist_images = []
        self.right_wrist_images = []

    @property
    def frame_count(self) -> int:
        return len(self.states)

    def add(
        self,
        *,
        state: np.ndarray,
        action: np.ndarray,
        qpos: np.ndarray,
        efforts: np.ndarray,
        ee_targets: np.ndarray,
        gripper_states: np.ndarray,
        image: np.ndarray | None = None,
        depth_image: np.ndarray | None = None,
        left_wrist_image: np.ndarray | None = None,
        right_wrist_image: np.ndarray | None = None,
    ):
        self.states.append(state.copy())
        self.actions.append(action.copy())
        self.qpos.append(qpos.copy())
        self.efforts.append(efforts.copy())
        self.ee_targets.append(ee_targets.copy())
        self.gripper_states.append(gripper_states.copy())
        if image is not None:
            self.images.append(image.copy())
        if depth_image is not None:
            self.depth_raw.append(depth_image.copy())
        if left_wrist_image is not None:
            self.left_wrist_images.append(left_wrist_image.copy())
        if right_wrist_image is not None:
            self.right_wrist_images.append(right_wrist_image.copy())

    def save(self) -> Path | None:
        if self.frame_count < 5:
            print(f"[Recorder] Trajectory too short ({self.frame_count} frames), not saving.")
            return None
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        traj_dir = self.save_dir / f"traj_{timestamp}"
        traj_dir.mkdir(parents=True, exist_ok=True)

        np.save(traj_dir / "states.npy", np.asarray(self.states, dtype=np.float32))
        np.save(traj_dir / "actions.npy", np.asarray(self.actions, dtype=np.float32))
        np.save(traj_dir / "qpos.npy", np.asarray(self.qpos, dtype=np.float32))
        np.save(traj_dir / "efforts.npy", np.asarray(self.efforts, dtype=np.float32))
        np.save(traj_dir / "ee_targets.npy", np.asarray(self.ee_targets, dtype=np.float32))
        np.save(traj_dir / "gripper_states.npy", np.asarray(self.gripper_states, dtype=np.float32))

        metadata = {
            "robot": "Fuwei2",
            "env": "RLEnv",
            "action_dim": 13,
            "qpos_dim": 13,
            "gripper_dim": 2,
            "total_frames": self.frame_count,
            "timestamp": timestamp,
        }
        with open(traj_dir / "metadata.json", "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)

        if self.images:
            image_dir = traj_dir / "images"
            image_dir.mkdir(parents=True, exist_ok=True)
            for idx, image in enumerate(self.images):
                Image.fromarray(image).save(image_dir / f"frame_{idx:05d}.png")

        if self.depth_raw:
            raw_dir = traj_dir / "depth_raw"
            vis_dir = traj_dir / "depth_visual"
            raw_dir.mkdir(parents=True, exist_ok=True)
            vis_dir.mkdir(parents=True, exist_ok=True)
            for idx, depth in enumerate(self.depth_raw):
                np.save(raw_dir / f"depth_{idx:05d}.npy", depth)
                Image.fromarray(process_depth_image(depth, max_dist=1.5)).save(vis_dir / f"depth_{idx:05d}.png")

        if self.left_wrist_images:
            left_dir = traj_dir / "left_wrist_images"
            left_dir.mkdir(parents=True, exist_ok=True)
            for idx, image in enumerate(self.left_wrist_images):
                Image.fromarray(image).save(left_dir / f"frame_{idx:05d}.png")

        if self.right_wrist_images:
            right_dir = traj_dir / "right_wrist_images"
            right_dir.mkdir(parents=True, exist_ok=True)
            for idx, image in enumerate(self.right_wrist_images):
                Image.fromarray(image).save(right_dir / f"frame_{idx:05d}.png")

        print(f"[Recorder] Saved {self.frame_count} frames to {traj_dir}")
        self.reset()
        return traj_dir


def main():
    args = _CLI_ARGS
    cfg_path = Path(__file__).with_name("rl_env_cfg.py")

    cfg = RLEnvCfg()
    cfg.decimation = 1
    cfg.sim.render_interval = 1
    cfg.teleop_mode = True
    cfg.episode_length_s = 3600
    env = RLEnv(cfg)
    obs, _ = env.reset()
    env.place_secondary_box_on_table()

    solver = DualArmIKTeleopSolver(env)
    keyboard = TeleopKeyboardController()
    recorder = TeleopRecorder(args.save_dir)
    camera_monitor = LiveCameraMonitor(
        enabled=(not args.disable_camera_monitor) and (not getattr(args, "headless", False)),
        depth_max_dist=args.depth_max_dist,
    )

    left_pose_b, right_pose_b = solver.get_current_ee_poses_body()
    elevator_state = float(env.robot.data.joint_pos[0, solver._elevator_joint_ids][0].detach().cpu().item())
    keyboard.initialize_targets_body(left_pose_b, right_pose_b, elevator_state)

    if args.place_primary_box or args.place_primary_between_ee:
        env.place_primary_box(resolve_primary_box_position(env, args))

    print("[Teleop] Environment ready.")

    step = 0
    fps_timer = time.time()
    fps_counter = 0
    capture_counter = 0

    try:
        while simulation_app.is_running() and not keyboard.should_exit:
            keyboard.update_targets()
            active_left_target = keyboard.left_ee_target.copy() if keyboard.left_ee_target is not None else None
            active_right_target = keyboard.right_ee_target.copy() if keyboard.right_ee_target is not None else None
            if keyboard.coupled_mode and active_left_target is not None and active_right_target is not None:
                active_left_target, active_right_target = compute_coupled_carry_targets(
                    env, active_left_target, active_right_target
                )
            action = solver.solve(
                active_left_target,
                active_right_target,
                left_gripper=keyboard.left_gripper_state,
                right_gripper=keyboard.right_gripper_state,
                elevator=keyboard.elevator_state,
            )

            env.scene.write_data_to_sim()
            env.sim.step()
            env.scene.update(env.sim.get_physics_dt())
            obs = env._get_observations()

            image = None
            depth = None
            left_wrist = None
            right_wrist = None
            if capture_counter % max(int(args.camera_subsample), 1) == 0:
                rgb_tensor = env.get_rgb(0)
                depth_tensor = env.get_depth(0)
                left_wrist_tensor = env.get_left_wrist_rgb(0)
                right_wrist_tensor = env.get_right_wrist_rgb(0)
                if rgb_tensor is not None:
                    image = tensor_to_uint8_image(rgb_tensor)
                if depth_tensor is not None:
                    depth = depth_tensor.detach().cpu().numpy()
                if left_wrist_tensor is not None:
                    left_wrist = tensor_to_uint8_image(left_wrist_tensor)
                if right_wrist_tensor is not None:
                    right_wrist = tensor_to_uint8_image(right_wrist_tensor)
            capture_counter += 1

            if keyboard.recording:
                state = obs["policy"][0].detach().cpu().numpy().astype(np.float32)
                ee_targets = np.concatenate([keyboard.left_ee_target, keyboard.right_ee_target]).astype(np.float32)
                grippers = np.array([keyboard.left_gripper_state, keyboard.right_gripper_state], dtype=np.float32)
                recorder.add(
                    state=state,
                    action=action,
                    qpos=solver.current_qpos(),
                    efforts=solver.current_efforts(),
                    ee_targets=ee_targets,
                    gripper_states=grippers,
                    image=image,
                    depth_image=depth,
                    left_wrist_image=left_wrist,
                    right_wrist_image=right_wrist,
                )

            camera_monitor.update(env)
            env.sim.render()
            simulation_app.update()

            if keyboard.should_save:
                keyboard.should_save = False
                recorder.save()

            if keyboard.should_save_pose:
                keyboard.should_save_pose = False
                save_initial_pose_to_config(env, cfg_path)

            if keyboard.should_print_primary_box_pose:
                keyboard.should_print_primary_box_pose = False
                box_pos = env.primary_box.data.root_pos_w[0].detach().cpu().numpy()
                box_quat = env.primary_box.data.root_quat_w[0].detach().cpu().numpy()
                print(
                    "[Teleop] Primary box pose "
                    f"pos=({box_pos[0]:.4f}, {box_pos[1]:.4f}, {box_pos[2]:.4f}) "
                    f"quat=({box_quat[0]:.4f}, {box_quat[1]:.4f}, {box_quat[2]:.4f}, {box_quat[3]:.4f})"
                )

            if keyboard.should_clear:
                keyboard.should_clear = False
                recorder.reset()
                keyboard.recording = False
                print("[Teleop] Cleared current recording buffer.")

            if keyboard.should_reset:
                keyboard.should_reset = False
                obs, _ = env.reset()
                env.place_secondary_box_on_table()
                if args.place_primary_box or args.place_primary_between_ee:
                    env.place_primary_box(resolve_primary_box_position(env, args))
                left_pose_b, right_pose_b = solver.get_current_ee_poses_body()
                elevator_state = float(env.robot.data.joint_pos[0, solver._elevator_joint_ids][0].detach().cpu().item())
                keyboard.initialize_targets_body(left_pose_b, right_pose_b, elevator_state)
                print("[Teleop] Environment reset.")

            step += 1
            fps_counter += 1
            if time.time() - fps_timer >= 2.0:
                fps = fps_counter / (time.time() - fps_timer)
                print(
                    f"[Teleop] {fps:.1f} Hz | recording={keyboard.recording} "
                    f"| frames={recorder.frame_count} "
                    f"| grippers=({keyboard.left_gripper_state:.2f}, {keyboard.right_gripper_state:.2f}) "
                    f"| elevator={keyboard.elevator_state:.3f}"
                )
                fps_timer = time.time()
                fps_counter = 0

    except KeyboardInterrupt:
        print("\n[Teleop] Interrupted by user.")
    finally:
        if recorder.frame_count > 0:
            recorder.save()
        env.close()
        simulation_app.close()
        print("[Teleop] Closed cleanly.")


if __name__ == "__main__":
    main()
