from __future__ import annotations

import argparse
import os
import sys

import carb
import carb.input
import numpy as np
import torch

try:
    import matplotlib
except ImportError:
    matplotlib = None


ISAACLAB_PATH = os.path.expanduser("~/IsaacLab")
sys.path.insert(0, os.path.join(ISAACLAB_PATH, "source", "isaaclab"))
sys.path.insert(0, os.path.join(ISAACLAB_PATH, "source", "isaaclab_tasks"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Bring up the RL env with one Crate_xy clamped in-hand.")
parser.add_argument("--clamp_steps", type=int, default=15, help="How many clamp steps to run at startup.")
parser.add_argument("--hold_steps", type=int, default=10, help="Extra settle steps after the clamp finishes.")
parser.add_argument("--squeeze_dist", type=float, default=0.1, help="Inward squeeze distance in body-frame Y.")
parser.add_argument("--box_x", type=float, default=None, help="Primary box spawn X in world coordinates.")
parser.add_argument("--box_y", type=float, default=None, help="Primary box spawn Y in world coordinates.")
parser.add_argument("--box_z", type=float, default=None, help="Primary box spawn Z in world coordinates.")
parser.add_argument("--box_z_offset", type=float, default=None, help=argparse.SUPPRESS)
parser.add_argument("--grip_state", type=float, default=0.05, help="Symmetric gripper state to hold during clamp.")
parser.add_argument("--depth_max_dist", type=float, default=1.5, help="Max depth distance used for live visualization.")
parser.add_argument(
    "--disable_camera_monitor",
    action="store_true",
    help="Disable the Isaac Sim camera monitor window.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

if hasattr(args, "enable_cameras"):
    args.enable_cameras = True
if hasattr(args, "headless") and args.headless is None:
    args.headless = False

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.utils.math import subtract_frame_transforms

try:
    from .rl_env import RLEnv
    from .rl_env_cfg import RLEnvCfg
except ImportError:
    from rl_env import RLEnv
    from rl_env_cfg import RLEnvCfg


def process_depth_image(depth_data, max_dist: float = 2.0) -> np.ndarray:
    """Convert raw depth (meters) to a colorized RGB image for visualization."""
    d = np.asarray(depth_data).squeeze()
    d = np.nan_to_num(d, nan=max_dist, posinf=max_dist, neginf=0.0)
    d = np.clip(d, 0.0, max_dist)
    d_norm = d / max(max_dist, 1e-6)
    if matplotlib is not None:
        d_color = matplotlib.colormaps["turbo"](d_norm)
        return (d_color[:, :, :3] * 255).astype(np.uint8)
    red = ((1.0 - d_norm) * 255.0).clip(0.0, 255.0)
    green = ((1.0 - np.abs(d_norm - 0.5) * 2.0) * 255.0).clip(0.0, 255.0)
    blue = (d_norm * 255.0).clip(0.0, 255.0)
    return np.stack([red, green, blue], axis=-1).astype(np.uint8)


def resolve_primary_box_position(env: "RLEnv") -> tuple[float, float, float]:
    x, y, z = [float(value) for value in env.cfg.primary_box_init_pos]
    if args.box_x is not None:
        x = float(args.box_x)
    if args.box_y is not None:
        y = float(args.box_y)
    if args.box_z is not None:
        z = float(args.box_z)
    elif args.box_z_offset is not None:
        z += float(args.box_z_offset)
    return (x, y, z)


class LiveCameraMonitor:
    """Simple Isaac Sim UI window for live RGB/depth camera monitoring."""

    def __init__(self, enabled: bool, depth_max_dist: float):
        self.enabled = enabled and not getattr(args, "headless", False)
        self.depth_max_dist = float(depth_max_dist)
        self.providers = {}
        self.window = None
        self._ui = None
        self._depth_stats_label = None
        if not self.enabled:
            return

        try:
            import omni.ui as ui
        except ImportError as exc:
            self.enabled = False
            print(f"[RL Init] Camera monitor disabled: omni.ui unavailable ({exc})")
            return

        self._ui = ui
        self._build_window()

    def _rgba_image(self, image: np.ndarray) -> np.ndarray:
        image = np.ascontiguousarray(image)
        if image.ndim == 2:
            image = np.repeat(image[..., None], 3, axis=-1)
        elif image.ndim == 3 and image.shape[2] == 1:
            image = np.repeat(image, 3, axis=-1)
            
        # Add this check to strip the native alpha channel if the camera returns RGBA (4 channels)
        if image.ndim == 3 and image.shape[2] == 4:
            image = image[..., :3]

        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        alpha = np.full((image.shape[0], image.shape[1], 1), 255, dtype=np.uint8)
        return np.ascontiguousarray(np.concatenate([image, alpha], axis=-1))

    def _set_provider_image(self, key: str, image: np.ndarray):
        rgba = self._rgba_image(image)
        self.providers[key].set_bytes_data(rgba.flatten().data, [rgba.shape[1], rgba.shape[0]])

    def _build_panel(self, title: str, key: str, width: int, height: int):
        with self._ui.VStack(spacing=4):
            self._ui.Label(title, height=20)
            with self._ui.Frame(width=width, height=height):
                self._ui.ImageWithProvider(self.providers[key])

    def _build_window(self):
        head_placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
        wrist_placeholder = np.zeros((224, 224, 3), dtype=np.uint8)
        self.providers = {
            "head_rgb": self._ui.ByteImageProvider(),
            "head_depth": self._ui.ByteImageProvider(),
            "left_wrist_rgb": self._ui.ByteImageProvider(),
            "right_wrist_rgb": self._ui.ByteImageProvider(),
        }
        self._set_provider_image("head_rgb", head_placeholder)
        self._set_provider_image("head_depth", head_placeholder)
        self._set_provider_image("left_wrist_rgb", wrist_placeholder)
        self._set_provider_image("right_wrist_rgb", wrist_placeholder)

        self.window = self._ui.Window("RL Camera Monitor", width=1520, height=980)
        with self.window.frame:
            with self._ui.VStack(spacing=8):
                self._ui.Label("Head RGB / Head Depth / Left Wrist RGB / Right Wrist RGB", height=24)
                self._depth_stats_label = self._ui.Label(
                    f"Head depth clipped to {self.depth_max_dist:.2f} m for visualization.",
                    height=22,
                )
                with self._ui.HStack(spacing=8):
                    self._build_panel("Head RGB", "head_rgb", 720, 520)
                    self._build_panel("Head Depth", "head_depth", 720, 520)
                with self._ui.HStack(spacing=8):
                    self._build_panel("Left Wrist RGB", "left_wrist_rgb", 360, 360)
                    self._build_panel("Right Wrist RGB", "right_wrist_rgb", 360, 360)

    def update_from_env(self, env: RLEnv):
        if not self.enabled:
            return

        head_rgb = env.get_rgb(env_id=0)
        head_depth = env.get_depth(env_id=0)
        left_wrist_rgb = env.get_left_wrist_rgb(env_id=0)
        right_wrist_rgb = env.get_right_wrist_rgb(env_id=0)

        if head_rgb is not None:
            self._set_provider_image("head_rgb", head_rgb.detach().cpu().numpy())
        if left_wrist_rgb is not None:
            self._set_provider_image("left_wrist_rgb", left_wrist_rgb.detach().cpu().numpy())
        if right_wrist_rgb is not None:
            self._set_provider_image("right_wrist_rgb", right_wrist_rgb.detach().cpu().numpy())
        if head_depth is not None:
            head_depth_np = head_depth.detach().cpu().numpy()
            self._set_provider_image("head_depth", process_depth_image(head_depth_np, max_dist=self.depth_max_dist))
            if self._depth_stats_label is not None:
                finite_depth = head_depth_np[np.isfinite(head_depth_np)]
                if finite_depth.size > 0:
                    self._depth_stats_label.text = (
                        f"Head depth clipped to {self.depth_max_dist:.2f} m. "
                        f"Current finite depth range: {finite_depth.min():.3f} m to {finite_depth.max():.3f} m."
                    )


class StartupIKClamp:
    """Small startup-only IK helper, adapted from teleop_RL.py and auto_teleop_example.py."""

    def __init__(self, env: RLEnv):
        self.env = env
        self.device = env.device
        self.robot = env.robot

        self.left_arm_ids, _ = self.robot.find_joints(env.cfg.left_arm_joint_names)
        self.right_arm_ids, _ = self.robot.find_joints(env.cfg.right_arm_joint_names)
        self.left_gripper_ids, _ = self.robot.find_joints(env.cfg.left_gripper_joint_names)
        self.right_gripper_ids, _ = self.robot.find_joints(env.cfg.right_gripper_joint_names)
        self.elevator_ids, _ = self.robot.find_joints(env.cfg.elevator_joint_names)

        left_ee_ids, _ = self.robot.find_bodies(env.cfg.left_ee_body_name)
        right_ee_ids, _ = self.robot.find_bodies(env.cfg.right_ee_body_name)
        self.left_ee_body_id = int(left_ee_ids[0])
        self.right_ee_body_id = int(right_ee_ids[0])

        ik_cfg = DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=False,
            ik_method="dls",
            ik_params={"lambda_val": 0.5},
        )
        self.left_ik = DifferentialIKController(ik_cfg, num_envs=1, device=self.device)
        self.right_ik = DifferentialIKController(ik_cfg, num_envs=1, device=self.device)

        if self.robot.is_fixed_base:
            self.left_jacobi_idx = self.left_ee_body_id - 1
            self.right_jacobi_idx = self.right_ee_body_id - 1
            self.jacobi_joint_offset = 0
        else:
            self.left_jacobi_idx = self.left_ee_body_id
            self.right_jacobi_idx = self.right_ee_body_id
            self.jacobi_joint_offset = 6

        self.left_jac_col_ids = [i + self.jacobi_joint_offset for i in self.left_arm_ids]
        self.right_jac_col_ids = [i + self.jacobi_joint_offset for i in self.right_arm_ids]
        self.max_joint_delta = 0.03
        self.last_left_target = None
        self.last_right_target = None
        self.elevator_target = None

    def get_current_ee_poses_body(self):
        return self.env.get_current_ee_poses_body()

    def _clamp_joint_delta(self, raw_target: torch.Tensor, current_pos: torch.Tensor) -> torch.Tensor:
        delta = raw_target - current_pos
        delta = torch.clamp(delta, -self.max_joint_delta, self.max_joint_delta)
        return current_pos + delta

    def _make_gripper_targets(self, grip_state: float):
        left_angle = float(grip_state) * 0.82
        right_angle = float(grip_state) * 0.82
        left_targets = torch.tensor(
            [[left_angle, left_angle, -left_angle, -left_angle, -left_angle, left_angle]],
            dtype=torch.float32,
            device=self.device,
        )
        right_targets = torch.tensor(
            [[-right_angle, -right_angle, right_angle, right_angle, right_angle, -right_angle]],
            dtype=torch.float32,
            device=self.device,
        )
        return left_targets, right_targets

    def solve(self, left_target_b: np.ndarray, right_target_b: np.ndarray, grip_state: float):
        jacobians = self.robot.root_physx_view.get_jacobians()

        root_pose_w = self.robot.data.root_pose_w
        root_pos = root_pose_w[:, 0:3]
        root_quat = root_pose_w[:, 3:7]

        w = root_quat[:, 0:1]
        x = root_quat[:, 1:2]
        y = root_quat[:, 2:3]
        z = root_quat[:, 3:4]
        rot_w2b = torch.stack([
            1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y),
            2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x),
            2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y),
        ], dim=-1).reshape(-1, 3, 3)

        left_target_t = torch.tensor(left_target_b, dtype=torch.float32, device=self.device).unsqueeze(0)
        right_target_t = torch.tensor(right_target_b, dtype=torch.float32, device=self.device).unsqueeze(0)

        left_ee_pose_w = self.robot.data.body_pose_w[:, self.left_ee_body_id]
        right_ee_pose_w = self.robot.data.body_pose_w[:, self.right_ee_body_id]
        left_ee_pos_b, left_ee_quat_b = subtract_frame_transforms(
            root_pos, root_quat, left_ee_pose_w[:, 0:3], left_ee_pose_w[:, 3:7]
        )
        right_ee_pos_b, right_ee_quat_b = subtract_frame_transforms(
            root_pos, root_quat, right_ee_pose_w[:, 0:3], right_ee_pose_w[:, 3:7]
        )

        left_jacobian_w = jacobians[:, self.left_jacobi_idx, :, self.left_jac_col_ids]
        right_jacobian_w = jacobians[:, self.right_jacobi_idx, :, self.right_jac_col_ids]
        left_jacobian_b = left_jacobian_w.clone()
        right_jacobian_b = right_jacobian_w.clone()
        left_jacobian_b[:, 0:3, :] = torch.bmm(rot_w2b, left_jacobian_w[:, 0:3, :])
        left_jacobian_b[:, 3:6, :] = torch.bmm(rot_w2b, left_jacobian_w[:, 3:6, :])
        right_jacobian_b[:, 0:3, :] = torch.bmm(rot_w2b, right_jacobian_w[:, 0:3, :])
        right_jacobian_b[:, 3:6, :] = torch.bmm(rot_w2b, right_jacobian_w[:, 3:6, :])

        left_joint_pos = self.robot.data.joint_pos[:, self.left_arm_ids]
        right_joint_pos = self.robot.data.joint_pos[:, self.right_arm_ids]

        self.left_ik.reset()
        self.left_ik.set_command(left_target_t)
        left_raw = self.left_ik.compute(left_ee_pos_b, left_ee_quat_b, left_jacobian_b, left_joint_pos)
        left_target = self._clamp_joint_delta(left_raw, left_joint_pos)
        self.last_left_target = left_target.clone()

        self.right_ik.reset()
        self.right_ik.set_command(right_target_t)
        right_raw = self.right_ik.compute(right_ee_pos_b, right_ee_quat_b, right_jacobian_b, right_joint_pos)
        right_target = self._clamp_joint_delta(right_raw, right_joint_pos)
        self.last_right_target = right_target.clone()

        left_gripper_targets, right_gripper_targets = self._make_gripper_targets(grip_state)

        self.robot.set_joint_position_target(left_target, joint_ids=self.left_arm_ids)
        self.robot.set_joint_position_target(right_target, joint_ids=self.right_arm_ids)
        self.robot.set_joint_position_target(left_gripper_targets, joint_ids=self.left_gripper_ids)
        self.robot.set_joint_position_target(right_gripper_targets, joint_ids=self.right_gripper_ids)

        if self.elevator_target is None:
            self.elevator_target = self.robot.data.joint_pos[:, self.elevator_ids][0, 0].detach().cpu().item()
        elevator_target_t = torch.tensor([[self.elevator_target]], dtype=torch.float32, device=self.device)
        self.robot.set_joint_position_target(elevator_target_t, joint_ids=self.elevator_ids)


def _step_sim(env: RLEnv, camera_monitor: LiveCameraMonitor | None = None):
    env.scene.write_data_to_sim()
    env.sim.step()
    env.scene.update(env.sim.get_physics_dt())
    env.sim.render()
    if camera_monitor is not None:
        camera_monitor.update_from_env(env)
    simulation_app.update()


def create_clamped_start_state(env: RLEnv, solver: StartupIKClamp, camera_monitor: LiveCameraMonitor | None = None):
    env.place_primary_box(resolve_primary_box_position(env))
    env.place_secondary_box_on_table()

    left_pose_b, right_pose_b = solver.get_current_ee_poses_body()
    center_pos = 0.5 * (left_pose_b[:3] + right_pose_b[:3])
    left_offset = left_pose_b[:3] - center_pos
    right_offset = right_pose_b[:3] - center_pos
    left_offset[1] -= args.squeeze_dist
    right_offset[1] += args.squeeze_dist

    left_target_b = np.concatenate([center_pos + left_offset, left_pose_b[3:7]])
    right_target_b = np.concatenate([center_pos + right_offset, right_pose_b[3:7]])

    for _ in range(args.clamp_steps):
        solver.solve(left_target_b, right_target_b, args.grip_state)
        _step_sim(env, camera_monitor)

    for _ in range(args.hold_steps):
        solver.solve(left_target_b, right_target_b, args.grip_state)
        _step_sim(env, camera_monitor)

    # Re-assert the second box pose after the clamp settles so only one box remains in hand.
    env.place_secondary_box_on_table()
    for _ in range(5):
        solver.solve(left_target_b, right_target_b, args.grip_state)
        _step_sim(env, camera_monitor)

    return left_target_b, right_target_b


def main():
    cfg = RLEnvCfg()
    cfg.decimation = 1
    cfg.sim.render_interval = 1
    cfg.teleop_mode = True
    cfg.episode_length_s = 3600

    env = RLEnv(cfg)
    env.reset()
    camera_monitor = LiveCameraMonitor(
        enabled=not args.disable_camera_monitor,
        depth_max_dist=args.depth_max_dist,
    )

    for _ in range(10):
        _step_sim(env, camera_monitor)

    solver = StartupIKClamp(env)
    left_target_b, right_target_b = create_clamped_start_state(env, solver, camera_monitor)

    print("[RL Init] Startup state ready: one Crate_xy is clamped in-hand, the other remains on the main table.")
    print("[RL Init] Cameras active: head RGB + depth, left wrist RGB, right wrist RGB.")
    if camera_monitor.enabled:
        print("[RL Init] Isaac Sim camera monitor window is streaming the live feeds.")
    print("[RL Init] Close the app window or press Ctrl+C in the terminal to exit.")

    try:
        while simulation_app.is_running():
            solver.solve(left_target_b, right_target_b, args.grip_state)
            _step_sim(env, camera_monitor)
    except KeyboardInterrupt:
        pass
    finally:
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
