from __future__ import annotations

import math
import os
from typing import Dict

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import Camera, TiledCamera
from isaaclab.utils.math import subtract_frame_transforms

import isaaclab.sim as sim_utils

try:
    from .rl_env_cfg import RLEnvCfg
except ImportError:
    from rl_env_cfg import RLEnvCfg


class RLEnv(DirectRLEnv):
    """Standalone RL env with the robot, one main table, and two Crate_xy boxes."""

    _MAIN_TABLE_TOP_OFFSET_Z = 0.402836607626379
    _CRATE_XY_BOTTOM_OFFSET_Z = 0.008
    _LEFT_EE_TO_GRASP_CENTER = (-0.005674, -0.000579, 0.151408)
    _RIGHT_EE_TO_GRASP_CENTER = (0.007983, 0.001753, 0.151340)

    cfg: RLEnvCfg

    def __init__(self, cfg: RLEnvCfg, render_mode: str | None = None, **kwargs):
        self._elevator_joint_ids: list[int] | None = None
        self._head_pitch_joint_ids: list[int] | None = None
        self._left_arm_joint_ids: list[int] | None = None
        self._right_arm_joint_ids: list[int] | None = None
        self._left_gripper_joint_ids: list[int] | None = None
        self._right_gripper_joint_ids: list[int] | None = None
        self._left_ee_body_id: int | None = None
        self._right_ee_body_id: int | None = None
        self._left_finger_body_ids: list[int] | None = None
        self._right_finger_body_ids: list[int] | None = None
        self._step_count = 0
        super().__init__(cfg, render_mode, **kwargs)

    def _normalized_quat(self, quat) -> tuple[float, float, float, float]:
        q = [float(v) for v in quat]
        norm = math.sqrt(sum(v * v for v in q))
        if norm <= 1e-8:
            return (1.0, 0.0, 0.0, 0.0)
        return tuple(v / norm for v in q)

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        self.primary_box = RigidObject(self.cfg.primary_box_cfg)
        self.secondary_box = RigidObject(self.cfg.secondary_box_cfg)
        self.head_camera = TiledCamera(self.cfg.head_camera)
        self.left_wrist_camera = TiledCamera(self.cfg.left_wrist_camera)
        self.right_wrist_camera = TiledCamera(self.cfg.right_wrist_camera)
        self.camera = self.head_camera

        if self.cfg.spawn_floor:
            self._setup_floor()
        if self.cfg.spawn_table:
            self._setup_table()

        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=["/World/ground"])

        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["primary_box"] = self.primary_box
        self.scene.rigid_objects["secondary_box"] = self.secondary_box
        self.scene.sensors["head_camera"] = self.head_camera
        self.scene.sensors["left_wrist_camera"] = self.left_wrist_camera
        self.scene.sensors["right_wrist_camera"] = self.right_wrist_camera

        self.lego = self.primary_box
        self.lego_old = self.secondary_box

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _setup_floor(self):
        from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

        stage = self.sim.stage
        floor_path = "/World/Ground"

        mesh_prim = UsdGeom.Mesh.Define(stage, floor_path)
        half = 6.0
        mesh_prim.CreatePointsAttr(
            Vt.Vec3fArray(
                [
                    Gf.Vec3f(-half, -half, 0.0),
                    Gf.Vec3f(half, -half, 0.0),
                    Gf.Vec3f(half, half, 0.0),
                    Gf.Vec3f(-half, half, 0.0),
                ]
            )
        )
        mesh_prim.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
        mesh_prim.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
        mesh_prim.CreateNormalsAttr(
            Vt.Vec3fArray(
                [
                    Gf.Vec3f(0, 0, 1),
                    Gf.Vec3f(0, 0, 1),
                    Gf.Vec3f(0, 0, 1),
                    Gf.Vec3f(0, 0, 1),
                ]
            )
        )
        mesh_prim.SetNormalsInterpolation("vertex")

        tile = 6.0
        pvapi = UsdGeom.PrimvarsAPI(mesh_prim.GetPrim())
        st_pv = pvapi.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st_pv.Set(
            Vt.Vec2fArray(
                [
                    Gf.Vec2f(0.0, 0.0),
                    Gf.Vec2f(tile, 0.0),
                    Gf.Vec2f(tile, tile),
                    Gf.Vec2f(0.0, tile),
                ]
            )
        )

        UsdPhysics.CollisionAPI.Apply(mesh_prim.GetPrim())

        tex_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "asset",
            "floor",
            "Material_Wood_Floor_002",
            "tex",
        )
        diffuse = os.path.join(tex_dir, "Wood_Floor_002_Diffiuse.jpg")
        normal = os.path.join(tex_dir, "Wood_Floor_002_Normal.jpg")
        has_diffuse = os.path.isfile(diffuse)
        has_normal = os.path.isfile(normal)

        mat_path = "/World/Looks/WoodFloorMat"
        material = UsdShade.Material.Define(stage, mat_path)

        shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
        shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
        shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
        shader.CreateIdAttr("OmniPBR")
        if has_diffuse:
            shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(diffuse))
        else:
            shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.34, 0.28, 0.22))
        if has_normal:
            shader.CreateInput("normalmap_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(normal))
            shader.CreateInput("enable_normalmap", Sdf.ValueTypeNames.Bool).Set(True)
        shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.6)
        shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(1.0, 1.0))
        shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
        material.CreateDisplacementOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
        material.CreateVolumeOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")

        UsdShade.MaterialBindingAPI.Apply(mesh_prim.GetPrim()).Bind(material)

    def _clear_mesh_collisions(self, root_prim_path: str):
        from pxr import UsdGeom, UsdPhysics

        stage = self.sim.stage
        for prim in stage.TraverseAll():
            path_str = str(prim.GetPath())
            if not path_str.startswith(root_prim_path):
                continue
            if not prim.IsA(UsdGeom.Mesh):
                continue
            try:
                if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                    prim.RemoveAPI(UsdPhysics.MeshCollisionAPI)
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    prim.RemoveAPI(UsdPhysics.CollisionAPI)
            except Exception:
                pass

    def _add_mesh_collisions(self, root_prim_path: str):
        from pxr import UsdGeom, UsdPhysics

        stage = self.sim.stage
        collision_count = 0
        for prim in stage.TraverseAll():
            path_str = str(prim.GetPath())
            if not path_str.startswith(root_prim_path):
                continue
            if not prim.IsA(UsdGeom.Mesh):
                continue
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI.Apply(prim)
                collision_count += 1
            if not prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                UsdPhysics.MeshCollisionAPI.Apply(prim)
            UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Set("meshSimplification")
        return collision_count

    def _bake_scale_into_meshes(self, root_prim_path: str, scale: tuple[float, float, float]):
        from pxr import Gf, UsdGeom, Vt

        stage = self.sim.stage
        sx, sy, sz = float(scale[0]), float(scale[1]), float(scale[2])

        for prim in stage.TraverseAll():
            path_str = str(prim.GetPath())
            if not path_str.startswith(root_prim_path):
                continue
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh_api = UsdGeom.Mesh(prim)
            pts = mesh_api.GetPointsAttr().Get()
            if pts is not None:
                scaled = Vt.Vec3fArray([Gf.Vec3f(p[0] * sx, p[1] * sy, p[2] * sz) for p in pts])
                mesh_api.GetPointsAttr().Set(scaled)
            normals = mesh_api.GetNormalsAttr().Get()
            if normals is not None:
                scaled_normals = []
                for n in normals:
                    nx = float(n[0]) / sx if abs(sx) > 1e-8 else float(n[0])
                    ny = float(n[1]) / sy if abs(sy) > 1e-8 else float(n[1])
                    nz = float(n[2]) / sz if abs(sz) > 1e-8 else float(n[2])
                    normal = Gf.Vec3f(nx, ny, nz)
                    length = normal.GetLength()
                    if length > 1e-8:
                        normal /= length
                    scaled_normals.append(normal)
                mesh_api.GetNormalsAttr().Set(Vt.Vec3fArray(scaled_normals))

        root_prim = stage.GetPrimAtPath(root_prim_path)
        xform = UsdGeom.Xformable(root_prim)
        for op in xform.GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                op.Set(Gf.Vec3f(1.0, 1.0, 1.0))

    def _create_proxy_box_collider(
        self,
        root_prim_path: str,
        size: tuple[float, float, float],
        offset: tuple[float, float, float],
        parent_scale: tuple[float, float, float],
    ):
        from pxr import Gf, UsdGeom, UsdPhysics

        stage = self.sim.stage
        proxy_path = f"{root_prim_path}/ColliderProxy"
        proxy_prim = stage.DefinePrim(proxy_path, "Cube")
        cube = UsdGeom.Cube(proxy_prim)
        cube.CreateSizeAttr(1.0)

        xform = UsdGeom.Xformable(proxy_prim)
        xform.ClearXformOpOrder()
        sx = float(parent_scale[0]) if abs(float(parent_scale[0])) > 1e-8 else 1.0
        sy = float(parent_scale[1]) if abs(float(parent_scale[1])) > 1e-8 else 1.0
        sz = float(parent_scale[2]) if abs(float(parent_scale[2])) > 1e-8 else 1.0
        local_offset = (float(offset[0]) / sx, float(offset[1]) / sy, float(offset[2]) / sz)
        local_size = (float(size[0]) / sx, float(size[1]) / sy, float(size[2]) / sz)
        xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*local_offset))
        xform.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*local_size))
        UsdGeom.Imageable(proxy_prim).MakeInvisible()

        if not proxy_prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI.Apply(proxy_prim)

    def _setup_table(self):
        from pxr import Gf, UsdGeom

        stage = self.sim.stage
        table_prim_path = "/World/envs/env_0/Table"
        table_prim = stage.DefinePrim(table_prim_path, "Xform")
        table_prim.GetReferences().ClearReferences()
        table_prim.GetReferences().AddReference(self.cfg.table_usd_path)

        xform = UsdGeom.Xformable(table_prim)
        xform.ClearXformOpOrder()
        xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*self.cfg.table_pos))
        if self.cfg.table_quat is not None:
            qw, qx, qy, qz = self._normalized_quat(self.cfg.table_quat)
            xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(qw, qx, qy, qz))
        elif abs(self.cfg.table_yaw_deg) > 1e-6:
            xform.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble).Set(float(self.cfg.table_yaw_deg))
        xform.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(
            Gf.Vec3d(self.cfg.table_scale, self.cfg.table_scale, self.cfg.table_scale)
        )

        if self.cfg.table_collision_shape == "box":
            self._clear_mesh_collisions(table_prim_path)
            self._create_proxy_box_collider(
                table_prim_path,
                self.cfg.table_box_collider_size,
                self.cfg.table_box_collider_offset,
                (self.cfg.table_scale, self.cfg.table_scale, self.cfg.table_scale),
            )
        else:
            self._bake_scale_into_meshes(
                table_prim_path, (self.cfg.table_scale, self.cfg.table_scale, self.cfg.table_scale)
            )
            self._add_mesh_collisions(table_prim_path)

    def _ensure_ids_ready(self):
        if self._left_arm_joint_ids is not None:
            return

        self._elevator_joint_ids, _ = self.robot.find_joints(self.cfg.elevator_joint_names)
        self._head_pitch_joint_ids, _ = self.robot.find_joints(["head_pitch_joint"])
        self._left_arm_joint_ids, _ = self.robot.find_joints(self.cfg.left_arm_joint_names)
        self._right_arm_joint_ids, _ = self.robot.find_joints(self.cfg.right_arm_joint_names)
        self._left_gripper_joint_ids, _ = self.robot.find_joints(self.cfg.left_gripper_joint_names)
        self._right_gripper_joint_ids, _ = self.robot.find_joints(self.cfg.right_gripper_joint_names)

        left_ee_ids, _ = self.robot.find_bodies(self.cfg.left_ee_body_name)
        right_ee_ids, _ = self.robot.find_bodies(self.cfg.right_ee_body_name)
        self._left_ee_body_id = int(left_ee_ids[0])
        self._right_ee_body_id = int(right_ee_ids[0])

        try:
            left_finger_1, _ = self.robot.find_bodies("left_gripper_link5_1")
            left_finger_2, _ = self.robot.find_bodies("left_gripper_link6_1")
            self._left_finger_body_ids = [int(left_finger_1[0]), int(left_finger_2[0])]
        except Exception:
            self._left_finger_body_ids = None

        try:
            right_finger_1, _ = self.robot.find_bodies("right_gripper_link5_1")
            right_finger_2, _ = self.robot.find_bodies("right_gripper_link6_1")
            self._right_finger_body_ids = [int(right_finger_1[0]), int(right_finger_2[0])]
        except Exception:
            self._right_finger_body_ids = None

    def _write_rigid_pose(
        self,
        rigid: RigidObject,
        pos: tuple[float, float, float] | torch.Tensor,
        quat: tuple[float, float, float, float] | torch.Tensor,
        env_ids: torch.Tensor,
    ):
        count = int(env_ids.numel())
        state = rigid.data.default_root_state[env_ids].clone()
        pos_t = torch.as_tensor(pos, dtype=torch.float32, device=self.device).reshape(1, 3).repeat(count, 1)
        quat_t = torch.as_tensor(quat, dtype=torch.float32, device=self.device).reshape(1, 4).repeat(count, 1)
        state[:, 0:3] = pos_t
        state[:, 3:7] = quat_t
        state[:, 7:] = 0.0
        rigid.write_root_state_to_sim(state, env_ids=env_ids)

    def _robot_body_pos_w(self) -> torch.Tensor:
        body_link_pos_w = getattr(self.robot.data, "body_link_pos_w", None)
        if body_link_pos_w is not None:
            return body_link_pos_w
        return self.robot.data.body_pos_w

    def _robot_body_pose_w(self) -> torch.Tensor:
        body_link_pose_w = getattr(self.robot.data, "body_link_pose_w", None)
        if body_link_pose_w is not None:
            return body_link_pose_w
        return self.robot.data.body_pose_w

    def _quat_rotate(self, quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        quat = quat.reshape(-1, 4)
        vec = vec.reshape(-1, 3)
        qw = quat[:, 0:1]
        q_xyz = quat[:, 1:4]
        twice_cross = 2.0 * torch.cross(q_xyz, vec, dim=-1)
        return vec + qw * twice_cross + torch.cross(q_xyz, twice_cross, dim=-1)

    def _reset_idx(self, env_ids: torch.Tensor):
        super()._reset_idx(env_ids)
        self._ensure_ids_ready()

        default_pos = self.robot.data.default_joint_pos[env_ids].clone()
        default_vel = self.robot.data.default_joint_vel[env_ids].clone()
        self.robot.write_joint_state_to_sim(default_pos, default_vel, env_ids=env_ids)
        self.robot.set_joint_position_target(default_pos, env_ids=env_ids)

        primary_state = self.primary_box.data.default_root_state[env_ids].clone()
        primary_state[:, 0:3] += self.scene.env_origins[env_ids]
        primary_state[:, 7:] = 0.0
        self.primary_box.write_root_state_to_sim(primary_state, env_ids=env_ids)

        secondary_state = self.secondary_box.data.default_root_state[env_ids].clone()
        secondary_state[:, 0:3] += self.scene.env_origins[env_ids]
        secondary_state[:, 7:] = 0.0
        self.secondary_box.write_root_state_to_sim(secondary_state, env_ids=env_ids)

        self.set_gripper_state(0.10, 0.10, env_ids=env_ids)
        self.robot.write_data_to_sim()
        self.primary_box.write_data_to_sim()
        self.secondary_box.write_data_to_sim()
        self._step_count = 0

    def _apply_action(self):
        self._ensure_ids_ready()

        actions = self._actions
        elevator_action = actions[:, 0:1]
        left_arm_action = actions[:, 1:7]
        right_arm_action = actions[:, 7:13]

        current_pos = self.robot.data.joint_pos
        elevator_current = current_pos[:, self._elevator_joint_ids]
        left_arm_current = current_pos[:, self._left_arm_joint_ids]
        right_arm_current = current_pos[:, self._right_arm_joint_ids]

        elevator_target = elevator_current + elevator_action * self.cfg.action_scale * 0.5
        left_arm_target = left_arm_current + left_arm_action * self.cfg.action_scale
        right_arm_target = right_arm_current + right_arm_action * self.cfg.action_scale

        self.robot.set_joint_position_target(elevator_target, joint_ids=self._elevator_joint_ids)
        self.robot.set_joint_position_target(left_arm_target, joint_ids=self._left_arm_joint_ids)
        self.robot.set_joint_position_target(right_arm_target, joint_ids=self._right_arm_joint_ids)

        head_pitch_target = self.robot.data.default_joint_pos[:, self._head_pitch_joint_ids]
        self.robot.set_joint_position_target(head_pitch_target, joint_ids=self._head_pitch_joint_ids)
        self._step_count += 1

    def _pre_physics_step(self, actions: torch.Tensor):
        self._actions = actions
        self._apply_action()

    def _get_observations(self) -> Dict[str, torch.Tensor]:
        self._ensure_ids_ready()

        joint_pos = self.robot.data.joint_pos
        elevator_pos = joint_pos[:, self._elevator_joint_ids]
        left_arm_pos = joint_pos[:, self._left_arm_joint_ids]
        right_arm_pos = joint_pos[:, self._right_arm_joint_ids]

        joint_vel = self.robot.data.joint_vel
        elevator_vel = joint_vel[:, self._elevator_joint_ids]
        left_arm_vel = joint_vel[:, self._left_arm_joint_ids]
        right_arm_vel = joint_vel[:, self._right_arm_joint_ids]

        joint_efforts = self.robot.data.applied_torque
        elevator_effort = joint_efforts[:, self._elevator_joint_ids]
        left_arm_effort = joint_efforts[:, self._left_arm_joint_ids]
        right_arm_effort = joint_efforts[:, self._right_arm_joint_ids]

        body_pos = self.robot.data.body_pos_w
        left_ee_pos = body_pos[:, self._left_ee_body_id, :]
        right_ee_pos = body_pos[:, self._right_ee_body_id, :]
        lego_pos = self.primary_box.data.root_pos_w

        left_ee_to_lego = torch.norm(left_ee_pos - lego_pos, dim=-1, keepdim=True)
        right_ee_to_lego = torch.norm(right_ee_pos - lego_pos, dim=-1, keepdim=True)

        obs = torch.cat(
            [
                elevator_pos,
                left_arm_pos,
                right_arm_pos,
                elevator_vel,
                left_arm_vel,
                right_arm_vel,
                elevator_effort,
                left_arm_effort,
                right_arm_effort,
                left_ee_pos,
                right_ee_pos,
                lego_pos,
                left_ee_to_lego,
                right_ee_to_lego,
            ],
            dim=-1,
        )
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        self._ensure_ids_ready()

        body_pos = self.robot.data.body_pos_w
        left_ee_pos = body_pos[:, self._left_ee_body_id, :]
        right_ee_pos = body_pos[:, self._right_ee_body_id, :]
        lego_pos = self.primary_box.data.root_pos_w

        left_dist = torch.norm(left_ee_pos - lego_pos, dim=-1)
        right_dist = torch.norm(right_ee_pos - lego_pos, dim=-1)
        approach_reward = torch.exp(-2.0 * (left_dist + right_dist))

        lego_world_z = lego_pos[:, 2]
        env_origin_z = self.scene.env_origins[:, 2]
        lego_local_z = lego_world_z - env_origin_z
        table_height = 1.1
        lift_reward = torch.clamp(lego_local_z - table_height, min=0.0) * 10.0
        success = lego_local_z > (table_height + self.cfg.success_lift_height)
        success_reward = success.float() * self.cfg.rew_success

        joint_vel = self.robot.data.joint_vel
        left_arm_vel = joint_vel[:, self._left_arm_joint_ids]
        right_arm_vel = joint_vel[:, self._right_arm_joint_ids]
        vel_penalty = (
            torch.mean(left_arm_vel**2, dim=-1) + torch.mean(right_arm_vel**2, dim=-1)
        ) * self.cfg.penalty_velocity

        ee_distance = torch.norm(left_ee_pos - right_ee_pos, dim=-1)
        collision_penalty = torch.where(
            ee_distance < self.cfg.min_ee_distance,
            (self.cfg.min_ee_distance - ee_distance) * self.cfg.penalty_self_collision,
            torch.zeros_like(ee_distance),
        )

        joint_pos = self.robot.data.joint_pos
        left_arm_pos = joint_pos[:, self._left_arm_joint_ids]
        right_arm_pos = joint_pos[:, self._right_arm_joint_ids]
        joint_limit = 2.5
        left_limit_violation = torch.sum(torch.clamp(torch.abs(left_arm_pos) - joint_limit, min=0.0), dim=-1)
        right_limit_violation = torch.sum(torch.clamp(torch.abs(right_arm_pos) - joint_limit, min=0.0), dim=-1)
        joint_limit_penalty = (left_limit_violation + right_limit_violation) * self.cfg.penalty_joint_limit

        return (
            approach_reward * self.cfg.rew_approach
            + lift_reward * self.cfg.rew_lift
            + success_reward
            - vel_penalty
            - collision_penalty
            - joint_limit_penalty
        )

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        if getattr(self.cfg, "teleop_mode", False):
            terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            truncated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            return terminated, truncated

        lego_world_z = self.primary_box.data.root_pos_w[:, 2]
        env_origin_z = self.scene.env_origins[:, 2]
        lego_local_z = lego_world_z - env_origin_z
        lego_dropped = lego_local_z < self.cfg.lego_drop_height
        table_height = 1.1
        success = lego_local_z > (table_height + self.cfg.success_lift_height)
        terminated = lego_dropped | success

        time_out = self.episode_length_buf >= self.max_episode_length
        truncated = time_out & ~terminated
        return terminated, truncated

    def get_current_ee_poses_world(self):
        self._ensure_ids_ready()
        body_pose_w = self._robot_body_pose_w()
        left_pose = body_pose_w[0, self._left_ee_body_id].detach().cpu().numpy()
        right_pose = body_pose_w[0, self._right_ee_body_id].detach().cpu().numpy()
        return left_pose, right_pose

    def get_current_grasp_centers_world(self):
        self._ensure_ids_ready()
        body_pose_w = self._robot_body_pose_w()

        left_pose = body_pose_w[0, self._left_ee_body_id]
        right_pose = body_pose_w[0, self._right_ee_body_id]
        left_offset = torch.tensor(self._LEFT_EE_TO_GRASP_CENTER, dtype=torch.float32, device=self.device)
        right_offset = torch.tensor(self._RIGHT_EE_TO_GRASP_CENTER, dtype=torch.float32, device=self.device)

        left_center = left_pose[0:3] + self._quat_rotate(left_pose[3:7], left_offset)[0]
        right_center = right_pose[0:3] + self._quat_rotate(right_pose[3:7], right_offset)[0]

        return left_center.detach().cpu().numpy(), right_center.detach().cpu().numpy()

    def get_current_ee_poses_body(self):
        self._ensure_ids_ready()
        root_pose_w = self.robot.data.root_pose_w
        root_pos = root_pose_w[:, 0:3]
        root_quat = root_pose_w[:, 3:7]

        body_pose_w = self._robot_body_pose_w()
        left_pose_w = body_pose_w[:, self._left_ee_body_id]
        right_pose_w = body_pose_w[:, self._right_ee_body_id]

        left_pos_b, left_quat_b = subtract_frame_transforms(
            root_pos, root_quat, left_pose_w[:, 0:3], left_pose_w[:, 3:7]
        )
        right_pos_b, right_quat_b = subtract_frame_transforms(
            root_pos, root_quat, right_pose_w[:, 0:3], right_pose_w[:, 3:7]
        )
        left_pose_b = torch.cat([left_pos_b, left_quat_b], dim=-1)[0].detach().cpu().numpy()
        right_pose_b = torch.cat([right_pos_b, right_quat_b], dim=-1)[0].detach().cpu().numpy()
        return left_pose_b, right_pose_b

    def place_primary_box(
        self,
        position: tuple[float, float, float] | None = None,
        quat: tuple[float, float, float, float] | None = None,
    ):
        if position is None:
            position = self.cfg.primary_box_init_pos
        target_pos = tuple(float(value) for value in position)
        target_quat = tuple(float(value) for value in (quat if quat is not None else self.cfg.primary_box_init_quat))
        env_ids = torch.tensor([0], dtype=torch.long, device=self.device)
        self._write_rigid_pose(self.primary_box, target_pos, target_quat, env_ids)
        return target_pos

    def place_primary_box_between_ee(self, y_offset: float = 0.0, z_offset: float = 0.0):
        # Legacy wrapper: primary box spawning now uses explicit world coordinates.
        target_pos = (
            float(self.cfg.primary_box_init_pos[0]),
            float(self.cfg.primary_box_init_pos[1] + y_offset),
            float(self.cfg.primary_box_init_pos[2] + z_offset),
        )
        return self.place_primary_box(target_pos)

    def place_secondary_box_on_table(
        self,
        position: tuple[float, float, float] | None = None,
        quat: tuple[float, float, float, float] | None = None,
    ):
        target_pos = list(position) if position is not None else list(self.cfg.secondary_box_init_pos)
        # target_pos[2] = self.cfg.table_pos[2] + self._MAIN_TABLE_TOP_OFFSET_Z + self._CRATE_XY_BOTTOM_OFFSET_Z
        target_quat = tuple(float(value) for value in (quat if quat is not None else self.cfg.secondary_box_init_quat))
        env_ids = torch.tensor([0], dtype=torch.long, device=self.device)
        self._write_rigid_pose(
            self.secondary_box,
            tuple(target_pos),
            target_quat,
            env_ids,
        )
        return tuple(target_pos)

    def get_primary_box_pose_world(self):
        pose = self.primary_box.data.root_pose_w[0]
        return pose.detach().cpu().numpy().astype("float32")

    def get_secondary_box_pose_world(self):
        pose = self.secondary_box.data.root_pose_w[0]
        return pose.detach().cpu().numpy().astype("float32")

    def set_gripper_state(self, left_state: float, right_state: float, env_ids: torch.Tensor | None = None):
        self._ensure_ids_ready()

        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        count = int(env_ids.numel())

        left_angle = float(left_state) * 0.82
        right_angle = float(right_state) * 0.82

        left_targets = torch.tensor(
            [[left_angle, left_angle, -left_angle, -left_angle, -left_angle, left_angle]],
            dtype=torch.float32,
            device=self.device,
        ).repeat(count, 1)
        right_targets = torch.tensor(
            [[-right_angle, -right_angle, right_angle, right_angle, right_angle, -right_angle]],
            dtype=torch.float32,
            device=self.device,
        ).repeat(count, 1)

        self.robot.set_joint_position_target(left_targets, joint_ids=self._left_gripper_joint_ids, env_ids=env_ids)
        self.robot.set_joint_position_target(right_targets, joint_ids=self._right_gripper_joint_ids, env_ids=env_ids)

    def _get_camera_output(self, camera: TiledCamera, data_type: str, env_id: int = 0) -> torch.Tensor | None:
        if data_type not in camera.data.output:
            return None
        return camera.data.output[data_type][env_id]

    def get_rgb(self, env_id: int = 0) -> torch.Tensor | None:
        return self._get_camera_output(self.head_camera, "rgb", env_id)

    def get_head_rgb(self, env_id: int = 0) -> torch.Tensor | None:
        return self.get_rgb(env_id)

    def get_depth(self, env_id: int = 0) -> torch.Tensor | None:
        return self._get_camera_output(self.head_camera, "depth", env_id)

    def get_head_depth(self, env_id: int = 0) -> torch.Tensor | None:
        return self.get_depth(env_id)

    def get_left_wrist_rgb(self, env_id: int = 0) -> torch.Tensor | None:
        return self._get_camera_output(self.left_wrist_camera, "rgb", env_id)

    def get_right_wrist_rgb(self, env_id: int = 0) -> torch.Tensor | None:
        return self._get_camera_output(self.right_wrist_camera, "rgb", env_id)
