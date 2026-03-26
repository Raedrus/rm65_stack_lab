"""Clean task definition for dual-arm RM65 box stacking."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class ObservationSpec:
    actor: list[str]
    critic: list[str]


@dataclass(slots=True)
class ActionSpec:
    macro: list[str]
    residual: list[str]


@dataclass(slots=True)
class CurriculumStage:
    name: str
    goal: str


@dataclass(slots=True)
class TaskSpec:
    name: str
    robot: str
    sim_backend: str
    scope: str
    roles: list[str]
    phases: list[str]
    observations: ObservationSpec
    actions: ActionSpec
    randomization: list[str]
    curriculum: list[CurriculumStage]


def build_default_task_spec() -> TaskSpec:
    return TaskSpec(
        name="dual_arm_box_stacking",
        robot="realman_rm65_b_dual_arm",
        sim_backend="isaac_lab",
        scope="v1 asymmetric dual-arm stacking: placer + stabilizer",
        roles=["placer", "stabilizer"],
        phases=["approach", "align", "descend", "place", "release", "retreat", "recover"],
        observations=ObservationSpec(
            actor=[
                "joint_position_history",
                "joint_velocity_history",
                "current_delta_history",
                "filtered_contact_estimate",
                "partial_depth_or_point_cloud_embedding",
                "target_pose_memory",
                "phase_token",
            ],
            critic=[
                "exact_box_poses",
                "exact_relative_transforms",
                "clean_contact_wrench",
                "stable_stack_flag",
            ],
        ),
        actions=ActionSpec(
            macro=["ee_subgoal_xyz", "ee_subgoal_yaw", "release_logit"],
            residual=[
                "delta_x",
                "delta_y",
                "delta_z",
                "delta_yaw",
                "stabilizer_bias",
                "release_logit",
                "compliance_scale",
            ],
        ),
        randomization=[
            "box_mass",
            "box_friction",
            "box_size_tolerance",
            "box_center_of_mass",
            "camera_extrinsics",
            "current_bias_drift",
            "current_gaussian_noise",
            "actuator_delay",
            "actuator_stiction",
            "table_height",
        ],
        curriculum=[
            CurriculumStage("over_target_spawn", "top box starts aligned above target"),
            CurriculumStage("xy_yaw_offset", "add XY and yaw misalignment"),
            CurriculumStage("release_and_retreat", "require stable release and clean retreat"),
            CurriculumStage("stabilizer_arm", "enable active support-arm stabilization"),
            CurriculumStage("full_pick_and_stack", "expand to full task distribution"),
        ],
    )
