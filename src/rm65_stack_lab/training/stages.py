"""Training stage metadata for the clean-room project."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class TrainingStage:
    name: str
    objective: str
    inputs: list[str]
    outputs: list[str]
    notes: str


def build_default_pipeline() -> list[TrainingStage]:
    return [
        TrainingStage(
            name="dataset_generation",
            objective="Collect successful stacking trajectories with privileged expert guidance or teleoperation.",
            inputs=["Isaac Lab scene", "expert controller or teleop device", "two-box task resets"],
            outputs=["multimodal demonstration dataset"],
            notes="Use simulation first so demos are abundant and labels can include privileged object state.",
        ),
        TrainingStage(
            name="mdf_prior",
            objective="Train a multimodal diffusion model over observations, actions, rewards, and privileged object state.",
            inputs=["demonstration dataset", "partial observations", "privileged modalities during training"],
            outputs=["macro prior or subgoal generator"],
            notes="The model acts as a prior over approach, alignment, descent, and release intent.",
        ),
        TrainingStage(
            name="ppo_residual",
            objective="Train a residual contact controller with asymmetric actor-critic PPO.",
            inputs=["Isaac Lab near-contact environment", "macro prior guidance", "realistic actor observations", "privileged critic observations"],
            outputs=["deployable actor checkpoint"],
            notes="Keep the actor low-dimensional and focused on contact correction and recovery.",
        ),
        TrainingStage(
            name="deployment",
            objective="Export the actor and attach runtime observation preprocessing for the real robot.",
            inputs=["trained actor", "runtime adapter", "safety limits"],
            outputs=["onnx or torchscript artifact"],
            notes="The critic is discarded after training.",
        ),
    ]
