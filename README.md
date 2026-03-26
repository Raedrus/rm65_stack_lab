# RM65 Stack Lab

Standalone Isaac Lab project for diffusion + reinforcement learning on dual-arm box stacking with the Realman RM65-B platform.

This repository is intentionally a clean-room start. It does not reuse the layout or assumptions of the current `fuwei_isaac` project.

## Design Principles

- Keep the new project independent from legacy experiments.
- Separate offline multimodal modeling from online contact control.
- Use privileged simulation signals only during training.
- Keep the online RL policy low-dimensional enough for fast vectorized Isaac Lab training.
- Build the task with a curriculum instead of jumping straight to full dual-arm stacking.

## V1 Scope

For the first usable version, the platform is dual-arm, but the control roles are asymmetric:

- One arm places the top box.
- One arm stabilizes the stack or base object.
- The diffusion model handles macro trajectory or subgoal prediction.
- The PPO actor handles residual contact correction, release, and recovery.

This keeps the project aligned with the long-term dual-arm goal without forcing the hardest version of the problem on day one.

## Repository Layout

```text
rm65_stack_lab/
  configs/
    deployment/
    task/
    training/
  docs/
  scripts/
  src/rm65_stack_lab/
    deployment/
    envs/
    models/
    tasks/
    training/
```

## Current Status

The repository now contains:

- A project brief and updated architecture notes.
- Task, training, and deployment config templates.
- A Python package scaffold.
- A first `MDF-lite` offline training path for low-dimensional multimodal demonstrations.
- Placeholder entrypoints for demo collection, PPO training, and export.

## Suggested Next Build Order

1. Import or define the dual-arm RM65 asset and scene assembly.
2. Implement the box stacking task spec in Isaac Lab.
3. Build a privileged expert or teleop pipeline for demonstration generation.
4. Implement the MDF dataset format and offline training loop.
5. Implement the asymmetric PPO residual environment.
6. Add export and deployment wrappers for the actor.

## Quick Start

From this folder:

```bash
source /home/rae/miniconda3/etc/profile.d/conda.sh
conda activate lab
PYTHONPATH=src python3 -m rm65_stack_lab.cli show-task
PYTHONPATH=src python3 -m rm65_stack_lab.cli show-pipeline
python3 scripts/collect_demos.py
python3 scripts/train_mdf.py --synthetic-demo --epochs 2
python3 scripts/train_ppo_residual.py
```
