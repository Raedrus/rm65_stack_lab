# Roadmap

## M0: Scaffold

- repository layout
- task spec
- config templates
- script entrypoints

## M1: Isaac Lab Scene

- dual-arm RM65 asset registration
- table and two-box scene
- reset sampler
- visual debugging tools

## M2: Demonstration Source

- privileged scripted expert or planner
- optional teleop recorder
- trajectory writer for multimodal data

## M3: MDF Prior

- dataset loader
- modality encoders
- masked multimodal diffusion training
- policy-mode sampling for macro actions

## M4: PPO Residual

- low-dimensional actor observations
- privileged critic observations
- reward manager
- curriculum scheduler

## M5: Transfer

- actor export
- runtime observation adapter
- current preprocessing
- safety limits and rollout monitor

## Acceptance Criteria

The first milestone worth calling a success is:

- one arm can place a box onto a fixed base box in sim
- PPO only activates in the near-contact region
- actor runs without privileged inputs
- randomization does not collapse success

