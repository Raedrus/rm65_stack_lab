# Architecture

## Goal

Train a dual-arm RM65-B system in Isaac Lab to stack boxes in simulation first, with the option to revisit sim-to-real later.

## Clean V1 Decision

The project uses a consistent split:

- `MDF` learns a multimodal prior over approach, alignment, descent, and short-horizon object-centric intent.
- `PPO` learns a residual contact controller with an asymmetric critic.

For `v1`, we do **not** directly fuse two independent policies at deployment time, and we do **not** rely on full end-to-end PPO from scratch.

## Updated Pipeline

```mermaid
flowchart TB
    subgraph A["Pipeline A: Demonstration Data"]
        direction TB
        SimTask["Isaac Lab box stacking task<br/><i>privileged scripted expert or teleop</i>"]
        DemoSet[("Saved multimodal trajectories<br/>state, action, reward, contact,<br/>optional visual embedding")]
        SimTask --> DemoSet
    end

    subgraph B["Pipeline B: Train Diffusion Macro Policy"]
        direction TB
        MDFTrain["Train MDF-lite offline<br/><i>time x modality noise masking</i>"]
        MDFModel(("Saved model:<br/>MDF_macro.pt"))
        DemoSet --> MDFTrain --> MDFModel
    end

    subgraph C["Pipeline C: Train Residual RL"]
        direction TB
        ResidualEnv["Isaac Lab near-contact stacking env<br/><i>harder XY/Yaw offsets and contact cases</i>"]
        MacroPrior["Macro subgoal from MDF<br/><i>approach / align / descend</i>"]
        ActorObs["Actor obs:<br/>local state, contact history, phase"]
        ResidualActor["Residual PPO actor<br/><i>micro correction, release, recovery</i>"]
        Critic["Privileged critic<br/><i>exact object poses and clean contacts</i>"]
        RLModel(("Saved model:<br/>Residual_actor.pt"))

        MDFModel --> MacroPrior --> ResidualActor
        ResidualEnv --> ActorObs --> ResidualActor
        ResidualEnv -. privileged state .-> Critic -. advantage .-> ResidualActor
        ResidualActor -->|residual action| ResidualEnv
        ResidualActor --> RLModel
    end

    subgraph D["Pipeline D: Simulation Evaluation"]
        direction TB
        Fusion{"Macro + Residual"}
        Eval["Stack boxes in Isaac Lab"]
        MDFModel --> Fusion
        RLModel --> Fusion
        Fusion --> Eval
    end
```

## Why This Split

- Diffusion solves sparse-exploration and multimodal trajectory ambiguity.
- Residual PPO is better suited to fast contact correction and recovery.
- Asymmetric training lets the critic use perfect simulation signals without making the deployed policy dependent on them.
- Isaac Lab throughput stays manageable because the PPO policy can remain low-dimensional.

## Controller Structure

### Macro Policy

The macro policy is an MDF model trained offline on demonstrations. It predicts one or more of:

- short-horizon end-effector subgoals
- object-relative descent actions
- release timing
- phase labels

The MDF model is allowed to use privileged modalities during training, such as exact box pose or full object geometry, but these are excluded at deployment.

### Residual Contact Policy

The residual PPO actor should kick in slightly before contact rather than waiting for hard contact. It outputs small corrective actions such as:

- Cartesian translation residuals
- yaw correction
- release trigger
- compliance or force-bias scalar

The critic additionally sees privileged state:

- exact box poses
- contact states
- clean torques or wrenches
- insertion or stacking success signals

## Observation Design

### Actor

The deployed actor should only depend on signals we realistically expect on hardware:

- joint positions and velocities
- history of motor current deltas or current-derived contact features
- filtered contact estimate
- partial depth or point-cloud embedding
- memory of target box pose estimate
- phase token or task progress estimate

### Critic

The critic may additionally observe:

- exact object transforms
- exact relative transforms between grippers and boxes
- clean simulated contact wrench
- success margins
- stable-stack flags

## Task Decomposition

The clean task breakdown is:

1. approach
2. align
3. descend
4. place
5. release
6. retreat
7. recover if unstable

The project should not start with all phases equally randomized. Instead, curriculum should progressively expand the reset distribution.

## Curriculum

Recommended order:

1. Top box already grasped, spawned directly above target.
2. Add random XY and yaw offsets.
3. Add release stability and retreat.
4. Add support-arm stabilization.
5. Add full pick-and-stack.
6. Add harder occlusion and current corruption.

## Domain Randomization

Randomize the factors most likely to break sim-to-real transfer:

- box mass and center of mass
- friction
- box dimensions within tolerance
- table height
- initial object pose error
- camera extrinsics
- latency
- current bias drift
- current Gaussian noise
- stiction and actuator deadband

## Non-Goals for V1

- Full symmetric bimanual dexterity from day one
- End-to-end raw-image PPO at massive scale
- Direct real-world teleop-only data collection as the only source of demos
- Tight coupling between MDF internals and PPO internals before the task is stable
