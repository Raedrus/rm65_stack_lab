#!/usr/bin/env python3
"""Scaffold entrypoint for residual PPO training with an asymmetric critic."""

from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="Residual PPO scaffold for RM65 Stack Lab.")
    parser.add_argument("--config", default="configs/training/ppo_residual.yaml")
    parser.add_argument("--num-envs", type=int, default=4096)
    args = parser.parse_args()

    print("RM65 Stack Lab: train_ppo_residual.py")
    print(f"Training config: {args.config}")
    print(f"Num envs       : {args.num_envs}")
    print("")
    print("Planned RL role:")
    print("- near-contact corrective control")
    print("- realistic actor observations only")
    print("- privileged critic observations in simulation")
    print("- curriculum-driven reset distribution")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
