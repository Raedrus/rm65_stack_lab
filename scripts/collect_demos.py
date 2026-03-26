#!/usr/bin/env python3
"""Scaffold entrypoint for simulated or teleoperated demonstration collection."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Demonstration collection scaffold for RM65 Stack Lab.")
    parser.add_argument("--config", default="configs/task/dual_arm_box_stacking.yaml")
    parser.add_argument("--output-dir", default="data/demos")
    args = parser.parse_args()

    print("RM65 Stack Lab: collect_demos.py")
    print(f"Task config: {args.config}")
    print(f"Output dir : {args.output_dir}")
    print("")
    print("Next implementation targets:")
    print("- Isaac Lab scene construction for dual-arm box stacking")
    print("- privileged scripted expert and/or teleop capture")
    print("- multimodal trajectory writer for MDF training")
    print("")
    print(f"Expected output root: {Path(args.output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
