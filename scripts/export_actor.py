#!/usr/bin/env python3
"""Scaffold entrypoint for actor export."""

from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="Actor export scaffold for RM65 Stack Lab.")
    parser.add_argument("--config", default="configs/deployment/actor_export.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/latest.pt")
    args = parser.parse_args()

    print("RM65 Stack Lab: export_actor.py")
    print(f"Export config: {args.config}")
    print(f"Checkpoint   : {args.checkpoint}")
    print("")
    print("Planned export behavior:")
    print("- export actor-only artifact")
    print("- exclude critic from deployment")
    print("- attach runtime observation adapter metadata")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
