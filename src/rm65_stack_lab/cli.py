"""Small CLI for inspecting the clean project scaffold."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from rm65_stack_lab.tasks.dual_arm_box_stacking import build_default_task_spec
from rm65_stack_lab.training.stages import build_default_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RM65 Stack Lab utility CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("show-task", help="Print the default task spec as JSON.")
    subparsers.add_parser("show-pipeline", help="Print the default training pipeline as JSON.")
    subparsers.add_parser("show-layout", help="Print a short description of the project layout.")

    args = parser.parse_args(argv)

    if args.command == "show-task":
        print(json.dumps(asdict(build_default_task_spec()), indent=2))
        return 0
    if args.command == "show-pipeline":
        pipeline = [asdict(stage) for stage in build_default_pipeline()]
        print(json.dumps(pipeline, indent=2))
        return 0
    if args.command == "show-layout":
        print("configs/: task, training, and deployment templates")
        print("docs/: architecture notes and roadmap")
        print("scripts/: stage-specific entrypoints")
        print("src/rm65_stack_lab/tasks/: clean task definitions")
        print("src/rm65_stack_lab/training/: stage metadata and future trainers")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
