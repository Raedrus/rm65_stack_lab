#!/usr/bin/env python3
"""Train an MDF-lite model on multimodal demonstration windows."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rm65_stack_lab.training.mdf_trainer import train_from_args


def main() -> int:
    parser = argparse.ArgumentParser(description="Train MDF-lite for RM65 Stack Lab.")
    parser.add_argument("--config", default="configs/training/mdf.yaml", help="YAML config path.")
    parser.add_argument(
        "--dataset-dir",
        default="data/diffusion_demos",
        help="Root folder containing the recorded collect_diffusion_demos.py episode_* dirs.",
    )
    parser.add_argument("--output-dir", default=None, help="Override checkpoint output directory.")
    parser.add_argument("--device", default=None, help="Override device, e.g. cpu or cuda.")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--synthetic-demo", action="store_true", help="Write a tiny synthetic dataset before training.")
    parser.add_argument("--synthetic-episodes", type=int, default=32, help="Number of synthetic episodes to generate.")
    parser.add_argument("--synthetic-length", type=int, default=64, help="Length of each synthetic episode.")
    args = parser.parse_args()

    return train_from_args(args)


if __name__ == "__main__":
    raise SystemExit(main())
