#!/usr/bin/env python3
"""Synchronize one completed SpireNet run directory to W&B."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drift_sts2.wandb_sync import sync_run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--entity", default="meric233")
    parser.add_argument("--project", default="drift-sts2")
    parser.add_argument("--mode", choices=("offline", "online"), default="offline")
    args = parser.parse_args()
    print(sync_run(args.run_dir, entity=args.entity, project=args.project, mode=args.mode))


if __name__ == "__main__":
    main()
