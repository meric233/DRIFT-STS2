#!/usr/bin/env python3
"""Audit a SpireNet EMA checkpoint and record its frozen-encoder boundary."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from drift_sts2 import (
    classify_parameter_names,
    snapshot_parameters,
    write_manifest,
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def public_tokenizer_config(config: dict) -> dict:
    """Drop the checkpoint author's machine-local file path."""

    return {key: value for key, value in config.items() if key != "removal_ratings"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--character", required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--game-build", required=True)
    parser.add_argument("--spirenet-commit", required=True)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args()

    actual_sha256 = file_sha256(args.checkpoint)
    if actual_sha256 != args.expected_sha256:
        raise SystemExit(
            f"checkpoint SHA-256 mismatch: expected {args.expected_sha256}, got {actual_sha256}"
        )

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    weights = checkpoint["ema"]
    frozen, trainable = classify_parameter_names(weights.keys())
    snapshot = snapshot_parameters(weights, frozen)
    extra = checkpoint["extra"]
    metadata = {
        "character": args.character,
        "game_build": args.game_build,
        "spirenet_release": args.release,
        "spirenet_commit": args.spirenet_commit,
        "checkpoint_file": args.checkpoint.name,
        "checkpoint_sha256": actual_sha256,
        "checkpoint_format": checkpoint["format"],
        "counters": checkpoint["counters"],
        "model_config": extra["model_config"],
        "tokenizer_config": public_tokenizer_config(extra["tokenizer"]),
        "vocab_hash": extra["vocab_hash"],
        "catalog_hash": extra["catalog_hash"],
        "frozen_encoder_parameter_count": len(frozen),
        "trainable_policy_parameter_count": len(trainable),
        "note": (
            "Hashes cover the released EMA state dictionary. Model loading and "
            "optimizer enforcement are verified separately by the checkpoint smoke."
        ),
    }
    write_manifest(args.output, snapshot, metadata=metadata)
    print(json.dumps({
        "output": str(args.output),
        "checkpoint_sha256": actual_sha256,
        "frozen_encoder_parameters": len(frozen),
        "trainable_policy_parameters": len(trainable),
    }, indent=2))


if __name__ == "__main__":
    main()
