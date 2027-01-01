#!/usr/bin/env python3
"""Verify a continuation checkpoints its warm-start lineage and trained private adapter."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trained", type=Path, required=True)
    args = ap.parse_args()
    trained = torch.load(args.trained, map_location="cpu", weights_only=True)
    warm = trained["extra"].get("drift_warm_start")
    if not warm:
        raise SystemExit("checkpoint lacks warm-start lineage")
    source = Path(warm["checkpoint"])
    if sha256(source) != warm["checkpoint_sha256"]:
        raise SystemExit("warm-start source checkpoint hash changed")
    sd = trained["model"]
    scale = sd.get("private_tokens.output_scale")
    if scale is None or not torch.isfinite(scale).all() or float(scale.abs()) == 0.0:
        raise SystemExit("private conditioning gate did not train")
    old = torch.load(source, map_location="cpu", weights_only=True)["ema"]
    changed = sum(1 for n in old if n in sd and not torch.equal(old[n], sd[n]))
    if changed == 0:
        raise SystemExit("warm-started public network did not change")
    nonfinite = [n for n, t in sd.items() if t.is_floating_point() and not torch.isfinite(t).all()]
    if nonfinite:
        raise SystemExit(f"non-finite trained tensors: {nonfinite[:8]}")
    print(json.dumps({
        "trained_checkpoint": str(args.trained),
        "warm_start_source": str(source),
        "copied_parameters_at_init": warm["copied_parameters"],
        "fresh_parameters_at_init": warm["fresh_parameters"],
        "public_parameters_changed": changed,
        "private_gate": float(scale),
        "nonfinite_tensors": 0,
        "status": "PASS",
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
