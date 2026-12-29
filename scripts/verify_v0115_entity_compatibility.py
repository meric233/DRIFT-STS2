#!/usr/bin/env python3
"""Verify append-only entity compatibility for the v0.115 model migration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/spirenet/py"))

import torch

from spire.vocab import Catalog, Vocab
from spire.vocab_migration import assert_append_only_vocab


EXPECTED_ADDED = {
    "enum:StaticHoverTip": ["Melody"],
    "power": ["MOCK_AFTER_CARD_DRAWN_POWER"],
    "var_name": ["CalculatedBlockGains", "TunePower"],
}
EXPECTED_NEWLY_RETIRED = {"power": ["MOCK_AFTER_CARD_DRAWN_POWER"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-vocab", type=Path, required=True)
    parser.add_argument("--new-vocab", type=Path, required=True)
    parser.add_argument("--new-catalog", type=Path, required=True)
    parser.add_argument(
        "--checkpoint-pair",
        action="append",
        default=[],
        metavar="ORIGINAL=MIGRATED",
        help="Verify that a v0.115 metadata migration changed no EMA tensor.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    old = Vocab.load(args.old_vocab)
    new = Vocab.load(args.new_vocab)
    diff = assert_append_only_vocab(old, new)
    if diff["added"] != EXPECTED_ADDED or diff["newly_retired"] != EXPECTED_NEWLY_RETIRED:
        raise SystemExit(f"unexpected vocabulary difference: {diff}")
    if new.game_version != "v0.115.0":
        raise SystemExit(f"new vocabulary game version is {new.game_version!r}")
    expected_dll = "395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0"
    if new.raw.get("sts2_sha256") != expected_dll:
        raise SystemExit("new vocabulary does not identify the verified v0.115.0 assembly")
    if new.vocab_version != old.vocab_version + 1:
        raise SystemExit("append-only vocabulary version did not increase by one")

    catalog = Catalog.load(args.new_catalog, new)
    if int(catalog.hash) == int(old.hash):
        raise SystemExit("new catalog unexpectedly retains the old hash")

    checkpoint_checks = []
    for pair in args.checkpoint_pair:
        left, separator, right = pair.partition("=")
        if not separator:
            raise SystemExit(f"invalid --checkpoint-pair: {pair!r}")
        original = torch.load(left, map_location="cpu", weights_only=True)
        migrated = torch.load(right, map_location="cpu", weights_only=True)
        if set(original["ema"]) != set(migrated["ema"]):
            raise SystemExit(f"EMA key set changed during migration: {pair}")
        for name, tensor in original["ema"].items():
            if not torch.equal(tensor, migrated["ema"][name]):
                raise SystemExit(f"EMA tensor changed during migration: {right}:{name}")
        extra = migrated["extra"]
        if extra["vocab_hash"] != int(new.hash) or extra["catalog_hash"] != int(catalog.hash):
            raise SystemExit(f"migrated checkpoint metadata does not match new vocabulary/catalog: {right}")
        if extra.get("vocab_migration_from", {}).get("added") != EXPECTED_ADDED:
            raise SystemExit(f"migrated checkpoint lacks the expected added-entity record: {right}")
        checkpoint_checks.append({
            "original": str(left),
            "migrated": str(right),
            "ema_tensors_bit_identical": len(original["ema"]),
            "old_vocab_hash": int(extra["vocab_migration_from"]["from_vocab_hash"]),
            "new_vocab_hash": int(new.hash),
            "old_catalog_hash": int(extra["vocab_migration_from"]["from_catalog_hash"]),
            "new_catalog_hash": int(catalog.hash),
        })

    report = {
        "old_game_version": old.game_version,
        "new_game_version": new.game_version,
        "old_vocab_version": old.vocab_version,
        "new_vocab_version": new.vocab_version,
        "old_vocab_hash": int(old.hash),
        "new_vocab_hash": int(new.hash),
        "new_catalog_hash": int(catalog.hash),
        "added": diff["added"],
        "newly_retired": diff["newly_retired"],
        "existing_entity_ids_changed": 0,
        "checkpoint_checks": checkpoint_checks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
