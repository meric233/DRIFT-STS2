#!/usr/bin/env python3
"""Short real-game rollout smoke using a released, migrated Ironclad policy."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party/spirenet/py"))

import torch

from spire.host import HostConfig, HostProcess, real_host_spec
from spire.model import ModelConfig, SpireNet
from spire.proto import ResetCmd
from spire.tokenize import Tokenizer, TokenizerConfig, batch_to
from spire.train import build
from spire.vocab import Catalog, Vocab


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--localization", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--ascension", type=int, default=10)
    parser.add_argument("--reset-flags", type=int, default=15131)
    parser.add_argument("--max-decisions", type=int, default=20)
    args = parser.parse_args()

    missing = [
        str(path)
        for path in (args.checkpoint, args.vocab, args.catalog, args.localization)
        if not path.is_file()
    ]
    if missing:
        raise SystemExit("missing inputs:\n  " + "\n  ".join(missing))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    os.environ["SPIREHOST_LOCALIZATION"] = str(args.localization.resolve())

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    extra = checkpoint["extra"]
    vocab = Vocab.load(args.vocab)
    catalog = Catalog.load(args.catalog, vocab)
    if vocab.hash != extra["vocab_hash"] or catalog.hash != extra["catalog_hash"]:
        raise SystemExit("vocabulary or catalog hash differs from the migrated checkpoint")
    tokenizer = Tokenizer(vocab, build(TokenizerConfig, extra["tokenizer"]))
    model = SpireNet(tokenizer.layout, build(ModelConfig, extra["model_config"]), catalog)
    model.load_state_dict(checkpoint["ema"], strict=True)
    model = model.to(args.device).eval()

    host_spec = real_host_spec(ROOT / "third_party/spirenet/py/configs/hosts/linux.toml")
    host = HostProcess(HostConfig(
        command=host_spec.command,
        env=host_spec.process_env(),
        name=f"drift-rollout-{os.getpid()}",
        verify_hashes=True,
        expected_hashes=(int(vocab.hash), int(catalog.hash)),
        start_timeout=120.0,
        reset_timeout=60.0,
        step_timeout=60.0,
        log_path=str(args.log_dir / "spirehost.stderr.log"),
    ))
    actions: list[int] = []
    started = time.monotonic()
    try:
        frame = host.reset_with(ResetCmd(
            characters=(vocab.id("character", "IRONCLAD"),),
            ascension=args.ascension,
            seed=args.seed,
            flags=args.reset_flags,
            max_decisions=args.max_decisions,
        ))
        frames = [frame]
        while not frame.is_terminal:
            sample = tokenizer.encode(frame)
            batch = batch_to(tokenizer.collate([sample]), args.device)
            with torch.inference_mode():
                logits = model(batch)["logits"][0]
            action = int(logits.masked_fill(~torch.isfinite(logits), float("-inf")).argmax())
            if not 0 <= action < frame.n_actions:
                raise AssertionError(f"policy selected illegal action {action}/{frame.n_actions}")
            actions.append(action)
            frame = host.step(action)
            frames.append(frame)
    finally:
        host.close()

    print(json.dumps({
        "checkpoint": args.checkpoint.name,
        "character": "IRONCLAD",
        "ascension": args.ascension,
        "seed": args.seed,
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "policy": "released migrated EMA, greedy",
        "max_decisions": args.max_decisions,
        "policy_decisions": len(actions),
        "frames": len(frames),
        "terminal": bool(frame.is_terminal),
        "terminal_result": int(frame.result),
        "actions": actions,
        "elapsed_s": round(time.monotonic() - started, 3),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
