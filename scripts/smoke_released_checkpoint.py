#!/usr/bin/env python3
"""Load a released checkpoint, replace its Transformer, and verify one update."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party/spirenet/py"))

import torch

from drift_sts2 import (
    assert_frozen_unchanged,
    install_frozen_token_encoder,
    parameter_digest,
    trainable_parameters,
    write_manifest,
)
from spire.model import ModelConfig, SpireNet
from spire.host import HostConfig, HostProcess, real_host_spec
from spire.tokenize import Tokenizer, TokenizerConfig, batch_to
from spire.train import build
from spire.vocab import Catalog, Vocab


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def direct_loss(model: SpireNet, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    output = model(batch)
    logits = output["logits"]
    log_probs = torch.log_softmax(logits, dim=-1)
    selected = torch.isfinite(logits).float().argmax(dim=-1)
    rows = torch.arange(log_probs.shape[0], device=log_probs.device)
    policy_loss = -log_probs[rows, selected].mean()
    value_loss = (output["value"] - 0.25).pow(2).mean()
    return policy_loss + 0.1 * value_loss


def imitation_loss(
    student: SpireNet,
    teacher: SpireNet,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    student_logits = student(batch)["logits"]
    with torch.no_grad():
        teacher_logits = teacher(batch)["logits"]
    legal = torch.isfinite(teacher_logits)
    target = torch.softmax(teacher_logits.masked_fill(~legal, float("-inf")), dim=-1)
    log_student = torch.log_softmax(student_logits, dim=-1)
    return -(target * log_student.masked_fill(~torch.isfinite(log_student), 0.0)).sum(dim=-1).mean()


def one_update(
    model: SpireNet,
    snapshot,
    batch: dict[str, torch.Tensor],
    *,
    teacher: SpireNet | None = None,
) -> dict[str, int]:
    model.train()
    assert_frozen_unchanged(model, snapshot)
    params = dict(model.named_parameters())
    trainable_names = [name for name, parameter in params.items() if parameter.requires_grad]
    before = {name: parameter_digest(params[name]) for name in trainable_names}
    optimizer = torch.optim.AdamW(trainable_parameters(model), lr=1e-4)
    optimizer.zero_grad(set_to_none=True)
    loss = (
        imitation_loss(model, teacher, batch)
        if teacher is not None
        else direct_loss(model, batch)
    )
    if not torch.isfinite(loss):
        raise AssertionError(f"non-finite training loss: {loss.item()}")
    loss.backward()
    bad_grads = [
        name
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad and parameter.grad is not None
    ]
    if bad_grads:
        raise AssertionError(f"gradient reached frozen tokenizer tensors: {bad_grads[:8]}")
    optimizer.step()
    snapshot.assert_unchanged(model)
    changed = [
        name
        for name in trainable_names
        if parameter_digest(dict(model.named_parameters())[name]) != before[name]
    ]
    changed_roots = {name.split(".", 1)[0] for name in changed}
    if "blocks" not in changed_roots or "act_score" not in changed_roots:
        raise AssertionError(f"expected Transformer/action-head updates, changed roots: {changed_roots}")
    return {
        "loss": float(loss.detach().cpu()),
        "trainable_changed": len(changed),
        "frozen_unchanged": len(snapshot.entries),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--localization", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--reset-flags", type=int, default=15131)
    args = parser.parse_args()

    missing = [
        str(path)
        for path in (args.checkpoint, args.vocab, args.catalog, args.localization)
        if not path.is_file()
    ]
    if missing:
        raise SystemExit("missing licensed/checkpoint input(s):\n  " + "\n  ".join(missing))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    os.environ["SPIREHOST_LOCALIZATION"] = str(args.localization.resolve())

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    extra = checkpoint["extra"]
    vocab = Vocab.load(args.vocab)
    if vocab.hash != extra["vocab_hash"]:
        raise SystemExit("vocab hash differs from the checkpoint")
    catalog = Catalog.load(args.catalog, vocab)
    if catalog.hash != extra["catalog_hash"]:
        raise SystemExit("catalog hash differs from the checkpoint")
    tokenizer = Tokenizer(vocab, build(TokenizerConfig, extra["tokenizer"]))
    config = build(ModelConfig, extra["model_config"])

    source = SpireNet(tokenizer.layout, config, catalog)
    source.load_state_dict(checkpoint["ema"], strict=True)
    source = source.to(args.device).eval()

    torch.manual_seed(args.seed)
    direct = SpireNet(tokenizer.layout, config, catalog)
    direct_probe = "blocks.0.qkv.weight"
    if torch.equal(
        dict(direct.named_parameters())[direct_probe].detach().cpu(),
        dict(source.named_parameters())[direct_probe].detach().cpu(),
    ):
        raise AssertionError("fresh Transformer unexpectedly equals released weights")
    direct_snapshot = install_frozen_token_encoder(source, direct)
    direct = direct.to(args.device)

    torch.manual_seed(args.seed + 1)
    student = SpireNet(tokenizer.layout, config, catalog)
    student_snapshot = install_frozen_token_encoder(source, student)
    student = student.to(args.device)

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    host_spec = real_host_spec(ROOT / "third_party/spirenet/py/configs/hosts/linux.toml")
    host = HostProcess(HostConfig(
        command=host_spec.command,
        env=host_spec.process_env(),
        name=f"drift-smoke-{os.getpid()}",
        verify_hashes=True,
        expected_hashes=(int(vocab.hash), int(catalog.hash)),
        start_timeout=120.0,
        reset_timeout=60.0,
        step_timeout=60.0,
        log_path=str(args.manifest.parent / "spirehost.stderr.log"),
    ))
    try:
        frame = host.reset(
            args.seed,
            [vocab.id("character", "IRONCLAD")],
            ascension=10,
            flags=args.reset_flags,
        )
    finally:
        host.close()
    samples = [tokenizer.encode(frame)]
    batch = batch_to(tokenizer.collate(samples), args.device)

    result = {
        "checkpoint": args.checkpoint.name,
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "frame_step_id": frame.step_id,
        "frame_actions": frame.n_actions,
        "frozen_encoder_parameters": len(direct_snapshot.entries),
        "trainable_policy_parameters": len(trainable_parameters(direct)),
        "direct_update": one_update(direct, direct_snapshot, batch),
        "imitation_update": one_update(student, student_snapshot, batch, teacher=source),
    }
    spirenet_commit = subprocess.check_output(
        ["git", "-C", str(ROOT), "submodule", "status", "third_party/spirenet"],
        text=True,
    ).lstrip(" +-")[:40]
    write_manifest(
        args.manifest,
        direct_snapshot,
        metadata={
            "checkpoint": args.checkpoint.name,
            "checkpoint_sha256": result["checkpoint_sha256"],
            "spirenet_commit": spirenet_commit,
            "purpose": "released-checkpoint construction and optimizer-boundary smoke",
        },
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
