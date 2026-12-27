#!/usr/bin/env python3
"""CPU smoke test for frozen SpireNet tokenization and fresh trainable heads."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party/spirenet/py"))

import numpy as np
import torch

from drift_sts2 import (
    assert_frozen_unchanged,
    install_frozen_token_encoder,
    parameter_digest,
    trainable_parameters,
)
from spire.model import ModelConfig, SpireNet
from spire.proto import parse_frame
from spire.schema import Kind
from spire.synth import FrameGen, random_frame
from spire.tokenize import Tokenizer
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab


TINY = ModelConfig(
    d_model=64,
    n_layers=2,
    n_heads=4,
    d_ff=128,
    d_id=16,
    d_cond=16,
    d_static=32,
)


def build_fixture() -> tuple[Tokenizer, Catalog, FrameGen, torch.Tensor]:
    vocab = Vocab(make_synthetic_vocab())
    catalog = Catalog(make_synthetic_catalog(vocab, seed=1), vocab)
    tokenizer = Tokenizer(vocab)
    generator = FrameGen(vocab, catalog.hash)
    rng = np.random.default_rng(7)
    samples = [
        tokenizer.encode(parse_frame(random_frame(generator, rng, kind)))
        for kind in (Kind.COMBAT, Kind.MAP)
    ]
    return tokenizer, catalog, generator, tokenizer.collate(samples)


def fresh_model(tokenizer: Tokenizer, catalog: Catalog, seed: int) -> SpireNet:
    torch.manual_seed(seed)
    return SpireNet(tokenizer.layout, TINY, catalog)


def legal_policy_loss(model: SpireNet, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    output = model(batch)
    log_probs = torch.log_softmax(output["logits"], dim=-1)
    selected = torch.zeros(log_probs.shape[0], dtype=torch.long)
    policy_loss = -log_probs[torch.arange(log_probs.shape[0]), selected].mean()
    value_loss = (output["value"] - 0.25).pow(2).mean()
    return policy_loss + 0.1 * value_loss


def imitation_loss(model: SpireNet, teacher: SpireNet, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    student = model(batch)
    with torch.no_grad():
        target_logits = teacher(batch)["logits"]
        legal = torch.isfinite(target_logits)
        target = torch.softmax(target_logits.masked_fill(~legal, float("-inf")), dim=-1)
    log_student = torch.log_softmax(student["logits"], dim=-1)
    return -(target * log_student.masked_fill(~torch.isfinite(log_student), 0.0)).sum(dim=-1).mean()


def run_one_update(
    model: SpireNet,
    snapshot,
    batch: dict[str, torch.Tensor],
    *,
    teacher: SpireNet | None = None,
) -> dict[str, int]:
    assert_frozen_unchanged(model, snapshot)
    before_trainable = {
        name: parameter_digest(parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    optimizer = torch.optim.AdamW(trainable_parameters(model), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    loss = (imitation_loss(model, teacher, batch) if teacher is not None
            else legal_policy_loss(model, batch))
    loss.backward()
    if any(parameter.grad is not None for parameter in model.parameters() if not parameter.requires_grad):
        raise AssertionError("gradient reached a frozen tokenizer parameter")
    optimizer.step()
    snapshot.assert_unchanged(model)
    changed = [
        name
        for name, digest in before_trainable.items()
        if parameter_digest(dict(model.named_parameters())[name]) != digest
    ]
    changed_roots = {name.split(".", 1)[0] for name in changed}
    if "blocks" not in changed_roots or "act_score" not in changed_roots:
        raise AssertionError(f"expected Transformer and action head updates, got {sorted(changed_roots)}")
    return {"trainable_changed": len(changed), "frozen_unchanged": len(snapshot.entries)}


def main() -> None:
    tokenizer, catalog, _, batch = build_fixture()
    source = fresh_model(tokenizer, catalog, seed=11).eval()
    direct = fresh_model(tokenizer, catalog, seed=29).train()
    student = fresh_model(tokenizer, catalog, seed=31).train()

    source_params = dict(source.named_parameters())
    direct_params = dict(direct.named_parameters())
    transformer_probe = "blocks.0.qkv.weight"
    action_probe = "act_score.3.weight"
    for name in (transformer_probe, action_probe):
        if parameter_digest(direct_params[name]) == parameter_digest(source_params[name]):
            raise AssertionError(f"fresh Transformer/head parameter unexpectedly copied: {name}")

    direct_snapshot = install_frozen_token_encoder(source, direct)
    student_snapshot = install_frozen_token_encoder(source, student)
    teacher = fresh_model(tokenizer, catalog, seed=37).eval()

    result = {
        "spirenet_commit": "192d5c650e8156481db515c67fc5fa182e6c7a13",
        "frozen_tokenizer_parameters": len(direct_snapshot.entries),
        "trainable_policy_parameters": len(trainable_parameters(direct)),
        "direct_update": run_one_update(direct, direct_snapshot, batch),
        "imitation_update": run_one_update(student, student_snapshot, batch, teacher=teacher),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
