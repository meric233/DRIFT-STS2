from __future__ import annotations

import pytest
import torch

from drift_sts2 import (
    assert_frozen_unchanged,
    classify_parameters,
    install_frozen_token_encoder,
    parameter_digest,
    trainable_parameters,
)
from spire.model import ModelConfig, SpireNet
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


@pytest.fixture()
def fixture():
    vocab = Vocab(make_synthetic_vocab())
    catalog = Catalog(make_synthetic_catalog(vocab, seed=1), vocab)
    return Tokenizer(vocab), catalog


def make_model(tokenizer: Tokenizer, catalog: Catalog, seed: int) -> SpireNet:
    torch.manual_seed(seed)
    return SpireNet(tokenizer.layout, TINY, catalog)


def test_every_parameter_has_an_explicit_role(fixture) -> None:
    tokenizer, catalog = fixture
    model = make_model(tokenizer, catalog, 1)
    frozen, trainable = classify_parameters(model)
    assert frozen
    assert trainable
    assert set(frozen).isdisjoint(trainable)
    assert len(frozen) + len(trainable) == len(list(model.parameters()))


def test_install_copies_only_tokenizer_and_freezes_it(fixture) -> None:
    tokenizer, catalog = fixture
    source = make_model(tokenizer, catalog, 11)
    destination = make_model(tokenizer, catalog, 29)
    frozen, trainable = classify_parameters(destination)
    before = {
        name: parameter_digest(dict(destination.named_parameters())[name])
        for name in trainable
    }

    snapshot = install_frozen_token_encoder(source, destination)

    source_params = dict(source.named_parameters())
    destination_params = dict(destination.named_parameters())
    for name in frozen:
        assert parameter_digest(destination_params[name]) == parameter_digest(source_params[name])
        assert not destination_params[name].requires_grad
    for name in trainable:
        assert parameter_digest(destination_params[name]) == before[name]
        assert destination_params[name].requires_grad
    assert len(snapshot.entries) == len(frozen)


def test_optimizer_step_changes_transformer_but_not_frozen_parameters(fixture) -> None:
    tokenizer, catalog = fixture
    source = make_model(tokenizer, catalog, 11)
    model = make_model(tokenizer, catalog, 29)
    snapshot = install_frozen_token_encoder(source, model)
    before = {
        name: parameter_digest(parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    optimizer = torch.optim.AdamW(trainable_parameters(model), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    # This test isolates optimizer and freeze enforcement. The end-to-end
    # policy/imitation losses are exercised by smoke_tokenizer_boundary.py.
    loss = sum(parameter.square().sum() for parameter in trainable_parameters(model))
    loss.backward()
    optimizer.step()

    assert_frozen_unchanged(model, snapshot)
    params = dict(model.named_parameters())
    changed = {
        name for name, digest in before.items()
        if parameter_digest(params[name]) != digest
    }
    assert any(name.startswith("blocks.") for name in changed)
    assert any(name.startswith("act_score.") for name in changed)
