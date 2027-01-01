from __future__ import annotations

import torch

from spire.critic import CriticConfig
from spire.drift_freeze import install_warm_start
from spire.model import ModelConfig, SpireNet
from spire.tokenize import Tokenizer
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab


def test_warm_start_copies_all_public_weights_and_keeps_teacher_modules_fresh(tmp_path) -> None:
    vocab = Vocab(make_synthetic_vocab())
    catalog = Catalog(make_synthetic_catalog(vocab, seed=1), vocab)
    tok = Tokenizer(vocab)
    base = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16, d_cond=16, d_static=32)
    torch.manual_seed(11)
    source = SpireNet(tok.layout, base, catalog)
    path = tmp_path / "source.pt"
    torch.save({"format": 1, "ema": source.state_dict(),
                "extra": {"vocab_hash": vocab.hash, "catalog_hash": catalog.hash}}, path)
    target_cfg = ModelConfig(**{**base.__dict__, "critic": CriticConfig(), "private_tokens": 4})
    torch.manual_seed(29)
    target = SpireNet(tok.layout, target_cfg, catalog)
    fresh_before = {n: p.detach().clone() for n, p in target.named_parameters()
                    if n.startswith(("critic.", "private_tokens."))}
    manifest = install_warm_start(target, path, vocab=vocab, catalog=catalog)
    src, dst = dict(source.named_parameters()), dict(target.named_parameters())
    for name, value in src.items():
        torch.testing.assert_close(dst[name], value, rtol=0, atol=0)
        assert dst[name].requires_grad
    for name, value in fresh_before.items():
        torch.testing.assert_close(dict(target.named_parameters())[name], value, rtol=0, atol=0)
    assert manifest["copied_parameters"] == len(src)
    assert manifest["fresh_parameters"] == len(fresh_before)
