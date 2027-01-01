from __future__ import annotations

import torch
import numpy as np

from spire.critic import CriticConfig
from spire.drift_freeze import install_warm_start
from spire.model import ModelConfig, SpireNet
from spire.proto import parse_frame
from spire.schema import Kind
from spire.synth import FrameGen, random_frame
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
                    if n.startswith(("critic.", "private_tokens.", "private_cond."))}
    manifest = install_warm_start(target, path, vocab=vocab, catalog=catalog)
    src, dst = dict(source.named_parameters()), dict(target.named_parameters())
    for name, value in src.items():
        torch.testing.assert_close(dst[name], value, rtol=0, atol=0)
        assert dst[name].requires_grad
    for name, value in fresh_before.items():
        torch.testing.assert_close(dict(target.named_parameters())[name], value, rtol=0, atol=0)
    assert manifest["copied_parameters"] == len(src)
    assert manifest["fresh_parameters"] == len(fresh_before)


def test_zero_gated_private_condition_preserves_warm_policy_exactly(tmp_path) -> None:
    vocab = Vocab(make_synthetic_vocab())
    catalog = Catalog(make_synthetic_catalog(vocab, seed=1), vocab)
    tok = Tokenizer(vocab)
    base = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16, d_cond=16, d_static=32)
    torch.manual_seed(11)
    source = SpireNet(tok.layout, base, catalog)
    path = tmp_path / "source.pt"
    torch.save({"format": 1, "ema": source.state_dict(),
                "extra": {"vocab_hash": vocab.hash, "catalog_hash": catalog.hash}}, path)
    cfg = ModelConfig(**{**base.__dict__, "critic": CriticConfig(), "private_tokens": 4})
    teacher = SpireNet(tok.layout, cfg, catalog)
    install_warm_start(teacher, path, vocab=vocab, catalog=catalog)
    gen = FrameGen(vocab, catalog.hash)
    frame = parse_frame(random_frame(gen, np.random.default_rng(3), Kind.REST, n_seats=1, hashes=False))
    public = tok.collate([tok.encode(frame)])
    private_batch = dict(public)
    private_batch["private_records"] = torch.tensor([[[1, 3, 2, 0, 0], [2, 2, 17, 1, 4],
                                                      [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]], dtype=torch.long)
    private_batch["private_mask"] = torch.tensor([[True, True, False, False]])
    with torch.inference_mode():
        a, b = source.eval()(public), teacher.eval()(private_batch)
    for key in ("logits", "value", "pwin_logit", "floors_pred", "hp_pred"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
