from __future__ import annotations

import numpy as np
import torch

from spire.critic import CriticConfig, empty_crit
from spire.model import ModelConfig, SpireNet
from spire.proto import parse_frame
from spire.schema import Kind
from spire.synth import FrameGen, random_frame
from spire.tokenize import Tokenizer
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab


def _model_batch():
    vocab = Vocab(make_synthetic_vocab())
    catalog = Catalog(make_synthetic_catalog(vocab, seed=1), vocab)
    frames = FrameGen(vocab, catalog.hash)
    frame = parse_frame(random_frame(frames, np.random.default_rng(3), Kind.REST,
                                     n_seats=1, hashes=False))
    tok = Tokenizer(vocab)
    sample = tok.encode(frame)
    batch = tok.collate([sample])
    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=16, d_cond=16, d_static=32,
                      critic=CriticConfig(), critic_private_tokens=4)
    return SpireNet(tok.layout, cfg, catalog), batch


def test_critic_only_private_encoder_never_changes_public_actor_outputs() -> None:
    torch.manual_seed(4)
    net, batch = _model_batch()
    net = net.eval()
    without = net(dict(batch))
    augmented = dict(batch)
    augmented["private_records"] = torch.tensor([[[1, 3, 2, 0, 0], [2, 2, 17, 1, 0],
                                                  [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]], dtype=torch.long)
    augmented["private_mask"] = torch.tensor([[True, True, False, False]])
    with_private = net(augmented)
    for key in ("logits", "value", "pwin_logit", "floors_pred", "hp_pred"):
        torch.testing.assert_close(with_private[key], without[key], rtol=0, atol=0)


def test_critic_only_private_encoder_receives_critic_gradient_only() -> None:
    torch.manual_seed(5)
    net, batch = _model_batch()
    net = net.train()
    batch["private_records"] = torch.tensor([[[1, 3, 2, 0, 0], [2, 2, 17, 1, 0],
                                             [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]], dtype=torch.long)
    batch["private_mask"] = torch.tensor([[True, True, False, False]])
    crit = torch.from_numpy(empty_crit(1, net.critic.cfg.draw_k))
    out = net.forward_critic(batch, crit)
    out["vc"].sum().backward()
    assert net.critic_private_tokens is not None
    # The released critic initialization makes the last head layer zero, so the first backward
    # moves only that layer; one optimizer step opens the path into the private encoder.
    opt = torch.optim.SGD([*net.critic.parameters(), *net.critic_private_tokens.parameters()], lr=0.1)
    opt.step()
    opt.zero_grad(set_to_none=True)
    net.forward_critic(batch, crit)["vc"].sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in net.critic_private_tokens.parameters())
    assert all(p.grad is None for p in net.blocks.parameters())
    assert all(p.grad is None for name, p in net.named_parameters()
               if name.startswith(("ids.", "static.", "in_proj.")))


def test_teacher_actor_private_tokens_extend_the_critic_mask() -> None:
    torch.manual_seed(6)
    vocab = Vocab(make_synthetic_vocab())
    catalog = Catalog(make_synthetic_catalog(vocab, seed=1), vocab)
    frames = FrameGen(vocab, catalog.hash)
    frame = parse_frame(random_frame(frames, np.random.default_rng(7), Kind.REST,
                                     n_seats=1, hashes=False))
    tok = Tokenizer(vocab)
    batch = tok.collate([tok.encode(frame)])
    batch["private_records"] = torch.tensor([[[1, 3, 2, 0, 0], [0, 0, 0, 0, 0]]], dtype=torch.long)
    batch["private_mask"] = torch.tensor([[True, False]])
    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=16, d_cond=16, d_static=32,
                      critic=CriticConfig(), private_tokens=2)
    net = SpireNet(tok.layout, cfg, catalog).eval()
    out = net.forward_critic(batch, torch.from_numpy(empty_crit(1, net.critic.cfg.draw_k)))
    assert out["vc"].shape == (1, 3) and torch.isfinite(out["vc"]).all()
