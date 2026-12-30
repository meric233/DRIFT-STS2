from __future__ import annotations

import torch

from spire.model import ModelConfig, model_config_dict
from spire.private_tokens import (
    EncounterGroup,
    PrivateTokenEncoder,
    RecordKind,
    pack_records,
    relic_group,
)


def test_pack_records_pads_without_changing_order() -> None:
    records = [
        (101, RecordKind.DRAW, 1, 0, 0),
        (202, RecordKind.RELIC, relic_group(1, 2, False), 0, 3),
        (301, RecordKind.ENCOUNTER, EncounterGroup.BOSS, 1, 0),
    ]
    packed, mask = pack_records(records, 5)
    assert packed.shape == (5, 5) and mask.tolist() == [True] * 3 + [False] * 2
    assert packed[2].tolist() == [301, RecordKind.ENCOUNTER, EncounterGroup.BOSS, 1, 0]
    assert packed[3:].count_nonzero() == 0


def test_relic_groups_distinguish_bag_rarity_and_end() -> None:
    groups = {relic_group(bag, rarity, back)
              for bag in (0, 1) for rarity in range(8) for back in (False, True)}
    assert len(groups) == 32
    assert 0 not in groups  # group zero is padding


def test_private_tokens_are_opt_in_and_read_identity_without_grad() -> None:
    default = ModelConfig()
    assert default.private_tokens == 0
    assert "private_tokens" not in model_config_dict(default)
    encoder = PrivateTokenEncoder(d_model=8, d_id=4, max_tokens=4)
    identities = torch.randn(16, 4, requires_grad=True)
    records, mask = pack_records(
        [(3, RecordKind.RELIC, relic_group(0, 4, True), 0, 2)], 4)
    out = encoder(records[None], mask[None], identities)
    assert out.shape == (1, 4, 8)
    assert out[0, 1:].count_nonzero() == 0
    out.sum().backward()
    assert identities.grad is None
    assert encoder.identity.weight.grad is not None
