from __future__ import annotations

from pathlib import Path

import numpy as np

from drift_sts2.teacher_records import (
    attach_private_records,
    records_from_hdraw,
    records_from_probe,
    records_from_relic_probe,
)
from spire.private_tokens import RecordKind, pack_records
from spire.private_tokens import PrivateTokenEncoder
from spire.tokenize import Tokenizer
from spire.vocab import Vocab
from spire.schema import CardCol, Table


ROOT = Path(__file__).resolve().parents[1]


def test_real_probe_maps_to_frozen_identity_rows() -> None:
    vocab = Vocab.load(ROOT / "third_party/spirenet/host/vocab/vocab.json")
    tok = Tokenizer(vocab)
    records = records_from_relic_probe(
        ROOT / "reports/privilege-probe/ironclad-DRIFTPROBE1.json", vocab, tok.layout)
    assert len(records) == 118
    assert {r[1] for r in records} == {RecordKind.RELIC}
    offset, rows = tok.layout.regions["relic"]
    assert all(offset <= identity < offset + rows for identity, *_ in records)
    packed, mask = pack_records(records, 128)
    assert mask.sum() == 118 and packed.shape == (128, 5)


def test_prepared_act_prefixes_are_bounded_and_identified() -> None:
    vocab = Vocab.load(ROOT / "third_party/spirenet/host/vocab/vocab.json")
    tok = Tokenizer(vocab)
    records = records_from_probe(
        ROOT / "reports/privilege-probe/ironclad-DRIFTPROBE1.json", vocab, tok.layout)
    assert len(records) == 118 + 48 + 4 + 3
    encounter = [r for r in records if r[1] == RecordKind.ENCOUNTER]
    assert len(encounter) == 55
    packed, mask = pack_records(records, 192)
    assert mask.sum() == 173 and packed.shape == (192, 5)


def test_hdraw_uses_current_order_and_frozen_card_rows() -> None:
    vocab = Vocab.load(ROOT / "third_party/spirenet/host/vocab/vocab.json")
    tok = Tokenizer(vocab)
    cards = np.zeros((4, 32), dtype=np.int32)
    cards[:, CardCol.CARD_ID] = [0, 34, 35, 36]
    frame = type("Frame", (), {
        "hdraw": np.array([[0, 1, 3], [0, 0, 2], [1, 0, 1]], dtype=np.int32),
        "table": lambda self, table: cards,
    })()
    records = records_from_hdraw(frame, tok.layout)
    offset, _ = tok.layout.regions["card"]
    assert [r[0] for r in records] == [offset + 35, offset + 36]
    assert [r[3] for r in records] == [0, 1]


def test_attaching_records_does_not_mutate_public_batch() -> None:
    public = {"tok_mask": np.ones((1, 3), dtype=bool)}
    records = [(7, 2, 17, 0, 0), (8, 2, 17, 1, 1)]
    result = attach_private_records(public, records, 12)
    assert set(public) == {"tok_mask"}
    assert result["private_records"].shape == (1, 12, 5)
    assert int(result["private_mask"].sum()) == 2
    assert "private_records" not in public


def test_all_real_records_fit_and_encode_at_capacity_192() -> None:
    import torch
    vocab = Vocab.load(ROOT / "third_party/spirenet/host/vocab/vocab.json")
    tok = Tokenizer(vocab)
    records = records_from_probe(
        ROOT / "reports/privilege-probe/ironclad-DRIFTPROBE1.json", vocab, tok.layout)
    packed, mask = pack_records(records, 192)
    encoder = PrivateTokenEncoder(d_model=16, d_id=8, max_tokens=192)
    table = torch.zeros(tok.layout.n_rows, 8)
    output = encoder(packed[None], mask[None], table)
    assert output.shape == (1, 192, 16)
    assert torch.isfinite(output).all()
    assert output[0, 173:].count_nonzero() == 0
