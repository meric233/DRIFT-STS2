from __future__ import annotations

from pathlib import Path

from drift_sts2.teacher_records import records_from_probe, records_from_relic_probe
from spire.private_tokens import RecordKind, pack_records
from spire.tokenize import Tokenizer
from spire.vocab import Vocab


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
    assert len(records) == 118 + 3 * (8 + 4 + 4)
    encounter = [r for r in records if r[1] == RecordKind.ENCOUNTER]
    assert len(encounter) == 48
    packed, mask = pack_records(records, 192)
    assert mask.sum() == 166 and packed.shape == (192, 5)
