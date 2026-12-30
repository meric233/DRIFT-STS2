"""Convert verified SpireHost privilege probes into teacher private records."""

from __future__ import annotations

import json
from pathlib import Path


RARITY = {
    "None": 0, "Starter": 1, "Common": 2, "Uncommon": 3,
    "Rare": 4, "Shop": 5, "Event": 6, "Ancient": 7,
}


def records_from_relic_probe(path: str | Path, vocab, layout, *,
                             bag_ids: dict[str, int] | None = None,
                             depth: int = 7) -> list[tuple[int, int, int, int, int]]:
    """Return PrivateTokenEncoder records from a PrivacyProbe JSON result.

    Identity rows address the public concatenated entity table, whose first
    region is the frozen learned identity table.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "bags" not in data:
        raise ValueError(f"probe contains no relic bags: {data.get('error')}")
    scope_ids = bag_ids or {"player": 0, "shared": 1}
    relic_offset, _ = layout.regions["relic"]
    records: list[tuple[int, int, int, int, int]] = []
    # Keep imports local so this adapter remains usable without PyTorch.
    from spire.private_tokens import RecordKind, relic_group
    for bag in data["bags"]:
        bag_id = scope_ids[bag["scope"]]
        for queue in bag["queues"]:
            rarity = RARITY[queue["rarity"]]
            for is_back, key in ((False, "front"), (True, "back")):
                for ordinal, name in enumerate(queue[key][:depth]):
                    identity = relic_offset + vocab.id("relic", name)
                    group = relic_group(bag_id, rarity, is_back)
                    records.append((identity, RecordKind.RELIC, group, ordinal, ordinal))
    return records


def records_from_probe(path: str | Path, vocab, layout, *,
                       act_limits: tuple[int, int, int] = (8, 4, 4)
                       ) -> list[tuple[int, int, int, int, int]]:
    """Relic queues plus bounded prepared normal/elite/event prefixes."""
    records = records_from_relic_probe(path, vocab, layout)
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    from spire.private_tokens import EncounterGroup, RecordKind, encounter_group
    for act_offset, act in enumerate(data.get("acts", [])):
        for category, key, limit in (
            (EncounterGroup.NORMAL, "normal", act_limits[0]),
            (EncounterGroup.ELITE, "elite", act_limits[1]),
            (EncounterGroup.EVENT, "events", act_limits[2]),
        ):
            offset, _ = layout.regions["event" if key == "events" else "encounter"]
            for ordinal, name in enumerate(act.get(key, [])[:limit]):
                identity = offset + vocab.id("event" if key == "events" else "encounter", name)
                records.append((identity, RecordKind.ENCOUNTER,
                                encounter_group(act_offset, category), ordinal, ordinal))
        for category, key, limit, vocab_cat in (
            (EncounterGroup.BOSS, "bosses", 2, "encounter"),
            (EncounterGroup.ANCIENT, "ancients", 1, "event"),
        ):
            offset, _ = layout.regions[vocab_cat]
            for ordinal, name in enumerate(act.get(key, [])[:limit]):
                identity = offset + vocab.id(vocab_cat, name)
                records.append((identity, RecordKind.ENCOUNTER,
                                encounter_group(act_offset, category), ordinal, ordinal))
    return records


def records_from_hdraw(frame, layout, *, seat: int = 0,
                       limit: int = 16) -> list[tuple[int, int, int, int, int]]:
    """Current ordered draw pile from SpireNet's training-only HDRAW trailer."""
    if frame.hdraw is None:
        return []
    from spire.private_tokens import RecordKind
    from spire.schema import CardCol, Table
    card_offset, _ = layout.regions["card"]
    cards = frame.table(Table.CARDS)
    rows = []
    for s, pos, owner_row in frame.hdraw:
        if int(s) != seat:
            continue
        card_id = int(cards[int(owner_row), CardCol.CARD_ID])
        rows.append((pos, card_offset + card_id))
    rows.sort()
    return [
        (identity, RecordKind.DRAW, 1, ordinal, ordinal)
        for ordinal, (_, identity) in enumerate(rows[:limit])
    ]


def attach_private_records(batch: dict, records, max_tokens: int) -> dict:
    """Return a batch copy carrying one sample's fixed-capacity private records."""
    from spire.private_tokens import pack_records
    packed, mask = pack_records(records, max_tokens)
    result = dict(batch)
    existing = int(result["tok_mask"].shape[0])
    if existing != 1:
        raise ValueError("attach_private_records expects a single-sample batch")
    device = getattr(result["tok_mask"], "device", None)
    result["private_records"] = packed.unsqueeze(0).to(device)
    result["private_mask"] = mask.unsqueeze(0).to(device)
    return result
