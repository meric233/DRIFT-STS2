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
