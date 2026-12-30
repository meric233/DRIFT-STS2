from __future__ import annotations

import json
import sys
import types

from drift_sts2.wandb_sync import scalar_metrics, sync_run


def test_metrics_replay_keeps_only_finite_scalars(tmp_path) -> None:
    path = tmp_path / "metrics.jsonl"
    path.write_text(
        "\n".join([
            json.dumps({"updates": 1, "elapsed": 4.0, "loss": 0.5, "ok": True,
                        "nested": {"x": 1}, "label": "x"}),
            "not json",
        ]),
        encoding="utf-8",
    )
    assert scalar_metrics(path) == [(1, {"loss": 0.5})]


def test_offline_sync_uses_configured_entity_and_project(tmp_path, monkeypatch) -> None:
    (tmp_path / "config.json").write_text('{"seed": 7}', encoding="utf-8")
    (tmp_path / "metrics.jsonl").write_text('{"updates": 2, "loss": 0.25}\n', encoding="utf-8")
    calls = {}

    class FakeRun:
        url = "offline://run"

    fake = types.SimpleNamespace()
    fake.init = lambda **kw: calls.setdefault("init", kw) and FakeRun()
    fake.log = lambda metrics, step: calls.setdefault("logs", []).append((step, metrics))
    fake.finish = lambda: calls.setdefault("finished", True)
    monkeypatch.setitem(sys.modules, "wandb", fake)

    assert sync_run(tmp_path, mode="offline") == "offline://run"
    assert calls["init"]["entity"] == "meric233"
    assert calls["init"]["project"] == "drift-sts2"
    assert calls["init"]["mode"] == "offline"
    assert calls["logs"] == [(2, {"loss": 0.25})]
    assert calls["finished"] is True
