"""Offline-first Weights & Biases replay for completed SpireNet runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def scalar_metrics(path: Path) -> list[tuple[int, dict[str, float]]]:
    """Read finite numeric metrics from SpireNet's metrics.jsonl."""
    rows: list[tuple[int, dict[str, float]]] = []
    if not path.is_file():
        return rows
    last_step = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        try:
            row: dict[str, Any] = json.loads(raw)
        except json.JSONDecodeError:
            continue
        scalar = {
            str(k): float(v) for k, v in row.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
            and k not in ("t", "elapsed", "updates")
        }
        step = int(row.get("updates", last_step))
        last_step = max(last_step, step)
        if scalar:
            rows.append((step, scalar))
    return rows


def sync_run(run_dir: str | Path, *, entity: str = "meric233",
             project: str = "drift-sts2", mode: str = "offline") -> str:
    """Replay a completed Run directory into a W&B run; return its id/url."""
    if mode not in ("offline", "online", "disabled"):
        raise ValueError("mode must be offline, online, or disabled")
    try:
        import wandb
    except ImportError as error:
        raise RuntimeError("Install the optional 'wandb' dependency to synchronize runs") from error
    root = Path(run_dir).resolve()
    config_path = root / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    run = wandb.init(
        entity=entity,
        project=project,
        name=root.name,
        config=config,
        mode=mode,
        dir=str(root / "wandb"),
    )
    try:
        for step, metrics in scalar_metrics(root / "metrics.jsonl"):
            wandb.log(metrics, step=step)
        return str(getattr(run, "url", None) or getattr(run, "id", ""))
    finally:
        wandb.finish()
