#!/usr/bin/env python3
"""Real-host gate for the training-only ordered draw-pile trailer."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/spirenet/py"))

from spire.host import ActionRejected, HostConfig, HostProcess, real_host_spec
from spire.proto import ResetCmd, hdraw_problems
from spire.schema import ResetFlag
from spire.vocab import Catalog, Vocab


def launch(spec_path: Path, name: str, log_path: Path, *, training_hidden: bool) -> HostProcess:
    spec = real_host_spec(spec_path)
    return HostProcess(
        HostConfig(
            command=spec.command,
            env=spec.process_env(),
            name=name,
            verify_hashes=True,
            start_timeout=120.0,
            reset_timeout=60.0,
            step_timeout=60.0,
            log_path=str(log_path),
        ),
        training_hidden=training_hidden,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs/smoke-ironclad-teacher-v0115.json")
    ap.add_argument("--vocab", type=Path, default=ROOT / "third_party/spirenet/host/out/bin/SpireHost/release/vocab/vocab.json")
    ap.add_argument("--catalog", type=Path, default=ROOT / "third_party/spirenet/host/out/bin/SpireHost/release/vocab/catalog.json")
    ap.add_argument("--log-dir", type=Path, required=True)
    ap.add_argument("--max-decisions", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    args.log_dir.mkdir(parents=True, exist_ok=True)
    vocab = Vocab.load(args.vocab)
    catalog = Catalog.load(args.catalog, vocab)
    cfg = json.loads(args.config.read_text())
    flags = int(cfg["actor"]["reset_flags"])
    if cfg["tokenizer"].get("structured_obs"):
        flags |= int(ResetFlag.STRUCTURED_REFS)
    if cfg["tokenizer"].get("public_inputs_v2"):
        flags |= int(ResetFlag.PUBLIC_INPUTS_V2)
    hidden_flags = flags | int(ResetFlag.HIDDEN)
    ironclad = vocab.id("character", "IRONCLAD")

    ordinary = launch(
        ROOT / "third_party/spirenet/py/configs/hosts/linux.toml",
        "hidden-boundary-ordinary",
        args.log_dir / "ordinary.stderr.log",
        training_hidden=True,
    )
    refused = False
    try:
        try:
            ordinary.reset_with(ResetCmd(
                characters=(ironclad,),
                ascension=10,
                seed=args.seed,
                flags=hidden_flags,
                max_decisions=args.max_decisions,
            ))
        except ActionRejected as exc:
            refused = exc.code == 3
    finally:
        ordinary.close()
    if not refused:
        raise SystemExit("ordinary host did not refuse RESET flag HIDDEN with ERROR 3")

    teacher = launch(
        ROOT / "third_party/spirenet/py/configs/hosts/linux_teacher.toml",
        "hidden-boundary-teacher",
        args.log_dir / "teacher.stderr.log",
        training_hidden=True,
    )
    frames = 0
    hidden_rows_max = 0
    hidden_frames = 0
    first_hidden = None
    try:
        frame = teacher.reset_with(ResetCmd(
            characters=(ironclad,),
            ascension=10,
            seed=args.seed,
            flags=hidden_flags,
            max_decisions=args.max_decisions,
        ))
        while True:
            frames += 1
            if frame.hdraw is None:
                raise AssertionError("teacher frame has no HDRAW trailer")
            problems = hdraw_problems(frame)
            if problems:
                raise AssertionError(f"HDRAW invariants failed at frame {frames}: {problems}")
            rows = int(frame.hdraw.shape[0])
            if rows:
                hidden_frames += 1
                hidden_rows_max = max(hidden_rows_max, rows)
                if first_hidden is None:
                    first_hidden = frame.hdraw[: min(rows, 8)].tolist()
            if frame.is_terminal or frames >= args.max_decisions:
                break
            if frame.n_actions <= 0:
                raise AssertionError(f"nonterminal frame {frames} has no actions")
            frame = teacher.step((frames * 7 + 3) % frame.n_actions)
    finally:
        teacher.close()

    if hidden_frames == 0:
        raise SystemExit("bounded episode never entered a state with a nonempty draw pile")
    print(json.dumps({
        "ordinary_host_refused_hidden": refused,
        "flags": hidden_flags,
        "frames_checked": frames,
        "frames_with_hidden_draw": hidden_frames,
        "max_hidden_rows": hidden_rows_max,
        "first_hidden_rows": first_hidden,
        "vocab_hash": int(vocab.hash),
        "catalog_hash": int(catalog.hash),
        "status": "PASS",
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
