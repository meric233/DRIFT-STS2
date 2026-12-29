#!/usr/bin/env python3
"""Verify that a PPO smoke checkpoint left the frozen tokenizer bit-identical."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

TOKEN_ENCODER_ROOTS = frozenset({
    "ids", "static", "type_emb", "in_proj", "link_own", "link_rel",
    "phi_var", "phi_kid", "in_norm", "multiseat_intent_missing",
    "coop_screen", "forecast_in", "forecast_gate", "calc_in", "calc_gate",
    "ahead_in", "ahead_gate", "mend_target_gate", "history_proj",
    "structured_obs", "public_inputs_v2", "relic_mech", "class_mech",
    "tactical_mech", "fool_mech", "crystal_mech", "class_deck_mech",
})


def digest(t: torch.Tensor) -> str:
    h = hashlib.sha256()
    x = t.detach().cpu().contiguous()
    h.update(str(x.dtype).encode("ascii"))
    h.update(b"\0")
    h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--trained", type=Path, required=True)
    a = ap.parse_args()
    source = torch.load(a.source, map_location="cpu", weights_only=True)
    trained = torch.load(a.trained, map_location="cpu", weights_only=True)
    src = source["ema"]
    frozen = [name for name in trained["model"] if name.split(".", 1)[0] in TOKEN_ENCODER_ROOTS]
    trainable = [name for name in trained["model"] if name not in frozen]
    unchanged_frozen = [name for name in frozen if digest(trained["model"][name]) == digest(src[name])]
    unchanged_ema = [name for name in frozen if digest(trained["ema"][name]) == digest(src[name])]
    changed_trainable = [
        name for name in trainable if digest(trained["model"][name]) != digest(src[name])
    ]
    if len(unchanged_frozen) != len(frozen) or len(unchanged_ema) != len(frozen):
        raise SystemExit("a frozen tokenizer tensor changed in the PPO checkpoint")
    if not any(n.startswith("blocks.") for n in changed_trainable):
        raise SystemExit("the fresh Transformer did not change during the PPO update")
    if not any(n.startswith("act_score.") for n in changed_trainable):
        raise SystemExit("the fresh action head did not change during the PPO update")
    drift = trained["extra"].get("drift_frozen_tokenizer")
    if not drift or drift["frozen_parameters"] != len(frozen):
        raise SystemExit("checkpoint lacks the DRIFT frozen-tokenizer manifest")
    print(json.dumps({
        "source": str(a.source),
        "trained_checkpoint": str(a.trained),
        "frozen_parameters": len(frozen),
        "frozen_model_bit_identical": len(unchanged_frozen),
        "frozen_ema_bit_identical": len(unchanged_ema),
        "trainable_parameters_changed": len(changed_trainable),
        "fresh_transformer_changed": any(n.startswith("blocks.") for n in changed_trainable),
        "fresh_action_head_changed": any(n.startswith("act_score.") for n in changed_trainable),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
