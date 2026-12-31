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
    private = [name for name in trained["model"]
               if name.startswith(("private_tokens.", "critic_private_tokens."))]
    trainable = [name for name in trained["model"] if name not in frozen and name not in private]
    unchanged_frozen = [name for name in frozen if digest(trained["model"][name]) == digest(src[name])]
    unchanged_ema = [name for name in frozen if digest(trained["ema"][name]) == digest(src[name])]
    changed_trainable = [
        name for name in trainable
        if name in src and digest(trained["model"][name]) != digest(src[name])
    ]
    new_trainable = [name for name in trainable if name not in src]
    new_trainable_nonzero = [
        name for name in new_trainable if trained["model"][name].abs().sum().item() > 0
    ]
    private_present = bool(private)
    private_changed = bool(private) and any(
        trained["model"][name].abs().sum().item() > 0 for name in private
    )
    if len(unchanged_frozen) != len(frozen) or len(unchanged_ema) != len(frozen):
        raise SystemExit("a frozen tokenizer tensor changed in the PPO checkpoint")
    if not any(n.startswith("blocks.") for n in changed_trainable):
        raise SystemExit("the fresh Transformer did not change during the PPO update")
    if not any(n.startswith("act_score.") for n in changed_trainable):
        raise SystemExit("the fresh action head did not change during the PPO update")
    if new_trainable and not new_trainable_nonzero:
        raise SystemExit("newly added training-only modules did not participate in training")
    if private_present and not private_changed:
        raise SystemExit("teacher private-token parameters did not participate in training")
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
        "new_trainable_parameters": len(new_trainable),
        "new_trainable_parameters_nonzero": len(new_trainable_nonzero),
        "fresh_transformer_changed": any(n.startswith("blocks.") for n in changed_trainable),
        "fresh_action_head_changed": any(n.startswith("act_score.") for n in changed_trainable),
        "teacher_private_tokens_present": private_present,
        "teacher_private_tokens_nonzero": private_changed,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
