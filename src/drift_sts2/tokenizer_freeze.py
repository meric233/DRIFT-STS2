"""Checkpoint surgery for a frozen SpireNet entity tokenizer.

The boundary implemented here follows SpireNet's actual computation. The
deterministic FeatureDecoder has no learned parameters. Learned modules that
produce or refine pre-Transformer entity tokens are copied from a source
checkpoint and frozen. The contextual Transformer, its conditioning, its
heads, and its training-only critic remain freshly initialized and trainable.

This is deliberately an allowlist. If a SpireNet revision adds a learned
module whose ownership is ambiguous, classification fails instead of silently
leaving part of the intended tokenizer trainable.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from torch import nn


# Modules that create initial token embeddings or enrich/refine those tokens
# before contextual self-attention. Optional mechanism encoders belong here:
# their learned weights encode game information even when their output is
# injected after a Transformer block.
TOKEN_ENCODER_ROOTS = frozenset(
    {
        "ids",
        "static",
        "type_emb",
        "in_proj",
        "link_own",
        "link_rel",
        "phi_var",
        "phi_kid",
        "in_norm",
        "multiseat_intent_missing",
        "coop_screen",
        "forecast_in",
        "forecast_gate",
        "calc_in",
        "calc_gate",
        "ahead_in",
        "ahead_gate",
        "mend_target_gate",
        "history_proj",
        "structured_obs",
        "public_inputs_v2",
        "relic_mech",
        "class_mech",
        "tactical_mech",
        "fool_mech",
        "crystal_mech",
        "class_deck_mech",
    }
)

# Contextual computation and policy/value heads. Conditioning and optional
# plan/ban conditioning are included here because they parameterize the
# trainable Transformer rather than encode entity tokens.
TRAINABLE_ROOTS = frozenset(
    {
        "cond_asc",
        "cond_seats",
        "cond_char",
        "cond_mlp",
        "blocks",
        "out_norm",
        "act_refs",
        "act_ctx",
        "act_score",
        "value_head",
        "val_dist",
        "aux_head",
        "critic",
        "plan_cond_emb",
        "plan_global_emb",
        "plan_post_emb",
        "ban_cond_proj",
    }
)


class UnknownParameterError(ValueError):
    """Raised when checkpoint surgery encounters an unclassified parameter."""


@dataclass(frozen=True)
class FrozenSnapshot:
    """SHA-256 digests and tensor metadata for frozen parameters."""

    entries: dict[str, dict[str, Any]]

    def assert_unchanged(self, model: nn.Module) -> None:
        assert_frozen_unchanged(model, self)


def _root(name: str) -> str:
    return name.split(".", 1)[0]


def classify_parameter_names(names: Iterable[str]) -> tuple[list[str], list[str]]:
    """Classify an ordered parameter-name sequence into encoder and trainable sets."""

    token_encoder: list[str] = []
    trainable: list[str] = []
    unknown: list[str] = []
    for name in names:
        root = _root(name)
        if root in TOKEN_ENCODER_ROOTS:
            token_encoder.append(name)
        elif root in TRAINABLE_ROOTS:
            trainable.append(name)
        else:
            unknown.append(name)
    if unknown:
        shown = ", ".join(unknown[:12])
        more = "" if len(unknown) <= 12 else f" (and {len(unknown) - 12} more)"
        raise UnknownParameterError(
            "review the frozen-tokenizer boundary for new SpireNet parameters: "
            f"{shown}{more}"
        )
    if not token_encoder:
        raise ValueError("model has no parameters classified as token encoder")
    if not trainable:
        raise ValueError("model has no trainable parameters")
    return token_encoder, trainable


def classify_parameters(model: nn.Module) -> tuple[list[str], list[str]]:
    """Return ``(token_encoder_names, trainable_names)`` in model order."""

    return classify_parameter_names(name for name, _ in model.named_parameters())


def parameter_digest(parameter: torch.Tensor) -> str:
    """Hash a parameter's dtype-tagged CPU bytes."""

    tensor = parameter.detach().cpu().contiguous()
    raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(b"\0")
    digest.update(raw)
    return digest.hexdigest()


def snapshot_parameters(
    parameters: Mapping[str, torch.Tensor],
    names: Iterable[str] | None = None,
) -> FrozenSnapshot:
    """Hash selected named tensors from a model or a checkpoint state dictionary."""

    entries: dict[str, dict[str, Any]] = {}
    selected = parameters.keys() if names is None else names
    for name in selected:
        parameter = parameters[name]
        entries[name] = {
            "sha256": parameter_digest(parameter),
            "shape": list(parameter.shape),
            "dtype": str(parameter.dtype),
        }
    return FrozenSnapshot(entries)


def assert_frozen_unchanged(model: nn.Module, snapshot: FrozenSnapshot) -> None:
    """Fail if a frozen parameter changed, became trainable, or received a grad."""

    params = dict(model.named_parameters())
    changed: list[str] = []
    for name, expected in snapshot.entries.items():
        if name not in params:
            changed.append(f"{name} (missing)")
            continue
        parameter = params[name]
        if parameter.requires_grad:
            changed.append(f"{name} (requires_grad=True)")
        if parameter.grad is not None:
            changed.append(f"{name} (grad present)")
        if parameter_digest(parameter) != expected["sha256"]:
            changed.append(f"{name} (weights changed)")
    if changed:
        shown = ", ".join(changed[:12])
        more = "" if len(changed) <= 12 else f" (and {len(changed) - 12} more)"
        raise AssertionError(f"frozen token encoder was modified: {shown}{more}")


def install_frozen_token_encoder(
    source: nn.Module,
    destination: nn.Module,
) -> FrozenSnapshot:
    """Copy only pre-Transformer encoder parameters from source to destination.

    ``destination`` must already contain freshly initialized Transformer,
    policy/value, and optional critic parameters. Nothing outside the token
    encoder allowlist is copied.
    """

    source_frozen, _ = classify_parameters(source)
    destination_frozen, _ = classify_parameters(destination)
    if source_frozen != destination_frozen:
        raise ValueError("source and destination have different tokenizer parameter layouts")

    source_params = dict(source.named_parameters())
    destination_params = dict(destination.named_parameters())
    for name in destination_frozen:
        old = source_params[name].detach()
        new = destination_params[name]
        if old.shape != new.shape:
            raise ValueError(f"shape mismatch for {name}: source {old.shape}, destination {new.shape}")
        with torch.no_grad():
            new.copy_(old.to(device=new.device, dtype=new.dtype))
        new.requires_grad_(False)

    snapshot = snapshot_parameters(dict(destination.named_parameters()), destination_frozen)
    snapshot.assert_unchanged(destination)
    return snapshot


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Return only parameters intended for optimization, in model order."""

    _, names = classify_parameters(model)
    params = dict(model.named_parameters())
    result = [params[name] for name in names]
    if any(not parameter.requires_grad for parameter in result):
        raise ValueError("a Transformer or policy parameter unexpectedly requires_grad=False")
    return result


def write_manifest(
    path: str | Path,
    snapshot: FrozenSnapshot,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Write a human-readable manifest of the frozen checkpoint boundary."""

    payload = {
        "format_version": 1,
        "metadata": dict(metadata or {}),
        "parameters": snapshot.entries,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
