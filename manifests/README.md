# Released checkpoint manifests

These JSON files record the tokenizer/policy boundary for the first two
experiment targets. They are derived from the released EMA weights and do not
redistribute model weights or game data.

Selected checkpoints:

| Character | SpireNet release | Game build | Frozen encoder tensors | Trainable policy tensors | Checkpoint SHA-256 |
| --- | --- | --- | ---: | ---: | --- |
| Ironclad | v2.1 | v0.114.0 | 115 | 105 | `7834cb9f99c75aaee9eb7b919f4fcf1b2ed443b529907e9d014df23ee33fc686` |
| Silent | v2.1 | v0.114.0 | 66 | 102 | `b3b7951fce2e4c98fad5dbe3165e62cd116ed1bb883838f62853fc3ed594c3dc` |

The counts are EMA state-dictionary tensors classified by the repository's
explicit allowlist. A later checkpoint smoke must confirm the same boundary on
an actually constructed model, after the licensed game's catalog and
localization input tables are available.

## Why these releases

SpireNet v2.2 publishes newer Ironclad and Silent weights for the same game
build. Those checkpoints contain additional character-control modules such as
`ironclad_control_v2` and `silent_control_v2`. The public SpireNet training
implementation pinned by this repository does not define those modules; the
v2.2 release documents SpireAdvisor as the supported inference path.

The v2.1 weights are the newest published Ironclad and Silent checkpoints that
can be rebuilt and trained with the public SpireNet implementation. Their
parameter names all fit the audited freeze boundary. We do not misclassify or
silently discard v2.2 control modules.

## Rebuild a manifest

```bash
python scripts/build_checkpoint_manifest.py \
  checkpoints/IRONCLAD-S49-v41954-ema.pt \
  --output manifests/IRONCLAD-S49-v41954-ema.json \
  --character IRONCLAD \
  --release v2.1 \
  --game-build v0.114.0 \
  --spirenet-commit 192d5c650e8156481db515c67fc5fa182e6c7a13 \
  --expected-sha256 7834cb9f99c75aaee9eb7b919f4fcf1b2ed443b529907e9d014df23ee33fc686
```

Checkpoint files belong in the Git-ignored `checkpoints/` directory and must
be downloaded separately from the official SpireNet release.
