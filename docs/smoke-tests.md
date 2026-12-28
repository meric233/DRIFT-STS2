# Smoke tests and launch sequence

These tests intentionally proceed from logic that can fail locally to tests
that require the licensed game and cluster. Do not skip a failed stage and
treat a later run as evidence about the training comparison.

## Stage 0: checkpoint-surgery logic

This stage uses the pinned real SpireNet model with SpireNet's synthetic frame
generator. It requires neither Slay the Spire 2 nor a GPU.

From the repository root, after installing the dependencies in `pyproject.toml`:

```bash
python -m pytest
python scripts/smoke_tokenizer_boundary.py
```

The smoke:

1. constructs a source SpireNet and independently seeded destination networks;
2. copies only parameters classified as the learned pre-Transformer token
   encoder from the source;
3. freezes those parameters;
4. confirms fresh Transformer and action-head weights were not copied;
5. performs one direct-policy-gradient-shaped update on one destination;
6. performs one teacher-label imitation update on the other;
7. verifies that no frozen digest changed and no frozen parameter received a
   gradient.

An allowlist in `src/drift_sts2/tokenizer_freeze.py` classifies every parameter.
If the pinned upstream revision changes or a later SpireNet migration adds an
unknown module, the test fails for review.

On 2026-12-27, the synthetic model smoke passed locally with a compatibility
installation of PyTorch 2.2.2 on an Intel Mac. Current PyTorch releases do not
provide that wheel. The same tests and script also passed in the Linux
`linux-cpu-smoke` GitHub Actions job with PyTorch 2.16.0+cpu. That job runs the
repository's declared PyTorch requirement (`torch>=2.7`) and publishes
`smoke-result.json`. Passing on the local compatibility installation is useful
for development but the Linux run is the authoritative environment check.

## Stage 1: released checkpoint surgery

The first two targets are Ironclad and Silent on STS2 v0.114.0, using the
newest checkpoints compatible with the public SpireNet training code:

- `IRONCLAD-S49-v41954-ema.pt` from SpireNet v2.1;
- `SILENT-S35v3-v133333-ema.pt` from SpireNet v2.1.

The released files have been downloaded and checksum-verified. The current
freeze allowlist classified every EMA tensor without an unknown module, and
the resulting digests are recorded under `manifests/`. SpireNet's v2.2 weights
are newer but contain specialist control modules absent from the public
training implementation; they are not usable for this experiment without a
separate port.

The next smoke must load one actual released SpireNet checkpoint and the game
catalog with the matching vocabulary and catalog hashes. It will:

- load the checkpoint without modifying it;
- construct the fresh destination model with the same layout and model config;
- copy and freeze the audited pre-Transformer parameter set;
- write a SHA-256 manifest to a run directory outside Git;
- evaluate the frozen public encoder path before training;
- train briefly and rerun the digest check.

Character/checkpoint selection is complete. This stage requires an execution
environment with the licensed, matching game installation because the public
checkpoint contains weights and hash identifiers, not the game-derived catalog
or compiled game assembly.

The executable job is `slurm/checkpoint-smoke.sbatch`. The cluster environment
has already passed preflight on an RTX A6000 with PyTorch 2.8.0+cu128.

## Stage 2: cluster and GPU

Use a short bounded Slurm allocation. Record in the run directory:

- hostname, Slurm job ID, partition, account, and QOS;
- GPU model and driver;
- Python, PyTorch, CUDA, and SpireNet revision;
- game build checksum;
- checkpoint checksum and frozen parameter manifest.

The first GPU smoke repeats Stage 0 in the project's supported environment and
then runs a small existing SpireNet evaluation unchanged. This validates the
game host, observation protocol, legal actions, and evaluation plumbing before
the frozen-trunk model is used.

## Stage 3: game rollout of the modified model

Only after Stages 0-2 pass:

1. request a small number of nominal-game rollouts through the modified model;
2. verify legal actions, shapes, finite losses, and checkpoint save/resume;
3. inspect a short training log for nonzero gradients in Transformer and head
   parameters;
4. rerun the frozen-parameter manifest check;
5. stop and review before launching a longer pilot.

The game executable, assemblies, localization tables, and checkpoints are not
stored in this repository.
