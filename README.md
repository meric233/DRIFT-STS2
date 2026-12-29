# DRIFT-STS2

This repository will contain the code, configurations, and records for a
controlled comparison of two ways to train a Slay the Spire 2 policy:

1. **Direct RL:** train a public-information policy directly from game return.
2. **Privileged-teacher distillation:** train an RL teacher that also observes
   causally valid hidden information, then train a public-information student
   by DAgger-style imitation.

The experiment is inspired by *One Phase Is Enough: Sim-to-Real Transfer with
Direct Visual Reinforcement Learning* (DRIFT). We are testing whether its
central comparison transfers to a symbolic, stochastic game with long-horizon
decisions and hidden future information. We are not assuming that the result
will reproduce.

## Current status

The repository is at the specification stage. No training result, released
model, or runnable experiment is available yet.

The working protocol records accepted design choices separately from questions
that still need an explicit decision:

- [Experiment protocol](docs/experiment-protocol.md)
- [Smoke tests and launch sequence](docs/smoke-tests.md)
- [Slurm relay workflow](docs/cluster-relay.md)
- [Game-version target](docs/game-version.md)
- [v0.115.0 port and asset preparation](docs/v0115-port.md)
- [Slurm safety rules](docs/slurm-safety.md)
- [Implementation and decision record](docs/implementation-decisions.md)

## Initial smoke

The current code tests the checkpoint boundary on SpireNet's synthetic game
frames. It does not yet run the licensed game.

```bash
python -m pytest
python scripts/smoke_tokenizer_boundary.py
```

The implementation pins official SpireNet as a Git submodule and freezes only
its learned pre-Transformer token pipeline. Transformer and policy parameters
start fresh. Linux CI runs the smoke with the supported PyTorch requirement.

## References

- *One Phase Is Enough: Sim-to-Real Transfer with Direct Visual Reinforcement
  Learning* is the robotics manuscript supplied for this project; the
  repository does not redistribute its PDF.
- [AlphaDefect](https://arxiv.org/html/2611.31076v2) and its
  [public implementation](https://github.com/hmty-CHEN/AlphaDefect-Public)
- [SpireNet](https://arxiv.org/html/2612.14299v1) and its
  [public implementation](https://github.com/YuuLuo/spirenet)

## Important boundaries

- We do not distribute Slay the Spire 2, game assemblies, localization tables,
  or other game-derived assets. A contributor must obtain a licensed copy of
  the required game build.
- Training distributions use the unmodified game. Numerical card changes are
  reserved for evaluation-only distribution-shift experiments.
- Large checkpoints and rollout data do not belong in ordinary Git history.
- A license for this repository's original code has not yet been selected.
