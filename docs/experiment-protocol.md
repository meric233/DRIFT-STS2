# DRIFT-STS2 experiment protocol

Status: working specification, not preregistered

This document separates decisions already accepted for the project from items
that still require explicit approval. It describes the intended primary
experiment; smoke tests and later extensions do not replace it.

## Research question

Given equal deployable-policy inputs, architecture, and total training
resources, does direct reinforcement learning produce a public-information
policy that is more robust than a policy trained by imitation from a teacher
with hidden future information?

The proposed explanation is realizability: a privileged teacher's action can
depend on information absent from the student's observation. Imitation must
learn an average behavior over hidden situations the student cannot identify.
Direct RL optimizes behavior against game return and may learn strategies that
are less dependent on that unavailable information.

## Primary comparison

The primary comparison follows DRIFT's full-pipeline budget comparison.

| Arm | Actor inputs | Training signal |
| --- | --- | --- |
| Direct | Public information | PPO on game return |
| Privileged teacher | Public information plus permitted hidden information | PPO on game return |
| Distilled student | Public information | DAgger-style imitation of the frozen teacher |

The direct arm receives the complete training budget. In the two-phase arm,
teacher and student training share the same total budget. A comparison that
treats an already-trained teacher as free is a separate diagnostic and does
not replace this primary comparison.

Training-time critics may use privileged state because critics are absent at
deployment. Their access must be controlled across arms so that privileged
actor information is not confused with a better value estimate.

## Environment and distribution

- Primary implementation and environment: SpireNet.
- AlphaDefect is a reference for its documentation of hidden state and
  training-time privileged critics.
- The initial scope is two or three characters. The characters are not yet
  selected.
- Both arms train on the original game with its ordinary randomness. No card
  statistics, mechanics, reward distributions, encounter distributions, or
  other game rules are modified during training.
- Numerical modifications are evaluation-only OOD interventions. They must
  change authoritative values seen by the engine and observation pipeline,
  while leaving the learned encoder parameters fixed.

## Frozen encoder and trainable Transformer

SpireNet first converts game records into normalized entity features. A
learned pre-Transformer stage then maps IDs, original catalog attributes, and
numeric attributes into initial entity tokens. The Transformer contextualizes
those tokens, and an action head scores legal candidates.

The intended primary initialization is:

- take the learned pre-Transformer tokenization parameters from a released
  final SpireNet checkpoint;
- freeze those parameters;
- initialize the Transformer and action/value heads independently of the
  released checkpoint;
- give Direct and the student the same frozen public encoder and matched
  fresh-Transformer initialization;
- give the privileged teacher a separate trainable private-information path.

The deterministic feature-normalization code has no learned parameters. The
exact parameter manifest for the frozen learned tokenizer will be recorded
after auditing the selected checkpoint. Training must leave every frozen
parameter unchanged.

## Privileged information

Privilege is limited to hidden information that:

1. is unavailable in the deployable public observation;
2. is available before the teacher selects its current action; and
3. cannot be changed by that current action.

Invariance to the current action must be established from the engine's data
flow. Merely occurring far in the future does not establish invariance: a
current decision can change the route and therefore which future rewards or
rooms are reached.

Initial candidates include remaining draw order before the next shuffle and
future contents already pre-generated independently of the current decision.
The exact enabled fields require an engine audit and leakage tests.

## Evaluation

- In-distribution evaluation uses fresh seeds from the original training
  distribution.
- OOD evaluation changes numerical properties of existing cards while
  preserving their identities, legal action spaces, and underlying mechanisms.
- Perturbation families and strengths must be chosen before final evaluation.
- Checkpoints are selected on development panels; final test panels remain
  sealed until the comparison is fixed.
- Report complete-run outcomes, uncertainty intervals, paired seed
  comparisons, and failure locations. Training-method claims require
  independent training replicates.

## Resource accounting

The primary analysis matches total resources consumed from a common starting
state through the final policy. Because STS2 rollouts use CPU-hosted game
engines as well as GPU learners, GPU-hours alone are insufficient. Report
learner GPU time, CPU engine time, allocated wall-clock time, and experience
separately, with a combined accounting rule fixed before final runs.

The intended engineering workflow is a GitHub relay. Code and small result
summaries travel through this repository; checkpoints and full rollout data
remain on shared cluster storage or transfer through an appropriate artifact
store.

## Decisions still open

- characters, game build, and final ascension;
- selected released SpireNet checkpoints and the frozen parameter manifest;
- exact treatment of the historical 4M-to-19M training procedure;
- whether the primary analysis includes a same-public-information teacher
  control;
- the combined CPU/GPU budget-matching rule;
- training-replicate count and evaluation panel sizes;
- permitted hidden-information fields for the primary teacher;
- evaluation-only numerical perturbation families and strengths;
- repository license.
