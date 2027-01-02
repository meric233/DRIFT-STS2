# DRIFT-STS2 implementation and decision record

Last updated: 2026-12-29

This is the consolidated operational record. The experiment protocol remains
the research specification; this file records what was implemented, what was
learned from real executions, and which decisions are still open.

## Research question

Under matched deployable inputs and full-pipeline resources, does direct PPO
learn a more robust public-information policy than DAgger imitation of a
teacher that observes additional hidden information?

## Accepted decisions

### Environment and scope

- Primary environment: SpireNet's real game host running Slay the Spire 2.
- Characters: Ironclad and Silent. Ironclad is the first implementation target.
- Game build: v0.115.0, release commit `5b7e59a8`.
- Training uses the unmodified original game distribution. Numerical card
  changes are reserved for evaluation-only OOD experiments.
- The licensed game stays outside Git at
  `/data/scratch/meric/sts2-v115/Slay the Spire 2`.
- The Windows installation contains `YunaNecrobinderSkin`. The preparation
  script copies only an explicit assembly allowlist and verifies that no mod
  or skin file enters the runtime directory.

### Model initialization

- Freeze the learned pre-Transformer tokenizer taken from a released SpireNet
  checkpoint. This includes identity embeddings, catalog/static priors,
  numeric input projections, relation/pooling modules, and other learned
  modules that produce or refine initial entity tokens.
- Do not copy the released contextual Transformer, action head, value heads,
  or optimizer state into the new policy. They start fresh.
- Direct PPO and the future public student receive the same frozen public
  tokenizer and matched fresh Transformer initialization.
- The privileged teacher keeps the same frozen public path and adds a separate
  trainable private encoder. Private tokens are added alongside public tokens
  in the teacher Transformer; hidden values are not routed through the frozen
  public encoder.
- The abstraction boundary is the engine's finished semantic result, not a
  seed or raw random integer. The engine initializes its pseudo-random
  generators, consumes random values, and applies reward/card/relic rules.
  Only the resulting structured fact or forecast token is sent to the private
  encoder immediately before the Transformer.
- Released SpireNet v2.1 weights are used because they are the newest weights
  whose complete architecture is present in the public SpireNet implementation.
  v2.2 inference weights require additional specialist control modules found in
  SpireAdvisor but absent from the public trainer.

### Privileged information

- Hidden information may include only facts that exist before the current
  action is selected and cannot be changed by that action.
- The current ordered draw pile is a valid hidden fact. A future shuffled pile
  whose contents or order depend on whether the current action exhausts a card
  is not a fixed fact at the current decision.
- Action-dependent futures cannot be handed to the teacher as fixed hidden
  observations. Whether to provide action-conditioned counterfactual
  consequences as a stronger privileged perspective is under review.
- Counterfactual forecasts for every action would be a different planning
  experiment. If considered later, they must show expected outcomes over legal
  randomness, not reveal the realized RNG outcome. They will not be mixed into
  the primary privileged-teacher comparison without a separate decision.
- Reward-related privilege is a priority. Actual engine fields must be audited:
  only rewards, relics, encounters, or other content already generated
  independently of the current action qualify.
- An opaque seed or RNG counter is not a useful primary input. Structured
  hidden facts exposed by the engine are required.

### RNG mechanism investigation

The displayed run seed is not a fixed list of rewards or a single random
number. It initializes several independent pseudo-random streams. The run has
its own stream set, each player has four streams (`Rewards`, `Shops`,
`Transformations`, and `NonCombatGeneration`), and monsters/encounters can have
their own generators. SpireNet's state signature records each stream's
counter and internal generator state.

An action changes future outcomes by changing which code consumes values from
which stream. The same seed with different actions therefore produces
different rewards even though a fixed seed and fixed action sequence are
deterministic. Giving the network the original seed alone would also omit the
current progress of every stream.

The raw seed is information-theoretically informative but not a useful neural
representation. Its bits have no smooth relationship to card identities or
long-term value. A Transformer would have to learn the game's pseudo-random
generator, stream routing, and eventual reward procedures, or memorize training
seeds. Neither is expected to generalize to unseen seeds. The main teacher will
not receive the opaque seed directly.

The seed may remain inside the simulator as the mechanism used to derive
structured information:

- AlphaDefect's `future_content` emits content already generated by the run.
- Its `oracle` prototype clones current RNG state to project near-term card,
  potion, relic, and unknown-room outcomes without mutating the live game.
- That oracle is approximate when reward-modifying hooks, deck changes, or
  later actions alter the actual draws.
- Exact counterfactual outcomes require simulator rollouts for every candidate
  action, with an explicit horizon and continuation policy.

### What is actually pre-generated

- Normal encounters, elites, bosses, Ancients, and events are prepared when the
  run/acts are created. Later actions do not rewrite these tables; the route
  determines which entries are reached.
- Relic candidates are held in ordered relic-grab bags. The game state
  serializes these bags, so their current queues are real hidden information.
  There is not one universal sequence such as "the first two relics obtained
  anywhere." Reward source and rolled rarity determine which queue is used and
  how many candidates are consumed.
- Shop inventory is generated when a merchant room is entered. Future shop
  contents are not stored at Act-1 start, and purchases/restocks and earlier
  random draws can change later shops.
- Post-fight card rewards are populated when their reward screen is created.
  Their options depend on current rules, modifiers, relic bags, and reward
  random-stream progress rather than being selected at run start.
- Therefore an exact list of all card rewards, relics, and shops the policy
  will obtain in Acts 2 and 3 is not available as a static observation at
  Act-1 start. Producing such a list requires an assumed future policy/route
  and simulator rollouts; changing later choices can change the list.

### Long-horizon reward requirement

The student clarified that near-term normal-fight and elite card-reward
projections are not sufficient for the primary teacher. The required privilege
is early awareness of powerful long-horizon outcomes, especially boss card
rewards, shops, and relics obtainable through elite/chest/shop sources.

Those outcomes are not stored at Act-1 start. They depend on the later route,
actions, accumulated random-stream consumption, modifiers, and acquired
relics. Therefore the simple current-state near-term forecast is an
engineering subcomponent only, not the accepted primary teacher input.

Providing long-horizon knowledge requires one of:

- simulator rollouts from candidate actions with true hidden state and an
  explicit continuation policy;
- a learned privileged forecasting model trained against long-horizon
  realized outcomes, whose prediction error must be measured; or
- a weaker corpus-level belief summary describing likely future rewards,
  which is not knowledge of the actual hidden future.

Raw seeds and raw random integers remain rejected as direct model inputs.

### Conservative primary teacher direction

The selected conservative direction avoids whole-run prediction:

- include the current ordered draw pile before its next shuffle;
- include the action-independent prepared encounter/event lists;
- expose bounded prefixes near both ends of each currently available relic
  queue, with relative position within that queue;
- do not expose the reward-stream draw that chooses which rarity an elite or
  other source requests;
- omit long-horizon ordinary and boss card-reward prediction from the primary
  teacher, because its realized value depends on later route and actions;
- omit future shop card inventories for the same reason;
- treat future shop-relic slots as an audit item: include a direct projection
  only if replay against the real v0.115 engine proves that the relevant queue
  positions are fixed independently of earlier choices.

This provides long-horizon structural privilege over strong relic options
without counterfactual simulation. It intentionally gives up privileged
knowledge of future boss card rewards. Current card rewards and an opened
shop's inventory remain public observations.

The public AlphaDefect v0.115 code stores relic candidates in `_deques` keyed
by `RelicRarity`; it contains both a player-specific bag and a shared run bag.
The exact set of queues, availability filtering, and which elite/chest/shop
sources consume the player versus shared bag must be verified against the
pinned v0.115 assembly before implementation.

The local macOS v0.115.0 assembly (same release commit `5b7e59a8`) was inspected
with .NET metadata/IL tooling. Findings:

- `RelicRarity` has values `None`, `Starter`, `Common`, `Uncommon`, `Rare`,
  `Shop`, `Event`, and `Ancient`. The bag is a dictionary keyed by the rarity
  values that actually have queues. It must not be hard-coded as exactly four.
- `RelicGrabBag.PullFromFront` scans from index zero upward and removes the
  first candidate accepted by its availability predicate.
- `PullFromBack` scans from the final index downward and removes the first
  accepted candidate.
- `GetAvailableDeque` handles availability and fallback when a requested queue
  has no candidate.
- Player and shared run relic bags are distinct state.

The private-token schema will enumerate the queues actually present in those
states and record the bag, queue label, relative end distance, and relic
identity. Source-to-bag/source-to-end mapping still needs an integration test
using real elite, chest, and shop rewards before the feature is accepted.

The first real v0.115 probe (`DRIFTPROBE1`, canonical seed `DR1FTPR0BE1`,
Ironclad A10) confirmed the runtime layout:

- player bag queues: Common, Uncommon, Rare, Shop;
- shared bag queues: Common, Uncommon, Rare, Shop, Event, Ancient;
- every nonempty queue exposes both front and back candidates.

The probe is read-only and stops at the first decision. Its sanitized result is
`reports/privilege-probe/ironclad-DRIFTPROBE1.json`.

The same probe also emits the prepared normal-encounter, elite-encounter,
event, boss, second-boss, and Ancient entries for all three acts. Those tables
are long; the teacher input uses bounded relative prefixes rather than
serializing every entry. For `DRIFTPROBE1`, bounded conversion yields 118 relic
tokens and 55 prepared encounter/event tokens.

### Deferred aggressive extension: route-first future oracle

This is the next research extension only after the conservative teacher is
implemented and verified. It is not part of the primary conservative teacher.

Proposed policy class:

- when an act map is available, the policy chooses its complete route through
  that act up front instead of selecting one node at a time;
- if the game does not expose future-act maps at run start, route commitment is
  made one act at a time when that map becomes available;
- from a complete current game state, the real engine simulates the committed
  route under an explicitly fixed continuation policy for combat, card picks,
  shop purchases, potion use, events, and rest-site choices;
- the simulated trajectory's strong future rewards may then be converted into
  privileged tokens for the teacher.

Theoretical feasibility: yes. Given the same game build, complete state,
actions, and random-generator state, the game is deterministic. The engine can
therefore enumerate the rewards encountered by a committed route and
continuation policy.

Scope limitation: fixing the route alone does not fix every card reward.
Later adaptive actions also consume random values and alter modifiers. The
projection is exact only for the simulated continuation. If the deployed
policy departs from that continuation, the forecast becomes stale and must be
recomputed or treated as a counterfactual upper bound.

This extension is best described as a planning/oracle teacher. It is more
aggressive than the conservative hidden-state teacher and should be evaluated
separately so improvements are not attributed to the relic-queue privilege.

### Actor/learner integration boundary

Production actor inference uses `GraphRunner` CUDA-graph staging. Each batch
key is copied into preallocated pinned tensors before graph replay. Teacher
private records therefore cannot be attached only in the eager path: both the
graph staging allocation and the eager path must carry the fixed-capacity
`private_records` and `private_mask` fields. A graph shape includes an explicit
private-token dimension. Public actor policies never request those fields.

The learner rollout representation must also distinguish public samples from
teacher samples. Private records are training-only metadata for the teacher
actor and must not be serialized into public game observations.

The preferred implementation delegates all random-number interpretation and
reward construction to the game engine. We do not reimplement the bit-level
generator or reward algorithms in Python for the model. The remaining audit is
to identify which semantic results are action-independent, which can be
projected from copied current RNG state, and which require counterfactual
simulation.

### Training comparison

- Use Drift's full-pipeline structure:
  - Direct PPO receives the entire training budget.
  - Two-phase training first trains and freezes a privileged teacher, then
    trains the public student with DAgger over states visited by that student.
- The primary comparison does not treat the teacher as free.
- Drift's manuscript does not state a precise numeric teacher/student hour
  split. The exact split for STS2 will be chosen only after measuring how
  quickly each phase learns. It will then be fixed before final evaluation.
- Direct and student deployable architectures are matched. The teacher is
  allowed a separate private encoder because it receives different inputs.
- Direct PPO and the privileged teacher receive the same training-only critic,
  and that critic may use all privileged information. This was accepted on
  2026-12-29. Critic privileges do not enter either deployed public actor.

### Logging

- Use Weights & Biases for experiment tracking.
- W&B entity: `meric233`; project: `drift-sts2`.
- Log offline on compute nodes so a network interruption cannot fail a Slurm
  job. Synchronize completed offline runs to W&B after authentication and
  connectivity checks. Online logging may replace this after a smoke confirms
  it is reliable.
- Track configuration, code revisions, frozen-tokenizer manifest, resource
  allocation, decisions collected, PPO updates, losses, entropy, episode
  outcomes, checkpoint lineage, and verification results.
- Credentials never enter Git. Online versus offline synchronization and the
  W&B entity/project must be selected before integration is enabled.

### Privileged critic and evaluation decisions

- Use the same training-only critic architecture for Direct, teacher, and
  student PPO. The critic may consume all private information available to
  that run, while a deployable actor must never consume critic-only inputs.
- Stock SpireNet's critic receives hidden draw order through its CRIT side
  input. It does not receive future relic or prepared-encounter records.
- Teacher actors consume private tokens in the Transformer, so the detached
  critic tower sees those states too.
- Public actors use `critic_private_tokens`: a dedicated trainable encoder
  whose outputs enter only the critic tower. Unit checks require public
  logits and value outputs to remain bit-identical with and without private
  records, and critic gradients to train this encoder without reaching the
  public trunk.
- Training rollouts sample stochastically. Primary evaluation also samples
  stochastically at temperature 1.0 with fixed, training-excluded seeds.
- The pilot panel is eight seeds per character at Ascension 10. Final
  evaluation should enlarge the same fixed panels before making a claim.

## Implementation completed

### v0.115 host port

- Forked public SpireNet under `meric233/spirenet`, branch `drift-v0115`.
- Built against the exact licensed v0.115 `sts2.dll` and game pack.
- Applied the public v0.115 observation API changes: immediate damage
  previews, AoE preview targeting, melody queries, ConductorsBaton state, and
  WahBlast melody queries.
- Adapted the veteran save profile to v0.115's per-mode win/loss statistics.
- Bound the removal-priority table to the v0.115 vocabulary and verified all
  700 card references.
- Generated the licensed runtime directory, localization bundle, and catalog
  on scratch. None are committed.

### Vocabulary and checkpoint migration

The v0.115 exporter produced vocabulary version 6 with hash `0x9237BD85` and
catalog hash `0xC3168E62`.

The append-only difference from v0.114.0 is:

```text
enum:StaticHoverTip: + Melody
var_name:            + CalculatedBlockGains
var_name:            + TunePower
power:               + MOCK_AFTER_CARD_DRAWN_POWER (newly retired placeholder)
```

No existing entity ID changed, and no token-layout or static-prior input
dimension moved. Migrated checkpoints retain all weights bit-identically:

- Ironclad: 115 frozen encoder tensors and 105 fresh trainable tensors.
- Silent: 66 frozen encoder tensors and 102 fresh trainable tensors.

The machine-readable report is
`reports/v0115/entity-compatibility.json`.

### Real-game and training smokes

- Synthetic tokenizer boundary: passed locally and in Linux CI.
- Cluster preflight: passed on an RTX A6000 with Python 3.11.18, PyTorch
  2.8.0+cu128, CUDA 12.8.
- Released-checkpoint surgery: passed on the real v0.115 host. Job `3809599`
  tokenized a real initial state, ran direct and imitation updates, and kept
  all 115 frozen tensors unchanged.
- Real rollout: job `3809736` played 20 legal Ironclad A10 decisions with the
  migrated released policy and ended at the configured decision cap.
- Ironclad PPO: job `3810123` collected 363 decisions, performed one update on
  259 samples, and saved a checkpoint. Job `3810195` resumed it, completed a
  second update, and retained all frozen tensors bit-identically.
- Silent PPO: job `3810271` collected 336 decisions, performed one update on
  275 samples, and retained all 66 frozen tensors bit-identically.

Every successful PPO smoke used one A6000, eight CPUs, 32 GB RAM, one game
environment, bounded 20-decision episodes, and a 20-minute Slurm ceiling. These
are engineering tests, not experiment results.

## Known failures and fixes

- Initial checkpoint job `3783363` stopped because licensed inputs had not yet
  been prepared. Expected result.
- The first v0.115 build exposed changed save-profile APIs; fixed in the fork.
- The first real-state smoke assumed the older synthetic frame generator; it
  was replaced with a state produced by real SpireHost.
- Job `3809599` then passed.
- First Ironclad PPO job `3810085` failed before collection because
  `removal-ratings.json` named the old vocabulary hash. All card references
  were validated and only the version metadata was updated.
- Job `3810123` then passed. Failed and successful reports are retained.
- Teacher PPO job `3829736` timed out without a checkpoint. Every reset was
  rejected with error code 3: the Python teacher requested training flag
  `HIDDEN`, but the host was launched without `--training-hidden`. The public
  host source also did not implement that flag or its draw-order trailer.
  Commit `meric233/spirenet@9a94650` adds the training-only trailer and an
  explicit command-line gate; ordinary hosts still reject flag `HIDDEN`.
- Real-host boundary smoke passed on 2026-12-31: the ordinary host refused the
  flag, while the teacher host emitted 37 parseable frames (25 with an
  ordered draw pile) satisfying every draw-order invariant. The machine
  report is `reports/training-hidden-smoke/result.json`.
- Teacher PPO job `3842726` got past host reset and collected one real
  episode, then the accelerated actor-inference wrapper rejected the new
  `private` argument. Fixed in `meric233/spirenet@39e61c7`.
- The audit also found that PPO's learner did not receive the per-decision
  private records. Fixed in `meric233/spirenet@a6f7d5c`: records now travel
  in each rollout segment, through the shared-memory segment codec, and into
  the learner's exact forward pass. `3842726` was canceled after the traceback
  and is retained as failure evidence.
- Job `3842761` passed the complete Ironclad teacher PPO smoke: 509
  decisions, 25 completed games, one update on 273 samples, exit code 0,
  and a 275 MB checkpoint. All 115 frozen tokenizer tensors are bit-identical
  in model and EMA weights; the fresh Transformer, action head, and all
  private-token encoder parameters changed. Its offline W&B run ID is
  `wxovj2dl` (entity `meric233`, project `drift-sts2`).
- A real Silent privilege probe with the same requested seed produced 173
  private records (relics plus prepared encounters), fitting the 192-token
  capacity exactly like Ironclad's probe. Report:
  `reports/privilege-probe/silent-DRIFTPROBE1.json`.
- Job `3842867` passed the complete Silent teacher PPO smoke: 336 decisions,
  16 completed games, one update on 260 samples, exit code 0, and a 280 MB
  checkpoint. All 66 frozen tokenizer tensors are bit-identical in model and
  EMA weights; the fresh Transformer, action head, and all private-token
  encoder parameters changed. Its offline W&B run ID is `judettza`.
- Teacher critic job `3843778` passed training: 353 decisions, 17 games, one
  update on 273 samples. Its saved checkpoint retained all 115 frozen tensors
  and all 31 new critic/private tensors were nonzero. The first verifier
  assumed every trainable tensor existed in the released checkpoint; fixed,
  then re-verified the saved checkpoint without rerunning training.
- Direct public-actor critic job `3843880` passed: 299 decisions, 15 games,
  one update on 259 samples, all 115 public tokenizer tensors unchanged, and
  all 31 critic-only/private tensors trained. This exercises the real public
  actor plus privileged critic path.
- First throughput pilot job `3843913` passed: 20 updates, 5,377 learned
  samples, 5,708 training decisions, and 138 completed games in 126 seconds
  on one A6000 with eight training environments. The update cap stopped it
  early. A partial stochastic privileged evaluation at version 12 completed
  three games through 114 decisions in 18.9 seconds; the untrained teacher
  had zero wins and mean floor 2.67. Result files are preserved under
  `reports/ppo-smoke/pilot-*`.
- Sustained throughput pilot job `3843956` passed the full ten-minute run:
  133 PPO updates, 35,780 learned samples, 36,096 training decisions, and
  853 completed training games in 606 seconds on one A6000 with eight
  training environments. This is 59.0 learned samples/s, 59.6 training
  decisions/s, 0.220 updates/s, and about 5,067 games/h. There were zero
  actor restarts, timeouts, errors, or bad frames. The checkpoint retained
  all 115 frozen tensors; all 31 new critic/private tensors were nonzero.
- Periodic stochastic privileged evaluation completed three eight-game
  rounds against versions 11, 45, and 87. Mean floors were 4.625, 4.25,
  and 4.625 respectively; wins were zero in all rounds. These are pipeline
  and variance observations from a short untrained run, not evidence of
  learning or regression. Evaluation took 39-42 seconds per eight-game round.
  The fourth round was interrupted by the intentional end-of-training stop.
- Sustained pilot W&B offline run ID: `mj7yvs0q`.

### Long teacher training

- The user revised the teacher budget from four hours to two hours per
  character before either long run completed. Four-hour jobs `3844275` and
  dependent `3844358` were canceled after three minutes; their run directories
  are preserved as partial evidence and are not training results.
- Ironclad privileged teacher: Slurm job `3844382`, two-hour budget (7,200
  seconds) with a 2.5-hour Slurm ceiling, one A6000, eight training
  environments. Run directory:
  `runs/drift-teacher-ironclad-v0115-2h`.
- Silent privileged teacher: Slurm job `3844383`, same two-hour budget,
  submitted with `afterok:3844382`. Run directory:
  `runs/drift-teacher-silent-v0115-2h`.
- Both jobs retain checkpoints every 30 seconds, evaluate on their fixed
  eight-seed A10 stochastic panel every two minutes, verify the final frozen
  tokenizer, and write an offline W&B run at exit.
- Both two-hour jobs completed successfully. Ironclad job `3844382`:
  1,550 updates, 418,188 learned samples, 418,931 decisions, 7,289 completed
  games, zero restarts/timeouts/errors, final offline W&B `vmduwj2l`.
  Silent job `3844383`: 2,177 updates, 588,022 learned samples, 595,249
  decisions, 8,674 completed games, zero restarts/timeouts/errors, final
  offline W&B `rm4zjdhu`.
- Both final checkpoints passed frozen-tokenizer and private/critic-tensor
  verification, and their offline W&B sync exits succeeded.
- The final eight-seed stochastic A10 evaluations were Ironclad version 1499:
  0/8 wins, mean floor 7.0; Silent version 2141: 0/8 wins, mean floor 7.25.
  This pipeline is operationally stable, but two hours from a fresh
  Transformer produced a weak teacher that is not ready for a claim about
  Direct versus privileged-teacher distillation.

### Throughput audit and finalized continuation allocation

- Public SpireNet documentation reports 25-32k samples/s for the 19M model
  on 4x RTX 5090 with roughly 180 CPU cores and 120-240 hosts. AlphaDefect's
  public project overview reports 6,000-10,000 decisions/s using a 4090
  learner, a 3090 collection GPU, and a few hundred CPU game processes.
- Our initial one-A6000 run used eight hosts and eight CPUs: Ironclad
  produced 58.0 samples/s and 773.8 updates/h; Silent produced 81.6
  samples/s. This is much slower than published systems because only one
  GPU is allowed, the host fleet is much smaller, and the private-token path
  deliberately uses generic (non-graphed, non-compiled) learner code.
- The account/QOS rejects two-GPU requests (`QOSMaxGRESPerUser`). No
  multi-GPU or parallel-account workaround is used.
- One-A6000 benchmarks with the completed Ironclad checkpoint:
  - eight hosts: 58 samples/s, 2.5-decision batches;
  - 32 hosts, 16 CPUs, 64 GB: about 82 samples/s and 134 decisions/s;
    peak memory 13.3 GB, average CPU 3.3 cores;
  - 60 hosts, 16 CPUs, 32 GB: about 86 samples/s but 210 decisions/s,
    with most extra decisions stale; RSS 17.5 GB and average CPU 4.9 cores.
  Thirty-two hosts is the best efficiency point: 60 hosts consumes roughly
  twice the resources for only ~5% more learned samples/s.
- Ironclad continuation job `3848926` resumes the existing two-hour
  checkpoint for four hours as `runs/drift-teacher-ironclad-v0115-cont4h`.
  Final allocation is one A6000, 32 hosts, 8 CPUs, and 24 GB RAM: enough for
  measured demand plus headroom, without reserving idle resources.
- Continuation job `3848926` was OOM-killed after 14m47s at 25.16 GB RSS,
  above its 24 GB allocation. It had reached version 1791 with zero rollout
  errors; the latest verified checkpoint was retained. Do not size this
  32-host workload below 32 GB.
- Continuation retry job `3853109` resumes that verified checkpoint for four
  hours with the same one-A6000/32-host/8-CPU allocation and 48 GB RAM.
- Continuation retry job `3853109` completed all four hours: 5,513 updates,
  1,487,265 learned samples, 1,818,469 decisions, 25,301 completed games,
  zero errors/restarts/timeouts, peak RSS 39.7 GB, and offline W&B
  `6xb0y6h9`. Checkpoint verification passed. Across 70 complete stochastic
  eight-game evaluations (560 games), the policy won zero games; mean floor
  ranged approximately 6.6-8.6. This is operationally reliable but far from
  useful teacher strength.
- The free-cycle QOS `vision-pulkitag-free-cycles` is attached to the account
  and permits multi-GPU jobs; the one-GPU cap applies only to
  `vision-pulkitag-urops`.
- Two-GPU benchmark job `3855880` ran on the two otherwise-idle RTX-3090s of
  `improbablex001` under free-cycle QOS. The first run with one-actor
  `max_staleness=4` discarded over half the samples; raising it to 16 cut
  discards to ~16%. The corrected five-minute run consumed 33,386 samples
  in 295 seconds (~113 samples/s) versus ~103 samples/s average on the
  four-hour one-A6000 run, a modest ~10% gain despite two GPUs. Raw
  decisions rose from ~126/s to ~203/s, showing the current generic
  private-token learner remains the limiting stage.
- Four-hour two-GPU continuation job `3856028` started from the verified
  one-GPU checkpoint with two RTX-3090s, two actors (64 hosts total),
  `max_staleness=32`, 8 CPUs, and 96 GB RAM under free-cycle QOS. Peak RSS
  in the five-minute benchmark was 26.7 GB, so 96 GB covers expected host
  growth for the longer run.
- The released v2.0 Ironclad 4M checkpoint (SHA-256
  `843acad...14fc17`) reports 79.5% greedy A10 over 3,000 games. It was
  metadata-migrated to v0.115 without changing EMA tensors.
- Randomly appended private tokens damaged the warm policy. Zero-valued tokens
  still changed attention normalization (KL 0.88). The final adapter pools
  privileged records, projects them through a zero-initialized trainable gate,
  and adds them to the Transformer conditioning vector. This is bit-identical
  to the public warm policy at initialization and previously verified exactly
  in unit tests.
- Warm 4M benchmark job `3859238` passed: two RTX-3090s, two actors/64 hosts,
  32 CPUs, 96 GB. In five minutes it collected 111,788 learned samples and
  completed 170 A0 games with 135 wins (79.4%), matching the released model.
  The first stochastic A10 evaluation was 4/8 wins, mean floor 48.5.
  Kickstart teacher KL was ~0.0017 with ~94% action agreement. No public
  weights were frozen in this warm-start variant.
- Ironclad warm-4M continuation job `3859493` uses the verified adapter
  checkpoint for twelve hours at the same two-GPU allocation. This variant is warm-started,
  not the earlier cold-start/frozen-tokenizer design; both final experiment
  arms must use the same warm-public initialization.
- Warm continuation job `3859493` failed after 51 minutes because the
  RTX-3090 node repeatedly killed game hosts with SIGSEGV/SIGABRT and the
  trainer then segfaulted. RSS was only 25.7 GB; the checkpoint verified and
  W&B offline run `g13wm4tj` synced.
- Before that node failure, the warm trajectory was strong: A0 training rose
  from the warm model's ~79.4% to 83.05% over the last 2,000-game window;
  the latest complete stochastic A10 evaluation reached 7/8 wins (87.5%,
  Wilson95 52.9-97.8%), mean floor 49.0, at version 5096. This is an early
  eight-game reading, not a final 1,000-game claim.
- Stable-A6000 continuation job `3860700` resumes the verified warm checkpoint
  for twelve hours with one GPU, 32 hosts, 32 CPUs, and 96 GB under
  free-cycle QOS. The preceding RTX-3090 node is excluded from further jobs.
- Live status at 2027-01-01 22:58 EST for stable-A6000 job `3860700`:
  4h08m into the current continuation, version 22,407, 5.85M learned
  samples, 6.29M decisions, zero new actor restarts/errors, RSS 19.8 GB.
  A0 training's last 2,000-game window reached 95.45% wins (overall 6,592 /
  7,005 = 94.1%). The stochastic A10 eight-game evaluations remain noisy
  (recent readings 25-75%, latest 4/8); a larger fixed-panel evaluation is
  required before claiming A10 improvement.
- Reauthentication commands are kept in the workspace at `REFRESH_SSH.txt`.

## Conservative teacher status and limits

The conservative teacher path is implemented and verified on real v0.115
games for both Ironclad and Silent. The public actor sees only public frames.
The teacher receives those same frames plus private records at reset and a
training-only ordered-draw trailer refreshed at every combat frame. The
private records contain the initial player/shared relic-queue front and back
windows and the prepared encounter/event lists for all three acts.

The relic and encounter packs are an initial-run snapshot, not a live dump of
the shrinking relic deques. This still represents the predetermined future
schedule, while the public relic bar exposes what has been acquired. If the
final experiment needs the literal remaining queue after every acquisition,
that requires a further live private-record trailer and is not claimed here.

The all-six-character release is out of scope for the first experiment.
Future fight card rewards, boss rewards, shop cards, potion-generated cards,
and transformations remain deliberately omitted. The route-first future
oracle remains deferred.

## Next work

- Choose and freeze the full teacher training budget from the measured
  single-A6000 throughput before launching the long teacher run.
- Train the Ironclad and Silent privileged teachers for that budget, retaining
  periodic stochastic evaluations and selecting checkpoints by a rule fixed
  before looking at the final comparison.
- Implement DAgger collection and student training against the frozen
  privileged teacher.
- Authenticate and sync the offline W&B runs when credentials are available.
- Freeze the full-pipeline teacher/student split, then run Direct versus DAgger
  under matched total budgets.
- Select final seeds, checkpoint selection rules, the evaluation-only card
  perturbation family, and statistical analysis.
