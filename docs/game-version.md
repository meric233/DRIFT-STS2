# Game-version target

The experiment targets Slay the Spire 2 v0.115.0. SpireNet v2.1's public host is
pinned to v0.114.0 and cannot be treated as a v0.115.0 environment merely
because Ironclad and Silent cards had few visible number changes.

Public evidence about the v0.115.0 adaptation:

- SpireAdvisor v1.9.0 reports v0.115.0 support for existing SpireNet weights,
  with updated observation encoders for melody commands, ConductorsBaton,
  YahPower, immediate damage previews, and AoE preview timing.
- AlphaDefect's `game-v0.115.0` supplement supplies a headless v0.115.0 host
  for AlphaDefect, but it uses AlphaDefect's observation/model interface and
  is not a drop-in SpireNet trainer.
- The AlphaDefect supplement reports an appended vocabulary key and refreshed
  catalog features. It also reports changes to Fool mechanics and preview
  behavior. These are compatibility work even if no Ironclad or Silent card
  number changed.

## Consequence for the experiment

The existing v0.114.0 checkpoint-surgery code remains a tested engineering
baseline. It is not evidence that the final experiment runs on v0.115.0.

The v0.115.0 target needs a dedicated SpireNet host and observation port. At
minimum it must:

1. build against a licensed v0.115.0 game installation;
2. export the v0.115.0 catalog using the released vocabulary plus any
   append-only v0.115.0 entries;
3. apply the public-observation and mechanic API changes reported by the
   maintained v0.115.0 implementations;
4. pass game-host self-checks and leakage tests before model training;
5. establish how the frozen v0.114.0-trained tokenizer handles any appended
   identity or catalog features without silently reinterpreting rows; and
6. rerun the frozen-tokenizer smoke with the final model and game versions.

The port is separate from the direct-RL versus privileged-teacher comparison.
Every arm in the main experiment must use the same v0.115.0 host, catalog,
vocabulary compatibility mapping, and frozen encoder.

No game files are distributed by this repository.
