# v0.115.0 host port and asset preparation

The experiment target is Slay the Spire 2 v0.115.0, release commit
`5b7e59a8`. The licensed Windows installation is kept outside Git at:

```text
/data/scratch/meric/sts2-v115/Slay the Spire 2
```

The exact target has these hashes:

```text
sts2.dll
395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0

SlayTheSpire2.pck
ece1c4fc499c23d9cec69daa54d91be70392bdb3508aaebdb4585e1a8b2d6b8c
```

The install contains a `YunaNecrobinderSkin` mod folder. The preparation script
copies only the explicit upstream assembly allowlist, `release_info.json`, and
the English localization bundle assembled from the pack. It does not copy or
load a mods directory. It also asserts that no Yuna skin file reached the
prepared runtime directory.

## Fetch the port

Run on the Slurm login host:

```bash
cd /data/scratch/meric/DRIFT-STS2
git pull --ff-only
git submodule sync --recursive
git submodule update --init --recursive
git -C third_party/spirenet rev-parse --short HEAD
```

The last command must print `4f907c8` or the newer commit recorded by the
parent repository.

## Generate and verify licensed inputs

The repository overlay Python is the default. `.NET 9` must be on `PATH`.

```bash
export DRIFT_PYTHON="$PWD/.venv/bin/python"
export DRIFT_REPO="$PWD"

./scripts/prepare_v0115_assets.sh \
  "/data/scratch/meric/sts2-v115/Slay the Spire 2"
```

This command performs these steps and stops at the first failure:

1. verifies the pack, `sts2.dll`, release version, and release commit;
2. creates `third_party/spirenet/host/game/` from the explicit allowlist;
3. creates `host/publicized/sts2.dll` for compilation only;
4. builds the v0.115 SpireHost;
5. exports the v0.115 vocabulary and catalog from the real game code;
6. verifies the exact append-only vocabulary difference and that no existing
   entity ID or token-layout region changed;
7. migrates the Ironclad and Silent v2.1 checkpoints to the v0.115
   vocabulary/catalog metadata without changing any EMA tensor;
8. writes `reports/v0115/entity-compatibility.json`.

The command ends with:

```text
V0115_ASSET_PREPARATION_STATUS=PASS
```

Generated game files, the catalog, build outputs, and migrated checkpoints are
ignored and remain on scratch. Commit only the small compatibility report:

```bash
git add reports/v0115/entity-compatibility.json
git commit -m "Record v0.115 entity compatibility verification"
git push
```

The asset-preparation script refuses to overwrite an existing generated export
or migrated checkpoint. If a partial build must be retried, inspect the named
generated path and remove it manually; never remove source files or licensed
inputs through the script.

## Rerun checkpoint surgery on the GPU

Check the A6000 nodes before submitting:

```bash
sinfo -p vision-pulkitag-a6000
sbatch slurm/checkpoint-smoke.sbatch
```

The job uses `checkpoints/v0115/IRONCLAD-S49-v41954-ema.pt` by default. It
loads the migrated checkpoint and real v0.115 catalog, rebuilds the model,
freezes its pre-Transformer encoder, performs direct and imitation updates on
fresh Transformers, and verifies every frozen digest.

On success its report ends with:

```text
CHECKPOINT_SMOKE_STATUS=PASS
```

Commit and push `reports/checkpoint-smoke/job-<job-id>.txt`.

## Verified entity compatibility

The real v0.115 exporter produced vocabulary version 6:

```text
vocab hash:   0x9237BD85
catalog hash: 0xC3168E62
```

The append-only difference from the released v0.114.0 vocabulary is:

```text
enum:StaticHoverTip: + Melody
var_name:            + CalculatedBlockGains
var_name:            + TunePower
power:               + MOCK_AFTER_CARD_DRAWN_POWER (newly retired placeholder)
```

No existing entity ID changed and no token-layout or static-prior input
dimension moved. The migrated Ironclad and Silent checkpoints retain all 220
and 168 EMA tensors bit-identically, respectively. The machine-readable record
is `reports/v0115/entity-compatibility.json`.

## Compatibility claim

The port applies the public v0.115 observation API changes needed by the
SpireNet host: immediate damage previews, AoE preview targeting, melody state,
ConductorsBaton state, and WahBlast melody queries.

The primary experiment uses Ironclad and Silent. Full v0.115 semantic
equivalence for every Fool-specific Calc6 behavior is not claimed by this
port.
