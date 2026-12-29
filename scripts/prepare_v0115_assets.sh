#!/usr/bin/env bash
# Build the v0.115 SpireNet host and derive licensed runtime inputs on scratch.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UPSTREAM="$ROOT/third_party/spirenet"
PYTHON="${DRIFT_PYTHON:-$ROOT/.venv/bin/python}"
INSTALL="${1:-/data/scratch/meric/sts2-v115/Slay the Spire 2}"
EXPECTED_DLL="395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0"
EXPECTED_PCK="ece1c4fc499c23d9cec69daa54d91be70392bdb3508aaebdb4585e1a8b2d6b8c"

[[ -x "$PYTHON" ]] || { echo "missing Python: $PYTHON" >&2; exit 2; }
[[ -d "$INSTALL" ]] || { echo "missing licensed install: $INSTALL" >&2; exit 2; }
command -v dotnet >/dev/null || { echo "missing .NET 9 SDK (dotnet)" >&2; exit 2; }

echo "Repository: $ROOT"
echo "Game install (read only): $INSTALL"
echo "Python: $PYTHON"
echo "dotnet: $(dotnet --version)"

if [[ ! -f "$UPSTREAM/host/game/fair-localization-eng.json" ]]; then
  if [[ -e "$UPSTREAM/host/game" ]] && [[ -n "$(ls -A "$UPSTREAM/host/game" 2>/dev/null || true)" ]]; then
    echo "host/game exists but is incomplete; remove that generated directory before rerunning" >&2
    exit 2
  fi
  "$PYTHON" "$UPSTREAM/host/tools/prepare_game_dir.py" "$INSTALL"
else
  echo "Reusing completed host/game"
fi

"$PYTHON" - "$UPSTREAM/host/game" "$EXPECTED_DLL" <<'PY'
import hashlib, json, pathlib, sys
game = pathlib.Path(sys.argv[1])
expected = sys.argv[2]
actual = hashlib.sha256((game / "sts2.dll").read_bytes()).hexdigest()
info = json.loads((game / "release_info.json").read_text())
assert actual == expected, (actual, expected)
assert info["version"] == "v0.115.0" and info["commit"] == "5b7e59a8", info
assert (game / "fair-localization-eng.json").is_file()
assert not (game / "mods").exists()
assert not any("YunaNecrobinderSkin" in p.name for p in game.rglob("*"))
print("Verified prepared v0.115.0 inputs; no mod directory or skin was copied")
PY

if [[ -f "$UPSTREAM/host/publicized/sts2.dll" ]]; then
  echo "Reusing generated host/publicized/sts2.dll"
else
  bash "$UPSTREAM/host/make-publicized.sh"
fi
dotnet build "$UPSTREAM/host/SpireHost/SpireHost.csproj" -c Release \
  -nodeReuse:false -p:UseSharedCompilation=false

EXPORT="$ROOT/artifacts/v0115/vocab-export"
mkdir -p "$ROOT/artifacts/v0115" "$ROOT/reports/v0115" "$ROOT/checkpoints/v0115"
HOST_BIN="$UPSTREAM/host/out/bin/SpireHost/release/SpireHost"
if [[ -f "$EXPORT/vocab.json" && -f "$EXPORT/catalog.json" ]]; then
  echo "Reusing completed generated vocabulary export at $EXPORT"
else
  if [[ -e "$EXPORT" ]]; then
    echo "$EXPORT exists but is incomplete; refusing to overwrite it" >&2
    exit 2
  fi
  "$HOST_BIN" --export-vocab "$EXPORT" --merge "$UPSTREAM/host/vocab/vocab.json" \
    | tee "$ROOT/artifacts/v0115/vocab-export.txt"
fi

cp "$EXPORT/vocab.json" "$UPSTREAM/host/vocab/vocab.json"
cp "$EXPORT/catalog.json" "$UPSTREAM/host/vocab/catalog.json"
dotnet build "$UPSTREAM/host/SpireHost/SpireHost.csproj" -c Release \
  -nodeReuse:false -p:UseSharedCompilation=false

OLD_VOCAB="$ROOT/artifacts/v0115/vocab-v0114.json"
git -C "$UPSTREAM" show \
  192d5c650e8156481db515c67fc5fa182e6c7a13:host/vocab/vocab.json > "$OLD_VOCAB"

export SPIREHOST_GAME_DIR="$UPSTREAM/host/game"
for spec in \
  "IRONCLAD-S49-v41954-ema.pt" \
  "SILENT-S35v3-v133333-ema.pt"
do
  source_checkpoint="$ROOT/checkpoints/$spec"
  migrated_checkpoint="$ROOT/checkpoints/v0115/$spec"
  [[ -f "$source_checkpoint" ]] || { echo "missing checkpoint: $source_checkpoint" >&2; exit 2; }
  if [[ -f "$migrated_checkpoint" ]]; then
    echo "Reusing existing migrated checkpoint: $migrated_checkpoint"
  else
    "$PYTHON" -B "$UPSTREAM/py/scripts/migrate_vocab.py" \
      --in "$source_checkpoint" \
      --out "$migrated_checkpoint" \
      --old-vocab "$OLD_VOCAB" \
      --new-vocab "$UPSTREAM/host/vocab/vocab.json" \
      --new-catalog "$UPSTREAM/host/vocab/catalog.json"
  fi
done

"$PYTHON" "$ROOT/scripts/verify_v0115_entity_compatibility.py" \
  --old-vocab "$OLD_VOCAB" \
  --new-vocab "$UPSTREAM/host/vocab/vocab.json" \
  --new-catalog "$UPSTREAM/host/vocab/catalog.json" \
  --checkpoint-pair "$ROOT/checkpoints/IRONCLAD-S49-v41954-ema.pt=$ROOT/checkpoints/v0115/IRONCLAD-S49-v41954-ema.pt" \
  --checkpoint-pair "$ROOT/checkpoints/SILENT-S35v3-v133333-ema.pt=$ROOT/checkpoints/v0115/SILENT-S35v3-v133333-ema.pt" \
  --output "$ROOT/reports/v0115/entity-compatibility.json"

echo "V0115_ASSET_PREPARATION_STATUS=PASS"
