#!/bin/bash
#SBATCH --job-name=drift-sts2-checkpoint
#SBATCH --partition=vision-pulkitag-a6000
#SBATCH --account=vision-pulkitag-urops
#SBATCH --qos=vision-pulkitag-urops
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --output=reports/checkpoint-smoke/job-%j.txt

set -uo pipefail
ROOT="${DRIFT_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT" || exit 1

export DOTNET_ROOT=/data/scratch/meric/dotnet
export DOTNET_CLI_HOME=/data/scratch/meric/.dotnet-home
export NUGET_PACKAGES=/data/scratch/meric/.nuget-packages
export TMPDIR=/data/scratch/meric/tmp
export DOTNET_CLI_TELEMETRY_OPTOUT=1
export PATH="$DOTNET_ROOT:$PATH"

if [[ -n "${DRIFT_PYTHON:-}" ]]; then
  PYTHON="$DRIFT_PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
else
  PYTHON="$(command -v python3 || true)"
fi

checkpoint="${DRIFT_CHECKPOINT:-checkpoints/v0115/IRONCLAD-S49-v41954-ema.pt}"
vocab="${DRIFT_VOCAB:-third_party/spirenet/host/vocab/vocab.json}"
catalog="${DRIFT_CATALOG:-third_party/spirenet/host/vocab/catalog.json}"
localization="${DRIFT_LOCALIZATION:-third_party/spirenet/host/game/fair-localization-eng.json}"

echo "DRIFT-STS2 v0.115 released-checkpoint smoke"
date --iso-8601=seconds
echo "job_id=${SLURM_JOB_ID:-unset}"
echo "hostname=$(hostname)"
echo "repository=$ROOT"
echo "git_commit=$(git rev-parse HEAD 2>/dev/null || echo unavailable)"
echo "python=$PYTHON"
echo "checkpoint=$checkpoint"
echo "vocab=$vocab"
echo "catalog=$catalog"
echo "localization=$localization"

missing=0
for path in "$PYTHON" "$checkpoint" "$vocab" "$catalog" "$localization"; do
  if [[ ! -e "$path" ]]; then
    echo "MISSING: $path"
    missing=1
  fi
done
if [[ $missing -ne 0 ]]; then
  echo
  echo "Run scripts/prepare_v0115_assets.sh on the licensed inputs first; see docs/cluster-relay.md."
  echo "CHECKPOINT_SMOKE_STATUS=BLOCKED_MISSING_INPUT"
  exit 3
fi

"$PYTHON" scripts/smoke_released_checkpoint.py \
  --checkpoint "$checkpoint" \
  --vocab "$vocab" \
  --catalog "$catalog" \
  --localization "$localization" \
  --manifest "artifacts/checkpoint-smoke/manifest-${SLURM_JOB_ID:-local}.json" \
  --device cuda
rc=$?
if [[ $rc -eq 0 ]]; then
  echo "CHECKPOINT_SMOKE_STATUS=PASS"
else
  echo "CHECKPOINT_SMOKE_STATUS=FAIL"
fi
exit "$rc"
