#!/bin/bash
#SBATCH --job-name=drift-sts2-rollout
#SBATCH --partition=vision-pulkitag-a6000
#SBATCH --account=vision-pulkitag-urops
#SBATCH --qos=vision-pulkitag-urops
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=reports/rollout-smoke/job-%j.txt

set -uo pipefail
ROOT="${DRIFT_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT" || exit 1

export DOTNET_ROOT=/data/scratch/meric/dotnet
export DOTNET_CLI_HOME=/data/scratch/meric/.dotnet-home
export NUGET_PACKAGES=/data/scratch/meric/.nuget-packages
export TMPDIR=/data/scratch/meric/tmp
export DOTNET_CLI_TELEMETRY_OPTOUT=1
export PATH="$DOTNET_ROOT:$PATH"

PYTHON="${DRIFT_PYTHON:-$ROOT/.venv/bin/python}"
checkpoint="${DRIFT_CHECKPOINT:-checkpoints/v0115/IRONCLAD-S49-v41954-ema.pt}"
vocab="${DRIFT_VOCAB:-third_party/spirenet/host/vocab/vocab.json}"
catalog="${DRIFT_CATALOG:-third_party/spirenet/host/vocab/catalog.json}"
localization="${DRIFT_LOCALIZATION:-third_party/spirenet/host/game/fair-localization-eng.json}"

echo "DRIFT-STS2 v0.115 Ironclad rollout smoke"
date --iso-8601=seconds
echo "job_id=${SLURM_JOB_ID:-unset}"
echo "hostname=$(hostname)"
echo "repository=$ROOT"
echo "git_commit=$(git rev-parse HEAD 2>/dev/null || echo unavailable)"
echo "checkpoint=$checkpoint"

mkdir -p artifacts/rollout-smoke
"$PYTHON" scripts/smoke_rollout.py \
  --checkpoint "$checkpoint" \
  --vocab "$vocab" \
  --catalog "$catalog" \
  --localization "$localization" \
  --log-dir "artifacts/rollout-smoke/${SLURM_JOB_ID:-local}" \
  --device cuda
rc=$?
if [[ $rc -eq 0 ]]; then
  echo "ROLLOUT_SMOKE_STATUS=PASS"
else
  echo "ROLLOUT_SMOKE_STATUS=FAIL"
fi
exit "$rc"
