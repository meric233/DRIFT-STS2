#!/bin/bash
#SBATCH --job-name=drift-sts2-silent-ppo
#SBATCH --partition=vision-pulkitag-a6000
#SBATCH --account=vision-pulkitag-urops
#SBATCH --qos=vision-pulkitag-urops
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=reports/ppo-smoke/silent-%j.txt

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
source_checkpoint="$ROOT/checkpoints/v0115/SILENT-S35v3-v133333-ema.pt"
run_dir="$ROOT/runs/drift-smoke-silent-ppo-v0115"

echo "DRIFT-STS2 v0.115 Silent PPO smoke"
date --iso-8601=seconds
echo "job_id=${SLURM_JOB_ID:-unset}"
echo "hostname=$(hostname)"
echo "repository=$ROOT"
echo "git_commit=$(git rev-parse HEAD 2>/dev/null || echo unavailable)"
echo "source_checkpoint=$source_checkpoint"
echo "run_dir=$run_dir"

cd "$ROOT/third_party/spirenet/py" || exit 1
"$PYTHON" -B -m spire.train \
  --config "$ROOT/configs/smoke-silent-ppo-v0115.json"
rc=$?
echo "trainer_exit_code=$rc"

status=0
if [[ $rc -ne 0 ]]; then
  status=1
fi

latest="$run_dir/ckpt/latest.pt"
if [[ -f "$latest" ]]; then
  "$PYTHON" "$ROOT/scripts/verify_frozen_training_checkpoint.py" \
    --source "$source_checkpoint" --trained "$latest"
  verify_rc=$?
  echo "verification_exit_code=$verify_rc"
  if [[ $verify_rc -ne 0 ]]; then
    status=1
  fi
else
  echo "missing PPO checkpoint: $latest"
  status=1
fi

if [[ $status -eq 0 ]]; then
  echo "SILENT_PPO_SMOKE_STATUS=PASS"
else
  echo "SILENT_PPO_SMOKE_STATUS=FAIL"
fi
exit "$status"
