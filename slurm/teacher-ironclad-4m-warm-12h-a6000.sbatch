#!/bin/bash
#SBATCH --job-name=drift-ic-warm4m-a6000
#SBATCH --partition=vision-pulkitag-a6000
#SBATCH --account=vision-pulkitag-urops
#SBATCH --qos=vision-pulkitag-free-cycles
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=13:00:00
#SBATCH --output=reports/ppo-smoke/ironclad-4m-warm-12h-a6000-%j.txt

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
run_dir="$ROOT/runs/drift-teacher-ironclad-4m-warm-v0115-r5"
echo "DRIFT-STS2 v0.115 Ironclad warm-4M A0 teacher, 12h stable-A6000 continuation"
date --iso-8601=seconds
echo "job_id=${SLURM_JOB_ID:-unset}"
echo "hostname=$(hostname)"
echo "git_commit=$(git rev-parse HEAD 2>/dev/null || echo unavailable)"
cd "$ROOT/third_party/spirenet/py" || exit 1
"$PYTHON" -B -m spire.train --config "$ROOT/configs/teacher-ironclad-2h-v0115.json" --resume
rc=$?
echo "trainer_exit_code=$rc"
status=0
if [[ $rc -ne 0 ]]; then status=1; fi
latest="$run_dir/ckpt/latest.pt"
if [[ -f "$latest" ]]; then
  "$PYTHON" "$ROOT/scripts/verify_warm_training_checkpoint.py" --trained "$latest"
  verify_rc=$?
  echo "verification_exit_code=$verify_rc"
  if [[ $verify_rc -ne 0 ]]; then status=1; fi
else
  echo "missing final teacher checkpoint: $latest"
  status=1
fi
"$PYTHON" "$ROOT/scripts/sync_spirenet_run_wandb.py" --entity meric233 --project drift-sts2 --mode offline "$run_dir"
wandb_rc=$?
echo "wandb_offline_sync_exit_code=$wandb_rc"
if [[ $wandb_rc -ne 0 ]]; then status=1; fi
if [[ $status -eq 0 ]]; then echo "IRONCLAD_WARM4M_A6000_12H_STATUS=PASS"; else echo "IRONCLAD_WARM4M_A6000_12H_STATUS=FAIL"; fi
exit "$status"
