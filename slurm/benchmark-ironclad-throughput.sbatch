#!/bin/bash
#SBATCH --job-name=drift-ic-throughput60
#SBATCH --partition=vision-pulkitag-a6000
#SBATCH --account=vision-pulkitag-urops
#SBATCH --qos=vision-pulkitag-urops
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=reports/ppo-smoke/ironclad-throughput60-%j.txt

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
echo "DRIFT-STS2 Ironclad 60-host continuation benchmark"
date --iso-8601=seconds
echo "job_id=${SLURM_JOB_ID:-unset}"
echo "hostname=$(hostname)"
echo "git_commit=$(git rev-parse HEAD 2>/dev/null || echo unavailable)"
cd "$ROOT/third_party/spirenet/py" || exit 1
"$PYTHON" -B -m spire.train \
  --config "$ROOT/configs/teacher-ironclad-2h-v0115.json" \
  --resume --duration 300 --max-updates 5000
rc=$?
echo "trainer_exit_code=$rc"
if [[ $rc -eq 0 ]]; then echo "IRONCLAD_THROUGHPUT_BENCHMARK_STATUS=PASS"; else echo "IRONCLAD_THROUGHPUT_BENCHMARK_STATUS=FAIL"; fi
exit "$rc"
