#!/bin/bash
#SBATCH --job-name=drift-ic-warm4m-bench
#SBATCH --partition=vision-pulkitag-rtx3090
#SBATCH --account=vision-pulkitag-urops
#SBATCH --qos=vision-pulkitag-free-cycles
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=reports/ppo-smoke/ironclad-4m-warm-bench-%j.txt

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
echo "DRIFT-STS2 Ironclad 4M warm-start two-GPU A0 benchmark"
date --iso-8601=seconds
echo "job_id=${SLURM_JOB_ID:-unset}"
echo "hostname=$(hostname)"
echo "git_commit=$(git rev-parse HEAD 2>/dev/null || echo unavailable)"
cd "$ROOT/third_party/spirenet/py" || exit 1
"$PYTHON" -B -m spire.train --config "$ROOT/configs/teacher-ironclad-2h-v0115.json" --duration 300
rc=$?
echo "trainer_exit_code=$rc"
if [[ $rc -eq 0 ]]; then echo "IRONCLAD_4M_WARM_BENCH_STATUS=PASS"; else echo "IRONCLAD_4M_WARM_BENCH_STATUS=FAIL"; fi
exit "$rc"
