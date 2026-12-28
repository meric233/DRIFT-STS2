#!/bin/bash
#SBATCH --job-name=drift-sts2-preflight
#SBATCH --partition=vision-pulkitag-a6000
#SBATCH --account=vision-pulkitag-urops
#SBATCH --qos=vision-pulkitag-urops
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=reports/preflight/job-%j.txt

set -uo pipefail

ROOT="${DRIFT_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT" || exit 1

if [[ -n "${DRIFT_PYTHON:-}" ]]; then
  PYTHON="$DRIFT_PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
else
  PYTHON="$(command -v python3 || true)"
fi

status=0
run_step() {
  local label="$1"
  shift
  echo
  echo "===== $label ====="
  "$@"
  local rc=$?
  echo "exit_code=$rc"
  if [[ $rc -ne 0 ]]; then
    status=1
  fi
  return 0
}

echo "DRIFT-STS2 Slurm preflight"
date --iso-8601=seconds
echo "job_id=${SLURM_JOB_ID:-unset}"
echo "hostname=$(hostname)"
echo "repository=$ROOT"
echo "python=$PYTHON"
echo "git_commit=$(git rev-parse HEAD 2>/dev/null || echo unavailable)"
echo "slurm_partition=${SLURM_JOB_PARTITION:-unset}"
echo "slurm_account=${SLURM_JOB_ACCOUNT:-unset}"
echo "slurm_qos=${SLURM_JOB_QOS:-unset}"

if [[ -z "$PYTHON" || ! -x "$PYTHON" ]]; then
  echo "No executable Python found. Set DRIFT_PYTHON to the absolute path of the project environment."
  exit 2
fi

run_step "Python, PyTorch, and CUDA" "$PYTHON" -c '
import sys, torch
print("python", sys.version.replace("\n", " "))
print("torch", torch.__version__)
print("torch_cuda", torch.version.cuda)
print("cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
    print("gpu_memory_GiB", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2))
if tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) < (2, 7):
    raise SystemExit("PyTorch >= 2.7 is required")
'
run_step "nvidia-smi" nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
run_step "Tokenizer-boundary unit tests" "$PYTHON" -m pytest
run_step "Synthetic SpireNet smoke" "$PYTHON" scripts/smoke_tokenizer_boundary.py

mkdir -p artifacts/preflight
for spec in \
  "IRONCLAD-S49-v41954-ema.pt|IRONCLAD-S49-v41954-ema.json|IRONCLAD|7834cb9f99c75aaee9eb7b919f4fcf1b2ed443b529907e9d014df23ee33fc686" \
  "SILENT-S35v3-v133333-ema.pt|SILENT-S35v3-v133333-ema.json|SILENT|b3b7951fce2e4c98fad5dbe3165e62cd116ed1bb883838f62853fc3ed594c3dc"
do
  IFS='|' read -r checkpoint manifest character expected_sha <<< "$spec"
  if [[ -f "checkpoints/$checkpoint" ]]; then
    output="artifacts/preflight/$manifest"
    run_step "Released $character checkpoint audit" \
      "$PYTHON" scripts/build_checkpoint_manifest.py "checkpoints/$checkpoint" \
      --output "$output" --character "$character" --release v2.1 --game-build v0.114.0 \
      --spirenet-commit 192d5c650e8156481db515c67fc5fa182e6c7a13 \
      --expected-sha256 "$expected_sha"
    run_step "Compare $character manifest with repository" cmp "manifests/$manifest" "$output"
  else
    echo
    echo "Skipping released $character checkpoint audit: checkpoints/$checkpoint is absent"
  fi
done

echo
echo "PREFLIGHT_STATUS=$([[ $status -eq 0 ]] && echo PASS || echo FAIL)"
exit "$status"
