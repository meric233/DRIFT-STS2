# Slurm relay workflow

This project uses the Improbable AI Lab CSAIL cluster. It does not use MIT
ORCD.

The local assistant develops and verifies code in Git. The student pulls that
code on the cluster, submits Slurm jobs, and commits small reports back to Git.
Model weights and full logs remain outside ordinary Git history.

## One-time cluster checkout

Choose a directory on `/data/scratch`; the exact project directory is flexible.
Then fetch the pinned source and public checkpoints:

```bash
git clone --recurse-submodules https://github.com/meric233/DRIFT-STS2.git
cd DRIFT-STS2
./scripts/fetch_weights.sh
```

The fetch script downloads only the two public SpireNet v2.1 checkpoints and
verifies their SHA-256 values. It does not download or redistribute STS2.

## Submit the first preflight

Run from the repository root on the Slurm login host. Set `DRIFT_PYTHON` to the
absolute Python executable in a Linux environment containing PyTorch 2.7 or
newer. For example, if using the existing lab environment:

```bash
export DRIFT_PYTHON=/data/scratch/meric/conda_envs/dinov3-mdpo/bin/python
sbatch --export=ALL,DRIFT_REPO="$PWD",DRIFT_PYTHON="$DRIFT_PYTHON" \
  slurm/preflight.sbatch
```

The script requests the previously verified account, partition, and QOS from
`lab-commands.md`, one GPU, eight CPUs, 32 GB RAM, and 20 minutes. Slurm command
line options can override these if current grants differ.

The job does not start a game rollout yet. It reports:

- Slurm allocation and GPU identity;
- Python, PyTorch, and CUDA versions;
- tokenizer-boundary unit tests on the real pinned SpireNet code;
- the synthetic SpireNet smoke;
- checksum and manifest checks for any downloaded v2.1 checkpoints.

On success, the report ends with:

```text
PREFLIGHT_STATUS=PASS
```

It is written under `reports/preflight/job-<job-id>.txt`. Commit and push that
small report after checking that it contains no credentials.

## What comes after preflight

The next repository change will add the released-checkpoint construction
smoke. It needs the matching licensed game-derived catalog and localization
tables, which are not contained in the public checkpoint. Keep those on shared
scratch. Do not commit them.
