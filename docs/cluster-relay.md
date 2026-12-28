# Slurm relay workflow

This project uses the Improbable AI Lab CSAIL cluster. It does not use MIT
ORCD.

The local assistant develops and verifies code in Git. The student pulls that
code on the cluster, submits Slurm jobs, and commits small reports back to Git.
Model weights, full logs, virtual environments, and game-derived files remain
outside ordinary Git history.

## Verified cluster facts

These facts were verified on 2026-12-28 and are the defaults for DRIFT-STS2:

- The student runs cluster commands on `slurm-login` and pastes output or
  pushes a small report. The assistant does not request an authenticated SSH
  session or credentials.
- Login is `ssh xing33@slurm-login.csail.mit.edu`. There is no `slurm-login`
  alias on the student's Mac. If the main login name refuses connections,
  `slurm-login-0.csail.mit.edu` worked on 2026-12-28.
- The checkout is `/data/scratch/meric/DRIFT-STS2`. Scratch is purged after
  roughly one month, so reports needed by the project must be committed and
  pushed the same day.
- Use `/data/scratch/meric/DRIFT-STS2/.venv/bin/python`: Python 3.11.18,
  PyTorch 2.8.0+cu128, CUDA 12.8, pytest 9.2.0. It overlays the lab's mdpo
  site-packages via a `.pth` file.
- Never use `/data/scratch/meric/conda_envs/dinov3-mdpo/bin/python`; it is
  broken at startup.
- Do not modify `/data/pulkitag/users/jmarangola/meric/mdpo/.venv`.
- Set environment variables in the submitting shell and invoke `sbatch`
  plainly. This Slurm configuration rejects `sbatch --export=ALL,...`.
- Default to partition `vision-pulkitag-a6000`, account
  `vision-pulkitag-urops`, and QOS `vision-pulkitag-urops`. Check `sinfo`
  before each submission.
- Partition `vision-pulkitag-l40s` has one node, `agrawal-l40s-1`, which was
  down/not responding from 2026-12-21 at the time these facts were recorded.
  Jobs must not hardcode it.
- Every long-running job requires a short smoke test on the same submission
  path first.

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

Run from the repository root on the Slurm login host. The sbatch scripts use
the repository overlay environment by default. No export flag is needed:

```bash
sinfo -p vision-pulkitag-a6000
sbatch slurm/preflight.sbatch
```

The script requests the verified A6000 partition, account, and QOS, one GPU,
eight CPUs, 32 GB RAM, and 20 minutes. Slurm command-line options can override
these if current grants differ.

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

Cluster job `3768858` passed the preflight on an RTX A6000 48 GB with PyTorch
2.8.0+cu128. Its report is
`reports/preflight/job-3768858.txt`.

The next job is:

```bash
sinfo -p vision-pulkitag-a6000
sbatch slurm/checkpoint-smoke.sbatch
```

It constructs the released Ironclad model, installs its audited tokenizer in
fresh Transformer networks, performs one direct update and one imitation
update, and verifies that no frozen tensor changed.

This model-construction smoke still does not start the game. It does require
three v0.114.0 inputs generated from a licensed game installation:

- `third_party/spirenet/host/vocab/catalog.json`;
- `third_party/spirenet/host/game/fair-localization-eng.json`;
- the installed .NET 9 runtime used by the SpireNet host build.

The catalog is created by SpireHost's `--export-vocab` command, and the
localization table is created by `prepare_game_dir.py`; see the upstream
[build instructions](https://github.com/YuuLuo/spirenet#1-3-build-the-host-from-your-game).
They are not part of the checkpoint or this repository. Keep them on shared
scratch and point to them with `DRIFT_CATALOG` and `DRIFT_LOCALIZATION` if they
are outside the default locations.

If the inputs are absent, the job exits with
`CHECKPOINT_SMOKE_STATUS=BLOCKED_MISSING_INPUT` and lists the missing files. Do
not commit the catalog, localization tables, or game assemblies.
