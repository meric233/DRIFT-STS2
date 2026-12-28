# Improbable lab Slurm safety rules

Slurm is a shared lab resource. DRIFT-STS2 uses it conservatively and treats
other users' jobs, files, allocations, and environments as read-only.

## Access

- The assistant connects only through the dedicated
  `~/.ssh/id_ed25519_drift_slurm` key and the `drift-slurm` alias.
- The private key stays on the student's Mac. Only its public key is installed
  on the login host.
- Removing the corresponding line from `~/.ssh/authorized_keys` revokes the
  assistant's access.

## Before a job

- Check `sinfo` for the requested partition and `squeue -u xing33` for existing
  work before every submission.
- Prefer an Improbable lab partition. Default to `vision-pulkitag-a6000` while
  the L40S node is unhealthy.
- Use the project account and QOS already verified for this work.
- Run a short smoke test through the same submission path before a long job.
- Set a finite wall time, modest CPU and memory requests, and only the GPUs
  needed for the test.
- Submit one bounded job at a time unless a larger experiment has explicit
  approval.

## While running

- Inspect only job IDs and output paths belonging to DRIFT-STS2.
- Read job state and accounting before taking any corrective action.
- Cancel a job only after confirming its ID, owner, and project purpose.
- Never use broad cancellation, deletion, cleanup, or chmod/chown commands.
- Do not modify shared environments, other users' scratch directories, or the
  lab's existing mdpo environment.

## Files and storage

- Project inputs and outputs live under `/data/scratch/meric/DRIFT-STS2` or the
  agreed licensed-input directory under `/data/scratch/meric/sts2-v115`.
- Scratch may be purged after roughly one month. Small reports needed by the
  project must be committed and pushed the same day.
- Licensed game files, checkpoints, full logs, build outputs, and virtual
  environments stay out of Git.
- Do not delete an existing file or directory merely to make a preparation
  script idempotent. Stop, inspect ownership and contents, and ask the user.
- Prefer new uniquely named output paths over overwriting previous results.

## Login-node restraint

- Use login nodes for Git, lightweight inspection, and Slurm submission.
- Do not launch model training, game rollouts, parameter sweeps, or other
  sustained compute on a login node.
- The v0.115 C# build and one-time catalog export are setup operations. If the
  lab guidance requires builds on an allocated node, submit a short
  CPU-appropriate job rather than moving them to a GPU allocation by default.
