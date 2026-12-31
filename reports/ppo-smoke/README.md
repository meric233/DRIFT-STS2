# Ironclad PPO-path reports

Reports from `slurm/ppo-smoke.sbatch` record the bounded real-game PPO
collection and update smoke using a frozen tokenizer and fresh Transformer.

Teacher-path reports:

- `teacher-3842726.txt`: failed accelerated actor-inference path; preserved.
- `teacher-3842761.txt`: passing Ironclad teacher PPO, job 3842761.
- `silent-teacher-3842867.txt`: passing Silent teacher PPO, job 3842867.

Matching offline W&B runs are recorded in `docs/implementation-decisions.md`.
