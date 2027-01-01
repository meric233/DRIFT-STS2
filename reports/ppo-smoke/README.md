# Ironclad PPO-path reports

Reports from `slurm/ppo-smoke.sbatch` record the bounded real-game PPO
collection and update smoke using a frozen tokenizer and fresh Transformer.

Teacher-path reports:

- `teacher-3842726.txt`: failed accelerated actor-inference path; preserved.
- `teacher-3842761.txt`: passing Ironclad teacher PPO, job 3842761.
- `silent-teacher-3842867.txt`: passing Silent teacher PPO, job 3842867.
- `teacher-3843778.txt`, `critic-verify-3843778.json`: teacher PPO and
  privileged-critic checkpoint verification.
- `direct-critic-3843880.txt`: public actor with critic-only private encoder.
- `pilot-ironclad-3843913.txt`: first critic-enabled throughput pilot.
- `pilot-eval-3843913-v12.json`: first periodic stochastic privileged eval.
- `pilot10-ironclad-3843956.txt`: sustained ten-minute throughput pilot.
- `pilot10-eval-v11.json`, `pilot10-eval-v45.json`,
  `pilot10-eval-v87.json`: complete stochastic privileged evaluation rounds.
- `ironclad-teacher-2h-3844382.txt`,
  `ironclad-teacher-2h-eval-v1499.json`: completed two-hour Ironclad run.
- `silent-teacher-2h-3844383.txt`,
  `silent-teacher-2h-eval-v2141.json`: completed two-hour Silent run.
- `ironclad-teacher-cont4h-3848926.txt`: OOM-killed 24 GB continuation;
  retained as a resource-sizing failure record.
- `ironclad-teacher-cont4h-r2-3853109.txt`: completed four-hour Ironclad
  continuation, operational PASS but zero wins in 70 stochastic evaluations.
- Two-GPU benchmark runs: job `3855880` passed after the staleness window was
  raised; the completed four-hour two-GPU continuation is job `3856028`.
- `ironclad-4m-warm-bench-3859238.txt`: five-minute warm-4M A0 benchmark
  with zero-gated private conditioning; 79.4% A0 wins during training.
- Job `3859493` failed from RTX-3090 host/trainer crashes after 51 minutes,
  but reached 83.05% A0 training wins and a 7/8 stochastic A10 eval.
- `ironclad-4m-warm-12h-a6000-3860700.txt`: stable-A6000 continuation.

Matching offline W&B runs are recorded in `docs/implementation-decisions.md`.
