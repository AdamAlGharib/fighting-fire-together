# QMIX team rewards with shaping (removed after testing, 2026-12-02)

Two options for QMIX's single team reward, both worse than the task reward alone (report notes 4.20,
"What did not help"):

- `shaped_reward`: the mean of the agents' own rewards (the task reward plus each agent's shaping
  terms, as the PPO learners receive them);
- `coverage_reward`: the task reward plus the team coverage shaping only.

| arm (`--study core-realistic`, 300k) | team reward | replay buffer at a scenario change | seeds |
|---|---|---|---|
| `qmix_shaped` | mean of the agents' rewards | new buffer | 7-11 |
| `qmix_shaped_keep` | mean of the agents' rewards | kept | 7-11 |
| `qmix_coverage` | task reward + coverage shaping | new buffer | 7-11 |
| `qmix_tuned` | task reward + coverage shaping, 20k buffer, exploration over 150k steps, target sync every 200 updates | kept | 7-10 (seed 11 not completed) |

**Code.** `qmix-variants.patch` adds the two options, these four arms, their comparisons in
`studies/reevaluation.py` and two tests. It applies on top of commit 59d8126, which kept the rest of
that work (`keep_buffer`, the `qmix_clear` / `qmix_buffer` / `qmix_epsilon` / `qmix_target` arms):

    git checkout 59d8126 && git apply outputs/archive/qmix-variants/qmix-variants.patch

The runs were trained on commit ad8be33 with these options added, when a new buffer at every
scenario change was still the default; the arms above set the buffer explicitly, so the patch on
59d8126 trains them identically (checked bit for bit on short runs of all four arms, 2026-12-03).
These runs used cluster reports, so their checkpoints load only on code up to 199bd7d, the last
commit with cluster reports.

**Outputs.** `runs/<arm>_seed<n>/`: `reeval.json` and `behaviour.json` (tracked in git), `model.pt`
and `training.json` (not tracked); `logs/`: console output.
