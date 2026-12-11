# Old local saves: the laptop runs of report notes 4.1-4.9

The early runs (budgets 10k, 40k and 100k) were trained on a team laptop before the project moved to the Alliance cluster, and copied here on 2026-12-05. Sub-paths are the ones the report notes give, with `outputs/` replaced by `outputs/archive/old-local-saves/`.

| folder | report notes | contents |
|---|---|---|
| `runs/10k/ippo-timing`, `runs/10k/mappo-timing` | 4.1 | timing runs (old setup: 1 scout, spread 0.15) |
| `runs/40k/mappo-run1` | 4.4 | MAPPO before the action mask and random spawns; GIFs show scouts parked at the map edge |
| `runs/40k/mappo-run2` | 4.5 | random spawns, replay, scout coverage; extinguishers still ignore reports |
| `runs/100k/mappo-run3` | 4.6 | relative reports and known-fire coverage, before the wait-step fix; GIFs show extinguisher jitter |
| `runs/100k/memory-study` | 4.7 | feed-forward, previous-move and recurrent actors, seeds 7 and 8 |
| `runs/100k/jitter-study` | 4.8 | wait-step mask and coordination arms, coverage 0.1 and 0.5, seeds 7 and 8 |
| `runs/100k/ippo-study` | 4.9 | IPPO on the two best jitter-study arms |
| `runs/100k/repro-check` | 4.8 | two jitter-study runs retrained from scratch to check determinism |
| `logs/<budget>/` | | console output of the runs above |

Runs hold `model.pt`, `training.json` and, where made, `training.png`, `videos/` (GIFs of evaluation episodes), reference scores (`reference-*.json`) and `extinguisher-diagnostics.txt` (from `studies/diagnostics.py`, removed after commit 50d7ad3).

**Loading the checkpoints.** They were trained on the code of their time:

- `mappo-run1`: no longer loads after the action-mask change (report notes 4.4); its table, chart and GIFs remain.
- `memory-study`: the previous-move and recurrent checkpoints load only with the memory options, removed after the study (`git checkout 52657ff`; report notes 4.7).
- `mappo-run3` and the feed-forward memory-study runs were trained on the code of commit 52657ff (run 3's settings), so check that commit out first (not re-tested).
- The others have not been tested on the current code.

Two GIFs from here are clips in the presentation (`outputs/videos/presentation-clips/`): `40k/mappo-run1/videos/2@0.05_seed10001.gif` (scouts in a corner, gag 2) and `100k/mappo-run3/videos/random@0.08_seed10000.gif` (jitter, gag 5).

Git tracks only the summaries and this README (`.gitignore`). The laptop keeps the original copy; the GIFs are also in the visuals backup in the team's cluster project space.
