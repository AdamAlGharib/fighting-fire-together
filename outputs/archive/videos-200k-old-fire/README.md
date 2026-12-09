# Archived GIFs: 200k models on the old fire (2026-11-30)

**Archived, not current.** These GIFs show models from report notes 4.10-4.11: 200k training steps, the original fire rules, and fire-cluster reports. Every one of those has since been replaced:

- **Fire:** a burning tile now burns out after about 20 steps (old: about 100, longer than an episode), and put-out ground stays protected for 15 steps (old: 3, so fire re-lit behind the extinguishers). See 4.18.
- **Houses:** now 2x2, 2x3 and 1x2 rectangles kept at least 3 tiles from where fires start. Here they are 1x1, placed without that clearance (4.16, 4.19).
- **Reports:** scouts now report remembered fire tiles. Here they report fire clusters, removed in 4.20 ("Clusters removed").
- **Training:** 350k steps now, against 200k here.

They are kept as a record of the 4.10-4.11 behaviour. For the final environment, regenerate them (see the last section).

Generated on 2026-11-30 (16:33-16:42) by `studies/videos.py` (Slurm job 29077557). Episode selection and outcome counts are in `unseen/index.md`.

## What the GIFs show

Each frame shows:

- the forest: healthy, burning, burnt;
- the buildings;
- the scouts (triangles) and extinguishers, each with the square of the map it can see;
- the fire the scouts reported on the previous step (crosses).

Each GIF is one episode played by one model, so IPPO and MAPPO can be compared on the same fire.

## Models

The single best seed of each algorithm, ranked by mean containment over the three unseen scenarios in the 100-episode re-evaluation. The best seed is far from typical for IPPO, so the arm means are also given.

| | run | arm (setup) | best seed, unseen mean | arm mean over 5 seeds |
|---|---|---|---|---|
| IPPO | `runs/200k/ippo-cluster-study/ippo_memory_seed8` | memory cluster reports, local critics | 42% | 18% |
| MAPPO | `runs/200k/cluster-study/memory_critic_seed11` | memory cluster reports, global-state critic | 53% | 40% |

Both use a 21x21 map, 150 steps, 2 scouts and 3 extinguishers. The curriculum is 50k steps each on 1, 2 and 3 fires at fixed tiles, then 1 fire at a random tile.

Containment for these two models over 100 episodes:

| scenario | IPPO (seed 8) | MAPPO (seed 11) |
|---|---|---|
| 3 fires, spread 0.06 (trained) | 41% | 69% |
| 2 fires, spread 0.08 (unseen) | 45% | 56% |
| 3 fires, spread 0.08 (unseen) | 26% | 35% |
| 1 fire at a random tile, spread 0.1 (unseen) | 54% | 67% |
| 3 fires at random tiles, spread 0.06 | 32% | 42% |

## Episodes and outcome counts

Both models played the same 100 episodes per unseen scenario (seeds 20000-20099). Trivial starts were dropped: an extinguisher began within 2 tiles of the fire, so one move put it out. The remaining episodes were grouped by outcome. One episode per group is filmed with each model: `<scenario>/<outcome>_seed<episode>_<ippo|mappo>.gif`.

| scenario | trivial starts dropped | both contain | MAPPO only | IPPO only | neither |
|---|---|---|---|---|---|
| 2 fires, spread 0.08 | 32 | 16 | 14 | 5 | 33 |
| 3 fires, spread 0.08 | 49 | 2 | 7 | 1 | 41 |
| 1 fire at a random tile, spread 0.1 | 20 | 28 | 19 | 7 | 26 |

## For the report

- **MAPPO wins the split episodes.** When only one model contains the fire, it is MAPPO about three times as often: 14 vs 5, 7 vs 1 and 19 vs 7 episodes. This matches 4.10-4.11: the global-state critic, not the memory reports alone, made the difference.
- **Three fast-spreading fires were nearly unsolvable on the old fire.** Both models contained only 2 of 51 non-trivial three-fire episodes at spread 0.08, and neither did in 41. That is part of why the fire was recalibrated (4.18).
- **What the clips illustrate (for figures):**
  - the `mappo_only` clips: the extinguishers splitting across fires and the scouts moving on once a fire is reported;
  - the `neither` clips at spread 0.08: fire outrunning three extinguishers and re-lighting behind them, the old-fire problem.
- **Caveat:** one hand-picked episode per outcome, from the best seed of each algorithm. Use them as illustrations, not evidence. The numbers come from the re-evaluation tables.

## Regenerating

The models load only from commit 199bd7d, the last commit with cluster reports:

    git checkout 199bd7d
    python -m fighting_fire_together.studies.videos

`studies/videos.py` writes to `outputs/videos/unseen/` by default, so a new run does not overwrite this archive. For the final environment, point it at the 350k runs on the current code: `python -m fighting_fire_together.studies.videos --root outputs/runs/350k --output outputs/videos/350k`.
