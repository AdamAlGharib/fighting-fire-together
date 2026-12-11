# Presentation clips (video script gags 2, 5, 8 and 9)

Sources: gags 2 and 5 from `outputs/archive/old-local-saves/runs/` (old runs saved on a laptop,
report notes 4.4-4.6); gag 9 from `outputs/videos/side-by-side-learned/3@0.06/`. The header of every frame shows the step, e.g. `step 30/100`.

| clip | gag | source run | what to show |
|---|---|---|---|
| `gag2-wall_run1_2@0.05_seed10001.gif` | 2: scout into the wall | MAPPO run 1 (40k steps, before the action mask; 4.4) | Both scouts (blue triangles) walk to the bottom-left corner and stay there from about step 20 to step 100 while the fire spreads. Freeze when they reach the corner. |
| `gag5-jitter_run3_random@0.08_seed10000.gif` | 5: jitter dance | MAPPO run 3 (100k steps, before the wait-step fix; 4.6) | Full episode (60 steps). |
| `gag5-jitter_run3_steps26-48.gif` | 5: jitter dance | same, steps 26-48 | Extinguisher E3 (bottom left) steps right, left, right, left on each of its moves while the fire burns a few tiles above it; E4 does the same at the top edge. Loop this excerpt to the beat. |
| `gag8-wrong_card.gif` | 8: wrong buzzer | drawn (`nibi/jobs/presentation_gifs.py`, cluster-only tooling, not in git) | 1280 x 720, 3 s: the question card, a red X pops in at 0.5 s, holds about 1.6 s, fades out. Add the buzzer sound in the editor. |
| `gag9-learned_mappo_3@0.06_episode20004_subtitled.gif` | 9: subtitled symbols | MAPPO, learned messages, seed 8 (the probe slide's team) | Recommended, ready to use (6 s). Steps 41-67, where the scouts send symbols 2 and 14 on every step without a change while the extinguishers move 39 times and the fire burns. Subtitles: "I'm here." / "Still here." (scout S0, symbol 2), "Here again." (S1, symbol 14), then a 1.5 s freeze on "Translation: nothing useful." The window was chosen automatically over all 100 three-fire episodes (fewest symbol changes). |
| `gag9-learned_mappo_3@0.06_episode20004_full.gif` | 9 | same, whole episode | No subtitles, for captioning in the editor; the window is steps 41-67. |
| `gag9-learned_qmix_3@0.06_episode20004.gif` | 9 | QMIX, learned messages, seed 11 (4.21) | Alternative. From about step 50 the scouts sit at the bottom edge sending the same symbols (`S0: 10`, `S1: 13`) to the end while the fire burns: "I'm here. Still here." |
| `gag9-learned_ippo_3@0.06_episode20004.gif` | 9 | IPPO, learned, seed 7 | Scouts parked in two corners, sending `14` and `0` for most of the episode. |
| `gag9-learned_side-by-side_3@0.06_episode20004.gif` | 9 | all three | The same episode, three panels. No team contained it. |

Notes:
- Run 1's scouts park against the edge: that is the "pushing into walls" behaviour the action mask
  fixed (their moves into the wall do nothing, so the frames show them standing still). The step
  counter on screen in gag 2 is an editing effect, not a measured count.
- Run 1 is also an example of the scouts travelling as a pair (Part 1, third bullet).
- Old renderer: 17 x 17 map, 100-step episodes, labels S0/S1 (scouts) and E2-E4 (extinguishers).
  The final environment is 21 x 21 with 150 steps, so these clips are history only.
- Gag 9: the best seed of each algorithm with learned symbols (`seed_ranking.md`), on the same
  three-fire episode, where no team contained the fire. Each scout's current symbol is drawn next to
  it (`S0: 10`); the subtitles' "translations" are a joke, the probe (Part 3) is the evidence.
  Other episodes: `outputs/videos/side-by-side-learned/3@0.06/index.md`.
