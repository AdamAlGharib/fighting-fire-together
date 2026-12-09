# Seed ranking: 350k/communication

Score: contained, averaged over every re-evaluation scenario (100 episodes each); tie-break: houses saved per episode. Definitions: `studies/seed_ranking.py`.

| arm | best seed | worst seed | spread (best − worst) | all seeds, best first |
|---|---|---|---|---|
| ippo_hand | 8 (73%) | 7 (43%) | 30 points | 8 (73%), 10 (70%), 11 (65%), 9 (45%), 7 (43%) |
| ippo_learned | 7 (41%) | 8 (27%) | 13 points | 7 (41%), 9 (33%), 11 (32%), 10 (31%), 8 (27%) |
| ippo_none | 11 (36%) | 9 (31%) | 4 points | 11 (36%), 7 (33%), 8 (33%), 10 (32%), 9 (31%) |
| mappo_hand | 11 (92%) | 8 (79%) | 13 points | 11 (92%), 10 (90%), 9 (89%), 7 (87%), 8 (79%) |
| mappo_learned | 8 (60%) | 9 (54%) | 6 points | 8 (60%), 7 (59%), 10 (58%), 11 (57%), 9 (54%) |
| mappo_none | 7 (64%) | 10 (54%) | 11 points | 7 (64%), 9 (64%), 8 (63%), 11 (58%), 10 (54%) |
| qmix_hand | 8 (86%) | 7 (74%) | 13 points | 8 (86%), 9 (85%), 10 (82%), 11 (80%), 7 (74%) |
| qmix_learned | 11 (77%) | 9 (61%) | 16 points | 11 (77%), 8 (74%), 7 (69%), 10 (65%), 9 (61%) |
| qmix_none | 11 (76%) | 7 (52%) | 24 points | 11 (76%), 10 (70%), 8 (67%), 9 (61%), 7 (52%) |
