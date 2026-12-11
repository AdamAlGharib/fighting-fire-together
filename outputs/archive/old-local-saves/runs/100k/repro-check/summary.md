# repro-check

Curriculum `1@0.03:25000,2@0.05:25000,3@0.06:25000,random@0.08:25000`, settings {"algorithm": "mappo", "rollout_steps": 256, "replay": 0.3, "eval_episodes": 20, "eval_seed": 10000, "env_config": {"size": 17, "max_steps": 100, "scout_count": 2, "extinguisher_count": 3, "communication_enabled": true, "random_spawn": true, "explore_weight": 0.02, "spot_weight": 0.5, "scout_coverage_weight": 0.01}}

### contained_fraction

| arm (mean of seeds 7) | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| mask_cw0.5 | 95% | 100% | 60% | 70% |
| coord_cw0.5 | 95% | 90% | 45% | 80% |

### task_reward

| arm (mean of seeds 7) | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| mask_cw0.5 | -0.8 | 1.1 | -25.8 | -10.7 |
| coord_cw0.5 | 0.5 | -0.8 | -34.4 | -11.8 |

### extinguisher_backtrack

| arm (mean of seeds 7) | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| mask_cw0.5 | 11% | 13% | 17% | 14% |
| coord_cw0.5 | 12% | 14% | 20% | 17% |
