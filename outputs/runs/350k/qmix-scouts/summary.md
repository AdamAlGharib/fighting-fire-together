# qmix-scouts

Default curriculum `1@0.03:50000,2@0.05:50000,3@0.06:50000,random@0.08:50000`; settings {"rollout_steps": 256, "replay": 0.3, "eval_episodes": 20, "eval_seed": 10000, "env_config": {"size": 21, "max_steps": 150, "scout_count": 2, "extinguisher_count": 3, "communication_enabled": true, "random_spawn": true, "coverage_weight": 0.5, "explore_weight": 0.02, "spot_weight": 0.5, "scout_coverage_weight": 0.01, "share_positions": true, "agent_coverage": true}}; arms {"qmix": ["qmix", {"variant": "meta_map", "report_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3}, "1@0.03:87500,2@0.05:87500,3@0.06:87500,random@0.08:87500"], "qmix_scout_reward": ["qmix", {"variant": "meta_map", "report_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "qmix": {"scout_reward": true}}, "1@0.03:87500,2@0.05:87500,3@0.06:87500,random@0.08:87500"], "qmix_scouts_move": ["qmix", {"variant": "meta_map", "report_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "scouts_always_move": true}, "1@0.03:87500,2@0.05:87500,3@0.06:87500,random@0.08:87500"]}

### Contained

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| qmix (seeds 7,8,9,10,11) | 100% | 96% | 85% | 83% |
| qmix_scout_reward (seeds 7,8,9,10,11) | 98% | 88% | 71% | 75% |
| qmix_scouts_move (seeds 7,8,9,10,11) | 97% | 86% | 77% | 75% |
| random (reference) | 15% | 5% | 0% | 10% |
| oracle (reference) | 100% | 100% | 100% | 100% |

### Task reward

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| qmix (seeds 7,8,9,10,11) | -0.7 | -11.5 | -28.9 | -41.2 |
| qmix_scout_reward (seeds 7,8,9,10,11) | -1.4 | -21.5 | -50.4 | -51.7 |
| qmix_scouts_move (seeds 7,8,9,10,11) | -1.6 | -20.1 | -40.3 | -54.2 |
| random (reference) | -78.0 | -286.9 | -358.9 | -314.6 |
| oracle (reference) | 0.8 | 1.1 | -2.5 | -0.7 |

### Extinguisher back-and-forth

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| qmix (seeds 7,8,9,10,11) | 9% | 12% | 16% | 16% |
| qmix_scout_reward (seeds 7,8,9,10,11) | 11% | 15% | 16% | 16% |
| qmix_scouts_move (seeds 7,8,9,10,11) | 9% | 14% | 17% | 12% |
| random (reference) | 14% | 15% | 16% | 15% |
| oracle (reference) | 0% | 1% | 2% | 0% |
