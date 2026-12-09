# qmix-longer

Default curriculum `1@0.03:50000,2@0.05:50000,3@0.06:50000,random@0.08:50000`; settings {"rollout_steps": 256, "replay": 0.3, "eval_episodes": 20, "eval_seed": 10000, "env_config": {"size": 21, "max_steps": 150, "scout_count": 2, "extinguisher_count": 3, "communication_enabled": true, "random_spawn": true, "coverage_weight": 0.5, "explore_weight": 0.02, "spot_weight": 0.5, "scout_coverage_weight": 0.01, "share_positions": true, "agent_coverage": true}}; arms {"qmix": ["qmix", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3}, "1@0.03:112500,2@0.05:112500,3@0.06:112500,random@0.08:112500"], "memory_critic": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3}, "1@0.03:112500,2@0.05:112500,3@0.06:112500,random@0.08:112500"]}

### Contained

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| qmix (seeds 7,8,9,10,11) | 98% | 89% | 83% | 73% |
| memory_critic (seeds 7,8,9,10,11) | 99% | 98% | 88% | 95% |
| random (reference) | 15% | 5% | 0% | 10% |
| oracle (reference) | 100% | 100% | 100% | 100% |

### Task reward

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| qmix (seeds 7,8,9,10,11) | -1.2 | -20.8 | -33.1 | -50.2 |
| memory_critic (seeds 7,8,9,10,11) | -0.8 | -9.1 | -24.9 | -19.1 |
| random (reference) | -78.0 | -286.9 | -358.9 | -314.6 |
| oracle (reference) | 0.8 | 1.1 | -2.5 | -0.7 |

### Extinguisher back-and-forth

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| qmix (seeds 7,8,9,10,11) | 13% | 19% | 23% | 18% |
| memory_critic (seeds 7,8,9,10,11) | 9% | 12% | 15% | 12% |
| random (reference) | 14% | 15% | 16% | 15% |
| oracle (reference) | 0% | 1% | 2% | 0% |
