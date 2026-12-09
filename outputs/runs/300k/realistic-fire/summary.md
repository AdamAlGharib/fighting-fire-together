# realistic-fire

Default curriculum `1@0.03:50000,2@0.05:50000,3@0.06:50000,random@0.08:50000`; settings {"rollout_steps": 256, "replay": 0.3, "eval_episodes": 20, "eval_seed": 10000, "env_config": {"size": 21, "max_steps": 150, "scout_count": 2, "extinguisher_count": 3, "communication_enabled": true, "random_spawn": true, "coverage_weight": 0.5, "explore_weight": 0.02, "spot_weight": 0.5, "scout_coverage_weight": 0.01, "share_positions": true, "agent_coverage": true}}; arms {"memory_critic": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "scouts": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "explore_weight": 0.3, "scouts_always_move": true, "beta": 0.95, "reignition_cooldown": 15}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "scouts_threat": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "explore_weight": 0.3, "scouts_always_move": true, "beta": 0.95, "reignition_cooldown": 15, "threat_reports": true}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "scouts_penalty": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "explore_weight": 0.3, "scouts_always_move": true, "beta": 0.95, "reignition_cooldown": 15, "building_loss_penalty": 50.0}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "scouts_threat_penalty": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "explore_weight": 0.3, "scouts_always_move": true, "beta": 0.95, "reignition_cooldown": 15, "threat_reports": true, "building_loss_penalty": 50.0}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"]}

### Contained

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| memory_critic (seeds 7,8,9,10,11) | 100% | 98% | 92% | 94% |
| scouts (seeds 7,8,9,10,11) | 100% | 98% | 86% | 86% |
| scouts_threat (seeds 7,8,9,10,11) | 99% | 95% | 91% | 85% |
| scouts_penalty (seeds 7,8,9,10,11) | 100% | 98% | 87% | 88% |
| scouts_threat_penalty (seeds 7,8,9,10,11) | 99% | 88% | 78% | 79% |
| random (reference) | 15% | 5% | 0% | 10% |
| oracle (reference) | 100% | 100% | 100% | 100% |

### Task reward

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| memory_critic (seeds 7,8,9,10,11) | -0.4 | -8.1 | -19.6 | -26.7 |
| scouts (seeds 7,8,9,10,11) | -0.8 | -9.9 | -33.0 | -35.2 |
| scouts_threat (seeds 7,8,9,10,11) | -0.7 | -9.2 | -20.1 | -39.3 |
| scouts_penalty (seeds 7,8,9,10,11) | -0.7 | -12.8 | -38.6 | -50.2 |
| scouts_threat_penalty (seeds 7,8,9,10,11) | -1.3 | -28.0 | -61.5 | -67.6 |
| random (reference) | -78.0 | -286.9 | -358.9 | -314.6 |
| oracle (reference) | 0.8 | 1.1 | -2.5 | -0.7 |

### Extinguisher back-and-forth

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| memory_critic (seeds 7,8,9,10,11) | 9% | 12% | 13% | 14% |
| scouts (seeds 7,8,9,10,11) | 9% | 12% | 17% | 17% |
| scouts_threat (seeds 7,8,9,10,11) | 8% | 12% | 16% | 15% |
| scouts_penalty (seeds 7,8,9,10,11) | 13% | 16% | 20% | 17% |
| scouts_threat_penalty (seeds 7,8,9,10,11) | 8% | 14% | 19% | 14% |
| random (reference) | 14% | 15% | 16% | 15% |
| oracle (reference) | 0% | 1% | 2% | 0% |
