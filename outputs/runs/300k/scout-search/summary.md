# scout-search

Default curriculum `1@0.03:50000,2@0.05:50000,3@0.06:50000,random@0.08:50000`; settings {"rollout_steps": 256, "replay": 0.3, "eval_episodes": 20, "eval_seed": 10000, "env_config": {"size": 21, "max_steps": 150, "scout_count": 2, "extinguisher_count": 3, "communication_enabled": true, "random_spawn": true, "coverage_weight": 0.5, "explore_weight": 0.02, "spot_weight": 0.5, "scout_coverage_weight": 0.01, "share_positions": true, "agent_coverage": true}}; arms {"memory_critic": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]]}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "scouts_move": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "scouts_always_move": true}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "scouts_explore": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "explore_weight": 0.1}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "scouts_explore_move": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "explore_weight": 0.1, "scouts_always_move": true}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "scouts_explore_high": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "explore_weight": 0.3}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "scouts_coverage": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "scout_coverage_weight": 0.05}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "scouts_explore_move_mid": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "explore_weight": 0.2, "scouts_always_move": true}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "scouts_explore_move_high": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "explore_weight": 0.3, "scouts_always_move": true}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"]}

### Contained

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| memory_critic (seeds 7,8,9,10,11) | 94% | 80% | 58% | 54% |
| scouts_move (seeds 7,8,9,10,11) | 97% | 89% | 64% | 58% |
| scouts_explore (seeds 7,8,9,10,11) | 97% | 90% | 62% | 62% |
| scouts_explore_move (seeds 7,8,9,10,11) | 100% | 84% | 65% | 61% |
| scouts_explore_high (seeds 7,8,9,10,11) | 97% | 82% | 58% | 60% |
| scouts_coverage (seeds 7,8,9,10,11) | 99% | 85% | 55% | 60% |
| scouts_explore_move_mid (seeds 7,8,9,10,11) | 99% | 85% | 62% | 59% |
| scouts_explore_move_high (seeds 7,8,9,10,11) | 99% | 87% | 63% | 55% |
| random (reference) | 15% | 5% | 0% | 10% |
| oracle (reference) | 100% | 100% | 100% | 100% |

### Task reward

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| memory_critic (seeds 7,8,9,10,11) | -3.4 | -33.9 | -84.3 | -105.8 |
| scouts_move (seeds 7,8,9,10,11) | -0.5 | -11.7 | -68.4 | -102.3 |
| scouts_explore (seeds 7,8,9,10,11) | 0.1 | -13.3 | -71.2 | -85.0 |
| scouts_explore_move (seeds 7,8,9,10,11) | 0.3 | -15.8 | -71.6 | -84.5 |
| scouts_explore_high (seeds 7,8,9,10,11) | -1.2 | -27.8 | -86.8 | -92.6 |
| scouts_coverage (seeds 7,8,9,10,11) | -0.7 | -21.2 | -90.0 | -93.1 |
| scouts_explore_move_mid (seeds 7,8,9,10,11) | 0.3 | -22.1 | -83.1 | -104.6 |
| scouts_explore_move_high (seeds 7,8,9,10,11) | 0.6 | -18.8 | -80.8 | -90.5 |
| random (reference) | -78.0 | -286.9 | -358.9 | -314.6 |
| oracle (reference) | 0.8 | 1.1 | -2.5 | -0.7 |

### Extinguisher back-and-forth

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| memory_critic (seeds 7,8,9,10,11) | 11% | 15% | 15% | 13% |
| scouts_move (seeds 7,8,9,10,11) | 10% | 12% | 14% | 14% |
| scouts_explore (seeds 7,8,9,10,11) | 7% | 11% | 12% | 11% |
| scouts_explore_move (seeds 7,8,9,10,11) | 8% | 13% | 13% | 13% |
| scouts_explore_high (seeds 7,8,9,10,11) | 15% | 12% | 14% | 14% |
| scouts_coverage (seeds 7,8,9,10,11) | 9% | 9% | 12% | 11% |
| scouts_explore_move_mid (seeds 7,8,9,10,11) | 11% | 12% | 11% | 12% |
| scouts_explore_move_high (seeds 7,8,9,10,11) | 7% | 12% | 13% | 14% |
| random (reference) | 14% | 15% | 16% | 15% |
| oracle (reference) | 0% | 1% | 2% | 0% |
