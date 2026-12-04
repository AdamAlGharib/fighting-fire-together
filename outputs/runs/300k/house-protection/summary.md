# house-protection

Default curriculum `1@0.03:50000,2@0.05:50000,3@0.06:50000,random@0.08:50000`; settings {"rollout_steps": 256, "replay": 0.3, "eval_episodes": 20, "eval_seed": 10000, "env_config": {"size": 21, "max_steps": 150, "scout_count": 2, "extinguisher_count": 3, "communication_enabled": true, "random_spawn": true, "coverage_weight": 0.5, "explore_weight": 0.02, "spot_weight": 0.5, "scout_coverage_weight": 0.01, "share_positions": true, "agent_coverage": true}}; arms {"memory_critic": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]]}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "threat_reports": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "threat_reports": true}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "threat_targets": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "threat_reports": true, "threat_weight": 2.0}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "scouts": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "explore_weight": 0.3, "scouts_always_move": true}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "scouts_threat": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "explore_weight": 0.3, "scouts_always_move": true, "threat_reports": true}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "scouts_penalty": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "explore_weight": 0.3, "scouts_always_move": true, "building_loss_penalty": 50.0}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "scouts_threat_penalty": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "explore_weight": 0.3, "scouts_always_move": true, "threat_reports": true, "building_loss_penalty": 50.0}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"]}

### Contained

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| memory_critic (seeds 7,8,9,10,11) | 94% | 80% | 58% | 54% |
| threat_reports (seeds 7,8,9,10,11) | 95% | 77% | 61% | 58% |
| threat_targets (seeds 7,8,9,10,11) | 99% | 84% | 57% | 57% |
| scouts (seeds 7,8,9,10,11) | 99% | 87% | 63% | 55% |
| scouts_threat (seeds 7,8,9,10,11) | 100% | 93% | 69% | 66% |
| scouts_penalty (seeds 7,8,9,10,11) | 99% | 79% | 53% | 56% |
| scouts_threat_penalty (seeds 7,8,9,10,11) | 97% | 85% | 61% | 55% |
| random (reference) | 15% | 5% | 0% | 10% |
| oracle (reference) | 100% | 100% | 100% | 100% |

### Task reward

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| memory_critic (seeds 7,8,9,10,11) | -3.4 | -33.9 | -84.3 | -105.8 |
| threat_reports (seeds 7,8,9,10,11) | -0.9 | -29.7 | -78.7 | -91.1 |
| threat_targets (seeds 7,8,9,10,11) | 0.1 | -16.1 | -87.6 | -80.9 |
| scouts (seeds 7,8,9,10,11) | 0.6 | -18.8 | -80.8 | -90.5 |
| scouts_threat (seeds 7,8,9,10,11) | 0.6 | -8.1 | -60.2 | -69.7 |
| scouts_penalty (seeds 7,8,9,10,11) | -0.0 | -46.9 | -127.7 | -131.4 |
| scouts_threat_penalty (seeds 7,8,9,10,11) | 0.0 | -31.6 | -112.5 | -128.7 |
| random (reference) | -78.0 | -286.9 | -358.9 | -314.6 |
| oracle (reference) | 0.8 | 1.1 | -2.5 | -0.7 |

### Extinguisher back-and-forth

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| memory_critic (seeds 7,8,9,10,11) | 11% | 15% | 15% | 13% |
| threat_reports (seeds 7,8,9,10,11) | 12% | 14% | 13% | 14% |
| threat_targets (seeds 7,8,9,10,11) | 9% | 11% | 13% | 14% |
| scouts (seeds 7,8,9,10,11) | 7% | 12% | 13% | 14% |
| scouts_threat (seeds 7,8,9,10,11) | 8% | 8% | 11% | 11% |
| scouts_penalty (seeds 7,8,9,10,11) | 8% | 11% | 14% | 12% |
| scouts_threat_penalty (seeds 7,8,9,10,11) | 9% | 10% | 12% | 14% |
| random (reference) | 14% | 15% | 16% | 15% |
| oracle (reference) | 0% | 1% | 2% | 0% |
