# work-splitting

Default curriculum `1@0.03:50000,2@0.05:50000,3@0.06:50000,random@0.08:50000`; settings {"rollout_steps": 256, "replay": 0.3, "eval_episodes": 20, "eval_seed": 10000, "env_config": {"size": 21, "max_steps": 150, "scout_count": 2, "extinguisher_count": 3, "communication_enabled": true, "random_spawn": true, "coverage_weight": 0.5, "explore_weight": 0.02, "spot_weight": 0.5, "scout_coverage_weight": 0.01, "share_positions": true, "agent_coverage": true}}; arms {"memory_critic": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "rebalanced": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true}, "1@0.03:45000,2@0.05:60000,3@0.06:75000,random3@0.06:75000,random@0.08:45000"]}

### Contained

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| memory_critic (seeds 7,8,9,10,11) | 99% | 94% | 74% | 74% |
| rebalanced (seeds 7,8,9,10,11) | 97% | 86% | 68% | 69% |
| random (reference) | 15% | 5% | 0% | 10% |
| oracle (reference) | 100% | 100% | 100% | 100% |

### Task reward

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| memory_critic (seeds 7,8,9,10,11) | 0.3 | -7.5 | -47.9 | -59.9 |
| rebalanced (seeds 7,8,9,10,11) | -1.9 | -18.9 | -54.7 | -74.3 |
| random (reference) | -78.0 | -286.9 | -358.9 | -314.6 |
| oracle (reference) | 0.8 | 1.1 | -2.5 | -0.7 |

### Extinguisher back-and-forth

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| memory_critic (seeds 7,8,9,10,11) | 11% | 10% | 12% | 12% |
| rebalanced (seeds 7,8,9,10,11) | 10% | 11% | 13% | 13% |
| random (reference) | 14% | 15% | 16% | 15% |
| oracle (reference) | 0% | 1% | 2% | 0% |
