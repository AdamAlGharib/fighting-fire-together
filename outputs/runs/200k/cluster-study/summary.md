# cluster-study

Default curriculum `1@0.03:50000,2@0.05:50000,3@0.06:50000,random@0.08:50000`; settings {"rollout_steps": 256, "replay": 0.3, "eval_episodes": 20, "eval_seed": 10000, "env_config": {"size": 21, "max_steps": 150, "scout_count": 2, "extinguisher_count": 3, "communication_enabled": true, "random_spawn": true, "coverage_weight": 0.5, "explore_weight": 0.02, "spot_weight": 0.5, "scout_coverage_weight": 0.01, "share_positions": true, "agent_coverage": true}}; arms {"nearest": ["mappo", {}], "view": ["mappo", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "view"}], "memory": ["mappo", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory"}], "view_critic": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "view", "global_critic_state": true}], "memory_critic": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true}]}

### Contained

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| nearest (seeds 7,8,9,10,11) | 67% | 44% | 22% | 38% |
| view (seeds 7,8,9,10,11) | 73% | 43% | 18% | 35% |
| memory (seeds 7,8,9,10,11) | 89% | 74% | 43% | 44% |
| view_critic (seeds 7,8,9,10,11) | 91% | 59% | 38% | 46% |
| memory_critic (seeds 7,8,9,10,11) | 97% | 80% | 56% | 60% |
| random (reference) | 15% | 5% | 0% | 10% |
| oracle (reference) | 100% | 100% | 100% | 100% |

### Task reward

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| nearest (seeds 7,8,9,10,11) | -18.7 | -78.6 | -180.5 | -167.7 |
| view (seeds 7,8,9,10,11) | -16.0 | -75.3 | -181.6 | -177.1 |
| memory (seeds 7,8,9,10,11) | -2.8 | -33.4 | -109.5 | -124.3 |
| view_critic (seeds 7,8,9,10,11) | -3.6 | -40.5 | -114.8 | -126.2 |
| memory_critic (seeds 7,8,9,10,11) | -0.6 | -17.9 | -78.1 | -94.9 |
| random (reference) | -78.0 | -286.9 | -358.9 | -314.6 |
| oracle (reference) | 0.8 | 1.1 | -2.5 | -0.7 |

### Extinguisher back-and-forth

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| nearest (seeds 7,8,9,10,11) | 26% | 24% | 20% | 19% |
| view (seeds 7,8,9,10,11) | 24% | 22% | 21% | 19% |
| memory (seeds 7,8,9,10,11) | 16% | 22% | 22% | 20% |
| view_critic (seeds 7,8,9,10,11) | 12% | 14% | 14% | 12% |
| memory_critic (seeds 7,8,9,10,11) | 12% | 16% | 16% | 16% |
| random (reference) | 14% | 15% | 16% | 15% |
| oracle (reference) | 0% | 1% | 2% | 0% |
