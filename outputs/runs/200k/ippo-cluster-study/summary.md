# ippo-cluster-study

Default curriculum `1@0.03:50000,2@0.05:50000,3@0.06:50000,random@0.08:50000`; settings {"rollout_steps": 256, "replay": 0.3, "eval_episodes": 20, "eval_seed": 10000, "env_config": {"size": 21, "max_steps": 150, "scout_count": 2, "extinguisher_count": 3, "communication_enabled": true, "random_spawn": true, "coverage_weight": 0.5, "explore_weight": 0.02, "spot_weight": 0.5, "scout_coverage_weight": 0.01, "share_positions": true, "agent_coverage": true}}; arms {"ippo_nearest": ["ippo", {}], "ippo_memory": ["ippo", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory"}]}

### Contained

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| ippo_nearest (seeds 7,8,9,10,11) | 71% | 34% | 25% | 39% |
| ippo_memory (seeds 7,8,9,10,11) | 50% | 32% | 19% | 29% |
| random (reference) | 15% | 5% | 0% | 10% |
| oracle (reference) | 100% | 100% | 100% | 100% |

### Task reward

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| ippo_nearest (seeds 7,8,9,10,11) | -23.4 | -111.2 | -185.9 | -176.9 |
| ippo_memory (seeds 7,8,9,10,11) | -47.5 | -181.2 | -249.9 | -228.0 |
| random (reference) | -78.0 | -286.9 | -358.9 | -314.6 |
| oracle (reference) | 0.8 | 1.1 | -2.5 | -0.7 |

### Extinguisher back-and-forth

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| ippo_nearest (seeds 7,8,9,10,11) | 26% | 29% | 25% | 21% |
| ippo_memory (seeds 7,8,9,10,11) | 35% | 32% | 32% | 26% |
| random (reference) | 14% | 15% | 16% | 15% |
| oracle (reference) | 0% | 1% | 2% | 0% |
