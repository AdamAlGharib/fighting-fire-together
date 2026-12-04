# core-realistic

Default curriculum `1@0.03:50000,2@0.05:50000,3@0.06:50000,random@0.08:50000`; settings {"rollout_steps": 256, "replay": 0.3, "eval_episodes": 20, "eval_seed": 10000, "env_config": {"size": 21, "max_steps": 150, "scout_count": 2, "extinguisher_count": 3, "communication_enabled": true, "random_spawn": true, "coverage_weight": 0.5, "explore_weight": 0.02, "spot_weight": 0.5, "scout_coverage_weight": 0.01, "share_positions": true, "agent_coverage": true}}; arms {"nearest": ["mappo", {"building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "memory": ["mappo", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "ippo_nearest": ["ippo", {"building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "ippo_memory": ["ippo", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "memory_critic": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "memory_tiles": ["mappo_global", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "report_clusters": false}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "qmix": ["qmix", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "qmix_ff": ["qmix", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "qmix": {"recurrent": false, "batch_size": 32, "buffer_capacity": 2000}}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "qmix_clear": ["qmix", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "qmix": {"recurrent": false, "batch_size": 32, "buffer_capacity": 2000, "keep_buffer": false}}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "qmix_buffer": ["qmix", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "qmix": {"recurrent": false, "batch_size": 32, "buffer_capacity": 20000, "keep_buffer": false}}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "qmix_epsilon": ["qmix", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "qmix": {"recurrent": false, "batch_size": 32, "buffer_capacity": 2000, "keep_buffer": false, "epsilon_decay_steps": 150000}}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"], "qmix_target": ["qmix", {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "qmix": {"recurrent": false, "batch_size": 32, "buffer_capacity": 2000, "keep_buffer": false, "target_update_interval": 200}}, "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"]}

### Contained

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| nearest (seeds 7,8,9,10,11) | 95% | 62% | 40% | 52% |
| memory (seeds 7,8,9,10,11) | 98% | 81% | 61% | 73% |
| ippo_nearest (seeds 7,8,9,10,11) | 90% | 72% | 45% | 52% |
| ippo_memory (seeds 7,8,9,10,11) | 96% | 77% | 63% | 59% |
| memory_critic (seeds 7,8,9,10,11) | 100% | 96% | 89% | 91% |
| memory_tiles (seeds 7,8,9,10,11) | 100% | 96% | 92% | 90% |
| qmix (seeds 7,8,9,10,11) | 97% | 91% | 78% | 74% |
| qmix_ff (seeds 7,8,9,10,11) | 96% | 87% | 63% | 59% |
| qmix_clear (seeds 7,8,9,10,11) | 95% | 73% | 54% | 49% |
| qmix_buffer (seeds 7,8,9,10,11) | 94% | 58% | 33% | 45% |
| qmix_epsilon (seeds 7,8,9,10,11) | 87% | 41% | 10% | 21% |
| qmix_target (seeds 7,8,9,10,11) | 96% | 64% | 42% | 48% |
| random (reference) | 15% | 5% | 0% | 10% |
| oracle (reference) | 100% | 100% | 100% | 100% |

### Task reward

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| nearest (seeds 7,8,9,10,11) | -2.7 | -44.8 | -112.0 | -105.8 |
| memory (seeds 7,8,9,10,11) | -1.8 | -25.4 | -66.6 | -58.9 |
| ippo_nearest (seeds 7,8,9,10,11) | -4.8 | -36.2 | -89.8 | -106.4 |
| ippo_memory (seeds 7,8,9,10,11) | -3.5 | -30.4 | -71.8 | -83.9 |
| memory_critic (seeds 7,8,9,10,11) | -0.8 | -8.5 | -22.2 | -19.4 |
| memory_tiles (seeds 7,8,9,10,11) | -0.5 | -10.1 | -22.9 | -24.2 |
| qmix (seeds 7,8,9,10,11) | -2.6 | -19.4 | -40.6 | -54.3 |
| qmix_ff (seeds 7,8,9,10,11) | -3.3 | -21.1 | -53.1 | -80.6 |
| qmix_clear (seeds 7,8,9,10,11) | -3.6 | -37.9 | -72.0 | -87.9 |
| qmix_buffer (seeds 7,8,9,10,11) | -4.7 | -61.4 | -122.1 | -127.7 |
| qmix_epsilon (seeds 7,8,9,10,11) | -6.2 | -79.8 | -212.6 | -206.1 |
| qmix_target (seeds 7,8,9,10,11) | -3.9 | -49.1 | -112.8 | -112.9 |
| random (reference) | -78.0 | -286.9 | -358.9 | -314.6 |
| oracle (reference) | 0.8 | 1.1 | -2.5 | -0.7 |

### Extinguisher back-and-forth

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| nearest (seeds 7,8,9,10,11) | 15% | 26% | 31% | 24% |
| memory (seeds 7,8,9,10,11) | 11% | 20% | 26% | 18% |
| ippo_nearest (seeds 7,8,9,10,11) | 10% | 18% | 24% | 19% |
| ippo_memory (seeds 7,8,9,10,11) | 20% | 29% | 32% | 27% |
| memory_critic (seeds 7,8,9,10,11) | 6% | 8% | 13% | 12% |
| memory_tiles (seeds 7,8,9,10,11) | 7% | 9% | 11% | 12% |
| qmix (seeds 7,8,9,10,11) | 14% | 18% | 24% | 18% |
| qmix_ff (seeds 7,8,9,10,11) | 11% | 11% | 16% | 14% |
| qmix_clear (seeds 7,8,9,10,11) | 9% | 12% | 15% | 10% |
| qmix_buffer (seeds 7,8,9,10,11) | 13% | 16% | 16% | 15% |
| qmix_epsilon (seeds 7,8,9,10,11) | 1% | 3% | 5% | 4% |
| qmix_target (seeds 7,8,9,10,11) | 8% | 10% | 12% | 11% |
| random (reference) | 14% | 15% | 16% | 15% |
| oracle (reference) | 0% | 1% | 2% | 0% |
