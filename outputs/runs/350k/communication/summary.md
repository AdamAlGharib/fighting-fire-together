# communication

Default curriculum `1@0.03:50000,2@0.05:50000,3@0.06:50000,random@0.08:50000`; settings {"rollout_steps": 256, "replay": 0.3, "eval_episodes": 20, "eval_seed": 10000, "env_config": {"size": 21, "max_steps": 150, "scout_count": 2, "extinguisher_count": 3, "communication_enabled": true, "random_spawn": true, "coverage_weight": 0.5, "explore_weight": 0.02, "spot_weight": 0.5, "scout_coverage_weight": 0.01, "share_positions": true, "agent_coverage": true}}; arms {"ippo_none": ["ippo", {"variant": "meta_map", "report_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "message_mode": "none", "communication_enabled": false}, "1@0.03:87500,2@0.05:87500,3@0.06:87500,random@0.08:87500"], "ippo_hand": ["ippo", {"variant": "meta_map", "report_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "message_mode": "hand-coded"}, "1@0.03:87500,2@0.05:87500,3@0.06:87500,random@0.08:87500"], "ippo_learned": ["ippo", {"variant": "meta_map", "report_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "message_mode": "learned", "symbol_count": 16}, "1@0.03:87500,2@0.05:87500,3@0.06:87500,random@0.08:87500"], "mappo_none": ["mappo_global", {"variant": "meta_map", "report_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "message_mode": "none", "communication_enabled": false}, "1@0.03:87500,2@0.05:87500,3@0.06:87500,random@0.08:87500"], "mappo_hand": ["mappo_global", {"variant": "meta_map", "report_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "message_mode": "hand-coded"}, "1@0.03:87500,2@0.05:87500,3@0.06:87500,random@0.08:87500"], "mappo_learned": ["mappo_global", {"variant": "meta_map", "report_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "message_mode": "learned", "symbol_count": 16}, "1@0.03:87500,2@0.05:87500,3@0.06:87500,random@0.08:87500"], "qmix_none": ["qmix", {"variant": "meta_map", "report_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "message_mode": "none", "communication_enabled": false}, "1@0.03:87500,2@0.05:87500,3@0.06:87500,random@0.08:87500"], "qmix_hand": ["qmix", {"variant": "meta_map", "report_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "message_mode": "hand-coded"}, "1@0.03:87500,2@0.05:87500,3@0.06:87500,random@0.08:87500"], "qmix_learned": ["qmix", {"variant": "meta_map", "report_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "message_mode": "learned", "symbol_count": 16}, "1@0.03:87500,2@0.05:87500,3@0.06:87500,random@0.08:87500"]}

### Contained

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| ippo_none (seeds 7,8) | 90% | 55% | 15% | 32% |
| ippo_hand (seeds 7,8) | 98% | 78% | 57% | 50% |
| ippo_learned (seeds 7,8) | 92% | 60% | 22% | 35% |
| mappo_none (seeds 7,8) | 100% | 80% | 68% | 50% |
| mappo_hand (seeds 7,8) | 100% | 100% | 92% | 90% |
| mappo_learned (seeds 7,8) | 98% | 75% | 60% | 55% |
| qmix_none (seeds 7,8) | 95% | 85% | 65% | 50% |
| qmix_hand (seeds 7,8) | 100% | 95% | 80% | 78% |
| qmix_learned (seeds 7,8) | 100% | 98% | 68% | 70% |
| random (reference) | 15% | 5% | 0% | 10% |
| oracle (reference) | 100% | 100% | 100% | 100% |

### Task reward

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| ippo_none (seeds 7,8) | -5.3 | -67.7 | -174.7 | -145.0 |
| ippo_hand (seeds 7,8) | -3.7 | -39.3 | -92.3 | -114.7 |
| ippo_learned (seeds 7,8) | -4.9 | -53.1 | -159.1 | -133.6 |
| mappo_none (seeds 7,8) | -2.4 | -25.8 | -56.0 | -105.2 |
| mappo_hand (seeds 7,8) | -1.3 | -7.0 | -22.3 | -28.2 |
| mappo_learned (seeds 7,8) | -4.0 | -29.7 | -68.7 | -100.0 |
| qmix_none (seeds 7,8) | -3.6 | -23.4 | -63.9 | -104.8 |
| qmix_hand (seeds 7,8) | -0.3 | -9.7 | -33.5 | -52.1 |
| qmix_learned (seeds 7,8) | -1.1 | -9.9 | -44.1 | -59.5 |
| random (reference) | -78.0 | -286.9 | -358.9 | -314.6 |
| oracle (reference) | 0.8 | 1.1 | -2.5 | -0.7 |

### Extinguisher back-and-forth

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| ippo_none (seeds 7,8) | 9% | 11% | 15% | 12% |
| ippo_hand (seeds 7,8) | 21% | 25% | 25% | 20% |
| ippo_learned (seeds 7,8) | 13% | 19% | 29% | 19% |
| mappo_none (seeds 7,8) | 17% | 21% | 27% | 24% |
| mappo_hand (seeds 7,8) | 6% | 4% | 9% | 7% |
| mappo_learned (seeds 7,8) | 22% | 28% | 32% | 25% |
| qmix_none (seeds 7,8) | 8% | 10% | 13% | 11% |
| qmix_hand (seeds 7,8) | 11% | 10% | 16% | 15% |
| qmix_learned (seeds 7,8) | 12% | 15% | 28% | 22% |
| random (reference) | 14% | 15% | 16% | 15% |
| oracle (reference) | 0% | 1% | 2% | 0% |
