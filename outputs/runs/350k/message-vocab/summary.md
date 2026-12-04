# message-vocab

Default curriculum `1@0.03:50000,2@0.05:50000,3@0.06:50000,random@0.08:50000`; settings {"rollout_steps": 256, "replay": 0.3, "eval_episodes": 20, "eval_seed": 10000, "env_config": {"size": 21, "max_steps": 150, "scout_count": 2, "extinguisher_count": 3, "communication_enabled": true, "random_spawn": true, "coverage_weight": 0.5, "explore_weight": 0.02, "spot_weight": 0.5, "scout_coverage_weight": 0.01, "share_positions": true, "agent_coverage": true}}; arms {"learned_5": ["mappo_global", {"variant": "meta_map", "report_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "message_mode": "learned", "symbol_count": 5}, "1@0.03:87500,2@0.05:87500,3@0.06:87500,random@0.08:87500"], "learned_16": ["mappo_global", {"variant": "meta_map", "report_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "message_mode": "learned", "symbol_count": 16}, "1@0.03:87500,2@0.05:87500,3@0.06:87500,random@0.08:87500"]}

### Contained

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| learned_5 (seeds 7,8,9,10,11) | 98% | 77% | 50% | 52% |
| learned_16 (seeds 7,8,9,10,11) | 97% | 81% | 59% | 64% |
| random (reference) | 15% | 5% | 0% | 10% |
| oracle (reference) | 100% | 100% | 100% | 100% |

### Task reward

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| learned_5 (seeds 7,8,9,10,11) | -1.8 | -34.9 | -72.4 | -86.2 |
| learned_16 (seeds 7,8,9,10,11) | -2.5 | -23.6 | -66.7 | -80.9 |
| random (reference) | -78.0 | -286.9 | -358.9 | -314.6 |
| oracle (reference) | 0.8 | 1.1 | -2.5 | -0.7 |

### Extinguisher back-and-forth

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| learned_5 (seeds 7,8,9,10,11) | 10% | 17% | 23% | 20% |
| learned_16 (seeds 7,8,9,10,11) | 14% | 21% | 26% | 21% |
| random (reference) | 14% | 15% | 16% | 15% |
| oracle (reference) | 0% | 1% | 2% | 0% |
