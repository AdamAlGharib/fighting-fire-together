# message-held-variants

Default curriculum `1@0.03:50000,2@0.05:50000,3@0.06:50000,random@0.08:50000`; settings {"rollout_steps": 256, "replay": 0.3, "eval_episodes": 20, "eval_seed": 10000, "env_config": {"size": 21, "max_steps": 150, "scout_count": 2, "extinguisher_count": 3, "communication_enabled": true, "random_spawn": true, "coverage_weight": 0.5, "explore_weight": 0.02, "spot_weight": 0.5, "scout_coverage_weight": 0.01, "share_positions": true, "agent_coverage": true}}; arms {"held_no_position": ["mappo_global", {"variant": "meta_map", "report_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "message_mode": "learned", "symbol_count": 16, "held_messages": true, "sender_positions": false}, "1@0.03:87500,2@0.05:87500,3@0.06:87500,random@0.08:87500"], "held_two_symbols": ["mappo_global", {"variant": "meta_map", "report_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "message_mode": "learned", "symbol_count": 2, "held_messages": true}, "1@0.03:87500,2@0.05:87500,3@0.06:87500,random@0.08:87500"], "held_pointing": ["mappo_global", {"variant": "meta_map", "report_slots": 3, "report_source": "memory", "global_critic_state": true, "building_shapes": [[2, 2], [2, 3], [1, 2]], "beta": 0.95, "reignition_cooldown": 15, "building_clearance": 3, "message_mode": "learned", "symbol_count": 10, "held_messages": true, "pointing": true}, "1@0.03:87500,2@0.05:87500,3@0.06:87500,random@0.08:87500"]}

### Contained

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| held_no_position (seeds 7,8,9,10,11) | 95% | 73% | 50% | 47% |
| held_two_symbols (seeds 7,8,9,10,11) | 100% | 84% | 77% | 67% |
| held_pointing (seeds 7,8,9,10,11) | 98% | 83% | 65% | 72% |
| random (reference) | 15% | 5% | 0% | 10% |
| oracle (reference) | 100% | 100% | 100% | 100% |

### Task reward

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| held_no_position (seeds 7,8,9,10,11) | -3.1 | -36.6 | -82.0 | -110.1 |
| held_two_symbols (seeds 7,8,9,10,11) | -1.0 | -21.6 | -41.3 | -63.5 |
| held_pointing (seeds 7,8,9,10,11) | -1.3 | -23.5 | -54.8 | -50.4 |
| random (reference) | -78.0 | -286.9 | -358.9 | -314.6 |
| oracle (reference) | 0.8 | 1.1 | -2.5 | -0.7 |

### Extinguisher back-and-forth

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| held_no_position (seeds 7,8,9,10,11) | 13% | 21% | 25% | 22% |
| held_two_symbols (seeds 7,8,9,10,11) | 10% | 16% | 20% | 20% |
| held_pointing (seeds 7,8,9,10,11) | 8% | 14% | 18% | 17% |
| random (reference) | 14% | 15% | 16% | 15% |
| oracle (reference) | 0% | 1% | 2% | 0% |
