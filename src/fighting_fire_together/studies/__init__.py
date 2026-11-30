"""Experiments behind docs/report_notes.md, one module per study (run with ``python -m``).

| module | report notes | what |
|---|---|---|
| ``diagnostics`` | 2.16-2.17, 4.8 | why extinguishers move back and forth; who answers a report |
| ``jitter`` | 4.8-4.9 | wait-step mask, coverage weight, coordination; IPPO on the same arms |
| ``policy_comparison`` | 4.9 | IPPO vs MAPPO, 3 seeds, 50 test episodes |
| ``meta_map`` | 4.10-4.15 | registry of the size-21 studies (``--study``): cluster reports, IPPO, messages vs targets, critic ablation, intents, work splitting |
| ``reevaluation`` | 4.10-4.15 | final checkpoints on 100 fresh episodes, unseen spread rates, random layouts; paired CIs |
| ``separation`` | 4.14-4.15 | division of labour on the true fire (attended, doubled, away), with random/oracle references |
| ``videos`` | 4.11 | GIFs of the best IPPO vs best MAPPO model on the unseen scenarios |

Run from the repository root (outputs go to ``outputs/``), e.g.
``python -m fighting_fire_together.studies.meta_map --study cluster-study --seeds 7,8``.
"""
