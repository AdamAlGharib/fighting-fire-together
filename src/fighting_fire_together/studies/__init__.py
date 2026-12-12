"""Experiments behind docs/report_notes.md, one module per study (run with ``python -m``).

| module | report notes | what |
|---|---|---|
| ``jitter`` | 4.8-4.9 | training fixes on the old setup: wait-step mask, coverage weight, coordination; IPPO |
| ``meta_map`` | 4.10-4.21 | registry of the size-21 studies (``--study``), in project order; ``FINAL_ENV``, ``FINAL_SETUP`` |
| ``fire_dynamics`` | 4.18 | fire calibration: burn-out rate and re-ignition cooldown, random/oracle/model |
| ``reevaluation`` | 4.10-4.20 | what happened: 100 fresh episodes, unseen spread rates, random layouts; contained, houses saved, paired CIs |
| ``behaviour`` | 4.14-4.20 | how the team behaved: scouts, extinguishers and houses on the same episodes, with references |
| ``videos`` | 4.11 | GIFs of the best IPPO vs best MAPPO model on the unseen scenarios |
| ``communication_pilot`` | 4.21 | short matched run of the message modes, with a message-shuffle test |
| ``message_probe`` | 4.21 | do learned symbols carry fire information (speaker), and are they used (shuffle test)? |
| ``figures`` | 4.21 | PNG figures of the communication study from the saved results (no training) |
| ``seed_ranking`` | 4.21 | best and worst training seed of every arm of a study, from the re-evaluation |
| ``side_by_side`` | 4.21 | GIFs of the best IPPO, MAPPO and QMIX models on the same episodes, panels in step |
| ``report_figures`` | 4.21 | report figures that need models to play: the environment, one episode hand-coded vs learned |

Run from the repository root (outputs go to ``outputs/``), e.g.
``python -m fighting_fire_together.studies.meta_map --study cluster-study --seeds 7,8``.
"""
