# Learning to Fight Fire Together

COMP 4900I project: can scouts and extinguishers learn to coordinate through short messages and a shared team reward?

## Environment

`fighting_fire_together` wraps the upstream `gym-multigrid` `WildfireEnv`; it reuses the upstream grid, fire propagation, tree states, agent movement, rendering, and episode loop. The current upstream registration is `multigrid-wildfire-v0`.

The wrapper adds the deck's proposed rules:

- Scouts have a wide local view, move quickly, cannot suppress fires, and choose a discrete message each step.
- Extinguishers have a narrower view, move more slowly, and suppress a fire when they enter its cell.
- Scout messages use a shared discrete vocabulary and arrive to extinguishers on the next step. The environment supports multiple scouts and extinguishers.
- The hand-coded message IDs are `0 NO_FIRE`, `1 FIRE_HERE`, then `2–9 FIRE_NORTH`, `FIRE_NORTHEAST`, `FIRE_EAST`, `FIRE_SOUTHEAST`, `FIRE_SOUTH`, `FIRE_SOUTHWEST`, `FIRE_WEST`, and `FIRE_NORTHWEST`. Direction is relative to the scout; the grid convention is x-east and y-south. If multiple fires are visible, `encode_hand_coded_message` selects the nearest by Manhattan distance and maps its signed offset to a compass direction. A receiving policy can combine that direction with the scout's shared coordinates to head toward the fire. The environment does not force a scout to choose the hand-coded message.
- Set `communication_enabled=False` to remove scout message actions and deliver only neutral message observations. This is an explicit no-communication mode, not a special message token.
- Fire spreads according to `alpha`, burns out according to `beta`, and episodes end when fire is out, all forest is lost, or the step limit is reached.
- Buildings are placed as high-value assets; losing one incurs a configurable penalty. Team reward includes forest and building survival, with no spotting bonus.

The base package is pinned to an upstream commit so results do not silently change with its default branch. `make_upstream_baseline()` creates the unmodified environment for comparisons.

## Install and run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m fighting_fire_together
```

Install `.[train]` for the planned PyTorch learners. The upstream source revision is pinned in `pyproject.toml`; record it with experiment metadata.

## Planned comparisons

Use the same environment settings, rollout budget, and seed list for IPPO (no communication), MAPPO (centralized training critic and decentralized execution), MAPPO with hand-coded messages, and MAPPO with learned messages. Compare forest saved, buildings saved, containment steps, and training cost at slow/moderate/fast spread rates. Shuffle scout messages at evaluation to measure whether the team relies on communication. QMIX without messages is an optional additional check. If learned communication stalls, use the documented fallback: hand-coded messages on a smaller map with slower fire.

## Attribution

The base wildfire environment is from [Tran Research Group gym-multigrid](https://github.com/Tran-Research-Group/gym-multigrid), which requests citation of its repository and its upstream predecessor. The project must also disclose AI assistance in its course-required contribution statement. Keep Git author/committer metadata truthful; do not add an AI tool as a human contributor.

## Current scope and limitations

The wrapper implements asymmetric local views, delayed messages, slower extinguisher movement, direct suppression, and building stakes while reusing upstream wildfire dynamics. The learning algorithms, tank refill stretch feature, and full experiment runner remain to be added. The shared-reward environment is a research prototype, not a validated wildfire model.
