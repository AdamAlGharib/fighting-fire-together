# Learning to Fight Fire Together

COMP 4900I project: can scouts and extinguishers learn to coordinate through short messages and a shared team reward?

## Environment

`fighting_fire_together` wraps the upstream `gym-multigrid` `WildfireEnv`; it reuses the upstream grid, fire propagation, tree states, agent movement, rendering, and episode loop. The current upstream registration is `multigrid-wildfire-v0`.

The wrapper adds the deck's proposed rules:

- Scouts have a wide local view, move quickly, cannot suppress fires, and choose a discrete message each step.
- Extinguishers have a narrower view, move more slowly, and suppress a fire when they enter its cell.
- Messages arrive to extinguishers on the next step. The environment supports multiple scouts and extinguishers.
- Fire spreads according to `alpha`, burns out according to `beta`, and episodes end when fire is out, all forest is lost, or the step limit is reached.
- Buildings are placed as high-value assets; losing one incurs a configurable penalty. Team reward includes forest and building survival, with no spotting bonus.

The base package is pinned to an upstream commit so results do not silently change with its default branch. `make_upstream_baseline()` creates the unmodified environment for comparisons.

## Install and run

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -e '.[dev,train]'
python -m fighting_fire_together
```

The `train` extra is needed because the upstream environment imports PyTorch during startup. The upstream source revision is pinned in `pyproject.toml`; record it with experiment metadata.

## Baselines

The proposal's baseline is IPPO on the upstream environment and on the modified environment with communication disabled. Random and greedy policies provide reference points. Evaluation saves per-episode reward, forest saved, buildings saved where applicable, containment steps, and the seed/configuration used.

Run the reference policies with matching seeds:

```bash
python -m fighting_fire_together.evaluation --environment upstream --policy random --seeds 0 1 2 3 4 --output outputs/upstream-random.json
python -m fighting_fire_together.evaluation --environment upstream --policy greedy --seeds 0 1 2 3 4 --output outputs/upstream-greedy.json
python -m fighting_fire_together.evaluation --environment modified --policy random --seeds 0 1 2 3 4 --output outputs/modified-random.json
python -m fighting_fire_together.evaluation --environment modified --policy greedy --seeds 0 1 2 3 4 --output outputs/modified-greedy.json
```

Train IPPO (one independent actor-critic per agent), then evaluate its checkpoint on held-out seeds:

```bash
python -m fighting_fire_together.training --environment upstream --timesteps 100000 --seed 0 --output outputs/ippo-upstream.json
python -m fighting_fire_together.evaluation --environment upstream --policy ippo --checkpoint outputs/ippo-upstream.pt --seeds 100 101 102 103 104 --output outputs/upstream-ippo.json
python -m fighting_fire_together.training --environment modified --timesteps 100000 --seed 0 --output outputs/ippo-modified.json
python -m fighting_fire_together.evaluation --environment modified --policy ippo --checkpoint outputs/ippo-modified.pt --seeds 100 101 102 103 104 --output outputs/modified-ippo.json
```

Match map size, spread settings, step limits, and agent counts when comparing runs; use `--alpha` to test different fire-spread rates. Training may exceed the requested timestep budget by up to one episode. MAPPO and QMIX are future work; this baseline code does not implement them yet.

## Attribution

The base wildfire environment is from [Tran Research Group gym-multigrid](https://github.com/Tran-Research-Group/gym-multigrid), which requests citation of its repository and its upstream predecessor. The project must also disclose AI assistance in its course-required contribution statement. Keep Git author/committer metadata truthful; do not add an AI tool as a human contributor.

## Current scope and limitations

The wrapper implements asymmetric local views, delayed messages, slower extinguisher movement, direct suppression, and building stakes while reusing upstream wildfire dynamics. Random/greedy evaluation and an IPPO training path are included. MAPPO, learned or hand-coded communication strategies, the tank refill stretch feature, and larger-scale experiment orchestration remain future work. The shared-reward environment is a research prototype, not a validated wildfire model.
