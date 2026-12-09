import json

import pytest

from fighting_fire_together.studies import figures

SCENARIOS = ("1@0.03", "2@0.05", "3@0.06", "random@0.08", "2@0.08", "3@0.08", "random@0.1",
             "random3@0.06")
BEHAVIOUR = ("2@0.05", "3@0.06", "2@0.08", "3@0.08", "random3@0.06")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def fake_run(folder, seed, probe):
    """The files figures.py reads, with made-up numbers that differ by seed."""
    share = 0.1 * (seed - 6)
    write(folder / "reeval.json", {"results": {
        s: {"contained_fraction": share, "buildings_saved": 3 * share} for s in SCENARIOS}})
    write(folder / "behaviour.json", {"results": {s: {
        "idle": share, "stale_cells": 100 * share, "attended": share, "backtrack": share}
        for s in BEHAVIOUR}})
    write(folder / "training.json", {"seconds": 3600 * share, "evaluations": [
        {"step": step, "results": {s: {"contained_fraction": share} for s in SCENARIOS[:4]}}
        for step in (87_500, 175_000, 262_500, 350_000)]})
    if probe:
        speaker = {f: {"share": share / 2} for f in ("nearest_fire_region", "own_region")}
        write(folder / "message_probe.json", {"scenarios": {s: {
            "natural": {"contained_fraction": share}, "shuffled": {"contained_fraction": share / 2},
            "speaker": speaker} for s in ("3@0.06", "random3@0.06")}})


@pytest.fixture
def results(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    arms = [figures.arm(a, m) for a, _ in figures.ALGORITHMS for m in figures.MODES]
    arms += [folder for _, folder, _ in figures.HELD_ARMS]
    for arm in arms:
        for seed in figures.SEEDS:
            fake_run(root / f"{arm}_seed{seed}", seed, probe=not arm.startswith("communication"))
    monkeypatch.setattr(figures, "ROOT", root)
    return tmp_path


def test_every_figure_is_drawn_from_the_saved_results(results):
    output = results / "figures"
    figures.main(["--output", str(output)])
    assert sorted(p.name for p in output.glob("*.png")) == [
        "1_learning_curves.png", "2_containment.png", "3_message_effect.png", "4_houses.png",
        "5_behaviour.png", "6_held_ablation.png", "7_message_probe.png", "8_training_time.png"]


def test_scenario_names():
    assert figures.short("3@0.08") == "3 fires\nspread 0.08\n(unseen)"
    assert figures.short("random3@0.06", lines=False) == (
        "3 fires, random tiles, spread 0.06 (random layout)")
    assert figures.short("random@0.1", lines=False) == "1 fire, random tile, spread 0.1 (unseen)"
