"""Output layout: one folder per run, grouped by training budget, with logs alongside.

    outputs/runs/<budget>/<run>/        model.pt, training.json, plots, videos
    outputs/logs/<budget>/<run>.log     console output of the same run
    outputs/figures/<study>/            report figures (studies/figures.py)
    outputs/videos/                     GIFs (studies/videos.py)
    outputs/archive/                    superseded outputs: removed options (runs, code patches),
                                        old GIF sets

A study keeps its runs together: ``outputs/runs/100k/jitter-study/<arm>_seed7``
logs to ``outputs/logs/100k/jitter-study/<arm>_seed7.log``.
"""

from __future__ import annotations

from pathlib import Path

OUTPUTS = Path("outputs")
RUNS = OUTPUTS / "runs"
LOGS = OUTPUTS / "logs"
FIGURES = OUTPUTS / "figures"
VIDEOS = OUTPUTS / "videos"


def budget_label(steps: int) -> str:
    """Folder name for a step budget: 100000 -> "100k"."""
    return f"{steps // 1000}k" if steps >= 1000 and steps % 1000 == 0 else str(steps)


def run_directory(name: str, steps: int) -> Path:
    return RUNS / budget_label(steps) / name


def log_file(run: str | Path) -> Path:
    """The log of a run: mirrored under ``outputs/logs`` for runs under ``outputs/runs``,
    else ``train.log`` inside the run folder."""
    run = Path(run)
    try:
        relative = run.resolve().relative_to(RUNS.resolve())
    except ValueError:
        return run / "train.log"
    return LOGS / relative.parent / f"{relative.name}.log"
