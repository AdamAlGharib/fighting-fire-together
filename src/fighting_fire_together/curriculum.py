"""Curriculum stages: an ignition layout, an optional spread rate, and a step budget."""

from __future__ import annotations

from typing import NamedTuple

from .env import FIRE_STAGES

Scenario = tuple[str | None, float | None]  # (fire stage, spread rate)


def scenario_label(fire_stage: str | None, alpha: float | None) -> str:
    name = "default" if fire_stage is None else fire_stage
    return name if alpha is None else f"{name}@{alpha:g}"


def parse_scenario(text: str) -> Scenario:
    """Parse "<stage>[@alpha]", e.g. "2@0.05" or "random"."""
    stage, _, alpha = text.strip().partition("@")
    if stage not in FIRE_STAGES:
        raise ValueError(f"unknown fire stage {stage!r}; expected one of {FIRE_STAGES}")
    if not alpha:
        return stage, None
    try:
        value = float(alpha)
    except ValueError:
        raise ValueError(f"bad spread rate {alpha!r}") from None
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"spread rate {value} is outside [0, 1]")
    return stage, value


class Stage(NamedTuple):
    fire_stage: str | None
    alpha: float | None
    steps: int

    @property
    def scenario(self) -> Scenario:
        return self.fire_stage, self.alpha

    @property
    def label(self) -> str:
        return scenario_label(self.fire_stage, self.alpha)


def parse_curriculum(text: str) -> list[Stage]:
    """Parse "1@0.03:20000,2@0.05:20000,random:20000" into stages."""
    curriculum = []
    for part in text.split(","):
        scenario, _, steps = part.strip().partition(":")
        if not steps.isdigit() or int(steps) < 1:
            raise ValueError(f"bad curriculum entry {part!r}; expected <stage>[@alpha]:<steps>")
        curriculum.append(Stage(*parse_scenario(scenario), int(steps)))
    return curriculum
