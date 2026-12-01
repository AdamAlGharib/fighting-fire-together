"""Rectangular houses and house-threat reports (house-protection, report notes 4.17)."""

import numpy as np
import pytest

from fighting_fire_together.env import BURNING, BURNT, HEALTHY, STILL, make_env

SHAPES = [(2, 2), (2, 3), (1, 2)]


def make(**options):
    return make_env(size=15, fire_stage="3", alpha=0.0, random_spawn=True, **options)


def set_fire(env, burning=(), burnt=()):
    for tree in env.upstream.unburnt_trees:
        x, y = map(int, tree.pos)
        state = BURNING if (x, y) in burning else BURNT if (x, y) in burnt else HEALTHY
        env._set_tree_state(x, y, state)
    env.upstream.trees_on_fire = len(burning)


def test_default_buildings_are_single_tiles_as_before():
    env = make()
    try:
        env.reset(seed=0)
        assert len(env.buildings) == 3 and all(len(b) == 1 for b in env.buildings)
        assert env.building_positions == set().union(*env.buildings)
    finally:
        env.close()


def test_rectangular_buildings_have_their_shapes_and_keep_clear_of_fire_and_each_other():
    env = make(building_shapes=SHAPES)
    try:
        for seed in range(3):
            env.reset(seed=seed)
            assert sorted(len(b) for b in env.buildings) == [2, 4, 6]
            for building, (w, h) in zip(env.buildings, SHAPES, strict=True):
                xs, ys = zip(*building, strict=True)
                assert (max(xs) - min(xs) + 1, max(ys) - min(ys) + 1) == (w, h)
                assert all(1 <= x <= env.size - 2 and 1 <= y <= env.size - 2 for x, y in building)
            assert not env.building_positions & set(env._fixed_ignitions)
            for i, a in enumerate(env.buildings):  # One-tile gap between buildings.
                for b in env.buildings[i + 1:]:
                    assert min(max(abs(ax - bx), abs(ay - by)) for ax, ay in a for bx, by in b) >= 2
            agents = {env.agent_position(i) for i in range(env.agent_count)}
            assert not agents & env.building_positions
        with pytest.raises(ValueError):
            make(building_shapes=[(0, 2)])
    finally:
        env.close()


def chebyshev(tiles_a, tiles_b):
    return min(max(abs(ax - bx), abs(ay - by)) for ax, ay in tiles_a for bx, by in tiles_b)


@pytest.mark.parametrize("shapes", [None, SHAPES])
def test_building_clearance_keeps_houses_away_from_fire_starts_and_each_other(shapes):
    c = 3
    for stage in ("3", "random3"):
        env = make_env(size=21, fire_stage=stage, alpha=0.0, random_spawn=True,
                       building_shapes=shapes, building_clearance=c)
        try:
            for seed in range(5):
                env.reset(seed=seed)
                starts = [(int(x), int(y)) for y, x in np.argwhere(env.tree_states() == BURNING)]
                assert chebyshev(env.building_positions, starts) >= c
                if stage == "3":
                    assert chebyshev(env.building_positions, env._fixed_ignitions) >= c
                for i, a in enumerate(env.buildings):
                    for b in env.buildings[i + 1:]:
                        assert chebyshev(a, b) > c  # A gap of at least c tiles.
        finally:
            env.close()


def test_building_clearance_rejects_values_below_one():
    with pytest.raises(ValueError):
        make(building_clearance=0)


def test_a_house_is_lost_once_any_of_its_tiles_burns():
    env = make(building_shapes=SHAPES)
    try:
        env.reset(seed=0)
        big = max(env.buildings, key=len)
        corner = sorted(big)[0]
        set_fire(env, burnt={corner}, burning={(1, 1)})
        moves = {str(i): STILL for i in range(env.agent_count)}
        *_, info = env.step(env.joint_action(moves))
        assert info["0"]["buildings_saved"] == 2  # One burnt tile loses the whole six-tile house.
    finally:
        env.close()


def test_threat_reports_and_weighted_targets():
    options = {"variant": "clusters", "report_source": "view", "size": 15, "fire_stage": "1",
               "alpha": 0.0, "random_spawn": True, "building_shapes": SHAPES}
    env = make_env(**options, threat_reports=True, threat_weight=2.0)
    plain = make_env(**options)
    try:
        for e in (env, plain):
            e.reset(seed=0)
        bx, by = sorted(env.buildings[0])[0]
        assert env.threat(bx, by) == 1.0
        d = min(max(abs(1 - x), abs(1 - y)) for x, y in env.building_positions)
        assert env.threat(1, 1) == pytest.approx(1 / (1 + d)) and d >= 1
        messages = np.asarray([[1, bx, by, 9], [0, 0, 0, 0], [0, 0, 0, 0]])
        features = env.report_features(messages)
        assert features.shape == (3, 2) and features[0].tolist() == [1.0, 1.0] and not features[1].any()
        assert plain.report_features(messages).shape == (3, 1)  # Unchanged without the option.
        # A one-fire cluster on a building counts 1 + 2 * 1 = 3 times as a coverage target.
        for e in (env, plain):
            e.upstream.agents[e.scout_count].pos = np.asarray((bx, by))
            set_fire(e, burning={(bx, by)})
        assert len(env.coverage_targets()) == 3 and len(plain.coverage_targets()) == 1
    finally:
        env.close()
        plain.close()
