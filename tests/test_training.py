import pytest

torch = pytest.importorskip("torch")

from fighting_fire_together.training import _advantages


def test_gae_discounts_later_advantages():
    rollout = {
        "rewards": [0.0, 1.0],
        "values": [0.0, 0.0],
        "next_values": [0.0, 0.0],
        "terminated": [False, True],
        "done": [False, True],
    }
    advantages, returns = _advantages(rollout)
    torch.testing.assert_close(advantages, torch.tensor([0.99 * 0.95, 1.0]))
    torch.testing.assert_close(returns, advantages)


def test_gae_bootstraps_time_limit_but_not_terminal_state():
    for terminated, expected in ((False, 2.98), (True, 1.0)):
        rollout = {
            "rewards": [1.0],
            "values": [0.0],
            "next_values": [2.0],
            "terminated": [terminated],
            "done": [True],
        }
        advantages, _ = _advantages(rollout)
        torch.testing.assert_close(advantages, torch.tensor([expected]))
