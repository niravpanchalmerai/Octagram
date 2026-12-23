"""Each test catches one real bug.

    uv run python lesson01/test_flow.py              tests your flow.py
    uv run python lesson01/test_flow.py --solution   tests solution.py
"""
import importlib
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
if "--solution" in sys.argv:
    os.environ["SOLUTION"] = "1"
F = importlib.import_module("solution" if os.environ.get("SOLUTION") else "flow")
B, H, D = 64, 16, 16


def data():
    g = torch.Generator().manual_seed(0)
    return torch.randn(B, H, D, generator=g) * 0.3 + 1, torch.randn(B, H, D, generator=g)


def test_tau_range_and_mean():
    t = F.sample_tau(200_000, torch.Generator().manual_seed(0))
    assert t.shape == (200_000,) and t.min() >= 0.001 and t.max() <= 1.0
    assert abs(t.mean().item() - 0.6004) < 0.005      # Beta(1.5, 1) has mean 0.6: more noise than data


def test_endpoints():
    """Catches the flipped-time bug: tau = 0 must be data and tau = 1 must be noise."""
    x, n = data()
    assert torch.allclose(F.training_pair(x, n, torch.zeros(B))[0], x)
    assert torch.allclose(F.training_pair(x, n, torch.ones(B))[0], n)


def test_target_is_the_derivative():
    """Catches a sign error: u must match the actual slope of your own x_tau."""
    x, n = data()
    tau, eps = torch.full((B,), 0.4), 0.1
    a, u = F.training_pair(x, n, tau)
    b, _ = F.training_pair(x, n, tau + eps)
    assert torch.allclose((b - a) / eps, u, atol=1e-4)


def test_padding_is_ignored():
    """Catches padding leaking into the loss, or being divided by."""
    x, n = data()
    mask = torch.ones(B, H)
    mask[:, 10:] = 0
    bad = x.clone()
    bad[:, 10:] += 1000
    assert torch.allclose(F.flow_loss(bad, n, mask), F.flow_loss(x[:, :10], n[:, :10], mask[:, :10]))


def test_perfect_velocity_recovers_the_data():
    """Catches a sampler that walks the wrong way. The path is straight, so any step count works."""
    x, n = data()
    for steps in (1, 4, 10):
        assert torch.allclose(F.euler_sample(lambda z, t: n - x, n, steps), x, atol=1e-4)


def test_sampler_passes_the_right_times():
    seen = []
    F.euler_sample(lambda z, t: (seen.append(t[0].item()), torch.zeros_like(z))[1], torch.zeros(2, H, D), 4)
    assert torch.allclose(torch.tensor(seen), torch.tensor([1.0, 0.75, 0.5, 0.25]))


if __name__ == "__main__":
    import pytest
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"   # a sourced ROS install adds plugins that crash here
    sys.exit(pytest.main([__file__, "-q", "--tb=line", "-p", "no:cacheprovider"]))
