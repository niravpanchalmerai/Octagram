"""Each test catches one real bug.

    uv run python lesson02/test_head.py              tests your head.py
    uv run python lesson02/test_head.py --solution   tests solution.py
"""
import importlib
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as TF

sys.path.insert(0, str(Path(__file__).parent))
if "--solution" in sys.argv:
    os.environ["SOLUTION"] = "1"
M = importlib.import_module("solution" if os.environ.get("SOLUTION") else "head")
B, H, D = 4, 16, 16


def inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    return r(B, 3), r(B, D), r(B, H, D), torch.rand(B, generator=g)


def small_head():
    torch.manual_seed(0)
    return M.ActionHead(width=48, layers=2, heads=4)


def last_layer_tokens(head, *x):
    """All 18 tokens as they leave the last block."""
    seen = []
    hook = head.blocks[-1].register_forward_hook(lambda m, i, o: seen.append(o))
    with torch.no_grad():
        head(*x)
    hook.remove()
    return seen[0]


def test_1_time_embedding():
    """Slowest wave has period 4 and fastest 0.004, so tau = 1 is a quarter turn and 250 whole turns."""
    e = M.time_embedding(torch.tensor([0.0, 1.0, 0.501, 0.5]), 64)
    assert e.shape == (4, 64)
    assert torch.allclose(e[0], torch.cat([torch.zeros(32), torch.ones(32)]))      # sines, then cosines
    assert torch.allclose(e[1, [0, 31, 32, 63]], torch.tensor([0.0, 1.0, 1.0, 0.0]), atol=1e-3)
    assert (e[2] - e[3]).abs().max() > 0.5                                         # nearby times look different


def test_2_mask():
    want = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1]]).bool()
    got = M.make_mask(2, 3)
    assert got.dtype == torch.bool and torch.equal(got, want), f"rows look, columns are looked at. Yours:\n{got.int()}"


def test_3_attention_matches_pytorch():
    """Catches a missing sqrt, softmax over the wrong dimension and an inverted mask."""
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, 4, 5, 8, generator=g) for _ in range(3))
    mask = torch.ones(5, 5).tril().bool()
    assert torch.allclose(M.attention(q, k, v, mask), TF.scaled_dot_product_attention(q, k, v, attn_mask=mask), atol=1e-5)


def test_4_block_matches_reference():
    """Catches scrambled heads, a missing residual and a missing norm."""
    torch.manual_seed(0)
    b, x, mask = M.Block(48, 4), torch.randn(2, 5, 48), torch.ones(5, 5).tril().bool()
    h = b.norm1(x)
    q, k, v = (f(h).unflatten(-1, (4, 12)).movedim(2, 1) for f in (b.q, b.k, b.v))
    y = x + b.proj(TF.scaled_dot_product_attention(q, k, v, attn_mask=mask).movedim(1, 2).flatten(2))
    y = y + b.fc2(TF.gelu(b.fc1(b.norm2(y))))
    assert torch.allclose(b(x, mask), y, atol=1e-5)


def test_5_prefix_never_sees_the_actions():
    """The mask-leak test. Change the noisy actions: no prefix token may move, in any layer."""
    head, (block, state, x, tau) = small_head(), inputs()
    a = last_layer_tokens(head, block, state, x, tau)
    b = last_layer_tokens(head, block, state, x + 5, 1 - tau)
    assert a.shape == (B, 2 + H, 48)
    assert torch.equal(a[:, :2], b[:, :2]), "a prefix token changed when only the actions changed"
    assert not torch.allclose(a[:, 2:], b[:, 2:])


def test_5_actions_see_everything():
    """Every action step must react to the block, the state, tau, and every other action step."""
    head, (block, state, x, tau) = small_head(), inputs()
    with torch.no_grad():
        v = head(block, state, x, tau)
        assert v.shape == (B, H, D)
        last = x.clone()
        last[:, -1] += 1
        changed = dict(block=head(block + 1, state, x, tau), state=head(block, state + 1, x, tau),
                       tau=head(block, state, x, tau * 0.5), last_step=head(block, state, last, tau))
    for name, w in changed.items():
        assert ((w - v).abs().amax(-1) > 1e-6).all(), f"some action steps ignore {name}"


def test_5_steps_have_an_order():
    """With identical content, two steps can differ only through action_pos."""
    head, (block, state, x, tau) = small_head(), inputs()
    with torch.no_grad():
        v = head(block, state, x[:, :1].expand(-1, H, -1), tau)
    assert not torch.allclose(v[:, 0], v[:, 1], atol=1e-4), "did you add action_pos?"


def test_5_every_weight_learns():
    """Catches a layer that was created but never used."""
    head = small_head()
    head(*inputs()).square().mean().backward()
    unused = [n for n, p in head.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert not unused, f"no gradient reaches {unused}"


if __name__ == "__main__":
    import pytest
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"   # a sourced ROS install adds plugins that crash here
    sys.exit(pytest.main([__file__, "-q", "--tb=line", "-p", "no:cacheprovider"]))
