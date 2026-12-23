"""YOUR FILE. Four small functions are the whole of flow matching. Fill in each TODO.

Convention for the whole course (same as open-pi's model code):
    tau = 1  is pure noise,   tau = 0  is a clean action chunk.
Beware: open-pi's toy.py and section D03 of your Guide.md use the opposite convention.

Shapes: B = batch, H = steps in a chunk, D = action dimensions (16 for Maven).
Check yourself with:   uv run python lesson01/test_flow.py
"""
import torch


def sample_tau(n, generator=None):
    """n random training times, shape [n], drawn as  tau = 0.999 * Beta(1.5, 1) + 0.001.

    Trick: if U is uniform on [0, 1], then U ** (1 / a) is a draw from Beta(a, 1).
    """
    raise NotImplementedError("TODO 1")


def training_pair(x, noise, tau):
    """x, noise: [B, H, D]; tau: [B].  Returns (x_tau, u), both [B, H, D].

    x_tau: the point a fraction tau of the way along the straight line from x to noise.
    u:     the velocity along that line, d(x_tau)/d(tau). Differentiate your own x_tau.
    """
    raise NotImplementedError("TODO 2")


def flow_loss(v, u, mask):
    """Mean squared error between predicted v and target u over REAL steps only.

    v, u: [B, H, D]; mask: [B, H], 1 = real step, 0 = padding past the end of the episode.
    Sum the error over real entries, then divide by how many real entries there are.
    """
    raise NotImplementedError("TODO 3")


@torch.no_grad()
def euler_sample(velocity, noise, steps):
    """Start at noise (tau = 1) and walk to tau = 0 in `steps` equal Euler steps.

    velocity(x, tau) takes x [B, H, D] and tau [B], and returns d(x)/d(tau).
    Think about the sign: tau is going DOWN.
    """
    raise NotImplementedError("TODO 4")
