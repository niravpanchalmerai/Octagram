"""Reference answers. Try flow.py first; the point is that you can explain every line."""
import torch


def sample_tau(n, generator=None):
    return 0.999 * torch.rand(n, generator=generator) ** (1 / 1.5) + 0.001


def training_pair(x, noise, tau):
    t = tau[:, None, None]                    # [B] -> [B, 1, 1] so it broadcasts over H and D
    return t * noise + (1 - t) * x, noise - x


def flow_loss(v, u, mask):
    m = mask[:, :, None].to(v.dtype)
    return ((v - u) ** 2 * m).sum() / (m.sum() * v.shape[-1])


@torch.no_grad()
def euler_sample(velocity, noise, steps):
    x, dt = noise, 1 / steps
    for k in range(steps):
        tau = torch.full((x.shape[0],), 1 - k * dt, device=x.device)
        x = x - dt * velocity(x, tau)
    return x
