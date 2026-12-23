"""Reference answers. Try head.py first; the point is that you can explain every line."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def time_embedding(tau, dim, min_period=4e-3, max_period=4.0):
    period = min_period * (max_period / min_period) ** torch.linspace(0, 1, dim // 2, device=tau.device)
    angle = 2 * math.pi * tau[:, None] / period            # [B, 1] / [dim/2] -> [B, dim/2]
    return torch.cat([angle.sin(), angle.cos()], dim=-1)


def make_mask(n_prefix, n_action):
    mask = torch.ones(n_prefix + n_action, n_prefix + n_action, dtype=torch.bool)
    mask[:n_prefix, n_prefix:] = False                     # rows look, columns are looked at
    return mask


def attention(q, k, v, mask):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    scores = scores.masked_fill(~mask, -torch.inf)
    return scores.softmax(dim=-1) @ v


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.q, self.k, self.v = nn.Linear(width, width), nn.Linear(width, width), nn.Linear(width, width)
        self.proj = nn.Linear(width, width)
        self.fc1, self.fc2 = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, x, mask):
        B, T, W = x.shape
        split = lambda z: z.view(B, T, self.heads, W // self.heads).transpose(1, 2)
        h = self.norm1(x)
        a = attention(split(self.q(h)), split(self.k(h)), split(self.v(h)), mask)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, W))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class ActionHead(nn.Module):
    def __init__(self, block_dim=3, dim=16, steps=16, width=192, layers=4, heads=6):
        super().__init__()
        self.width = width
        self.block_in, self.state_in = nn.Linear(block_dim, width), nn.Linear(dim, width)
        self.action_in = nn.Linear(dim, width)
        self.action_time = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.action_pos = nn.Parameter(torch.randn(1, steps, width) * 0.02)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm, self.out = nn.LayerNorm(width), nn.Linear(width, dim)
        self.register_buffer("mask", make_mask(2, steps), persistent=False)

    def forward(self, block, state, x_tau, tau):
        prefix = torch.stack([self.block_in(block), self.state_in(state)], dim=1)
        t = time_embedding(tau, self.width)[:, None].expand(-1, x_tau.shape[1], -1)
        actions = self.action_time(torch.cat([self.action_in(x_tau), t], dim=-1)) + self.action_pos
        x = torch.cat([prefix, actions], dim=1)
        for blk in self.blocks:
            x = blk(x, self.mask)
        return self.out(self.norm(x[:, prefix.shape[1]:]))
