"""YOUR FILE. A transformer that predicts the flow velocity. Five TODOs, in order; test after each one.

    uv run python lesson02/test_head.py

Shapes: B = batch, T = tokens, W = width, H = steps in a chunk (16), D = action dimensions (16).
The sequence always looks like this (T = 18):

    [ block | state | action step 1 | action step 2 | ... | action step 16 ]
      `-- prefix --'  `------------------- actions ------------------------'

Layers are created for you in each __init__. You write what happens to the data.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def time_embedding(tau, dim, min_period=4e-3, max_period=4.0):
    """tau: [B] -> [B, dim]. Describe one number with many waves, slow ones and fast ones.

    1. dim // 2 periods, spaced evenly on a LOG scale from min_period to max_period.
       With f = torch.linspace(0, 1, dim // 2, device=tau.device):  period = min * (max / min) ** f
    2. angle = 2 * pi * tau / period, shape [B, dim // 2]
    3. all the sines, then all the cosines, joined on the last dimension
    """
    raise NotImplementedError("TODO 1")


def make_mask(n_prefix, n_action):
    """[T, T] booleans, T = n_prefix + n_action. mask[i, j] = True means token i MAY LOOK AT token j.

    Prefix tokens look at prefix tokens only. Action tokens look at everything.
    """
    raise NotImplementedError("TODO 2")


def attention(q, k, v, mask):
    """q, k, v: [B, heads, T, w]; mask: [T, T]. Returns [B, heads, T, w].

    1. scores = how well each query matches each key: a dot product, divided by sqrt(w)
    2. where the mask is False, set the score to -infinity (masked_fill)
    3. softmax, so each ROW of weights sums to 1 (which dim is that?)
    4. use the weights to mix the values
    Write it with @ and softmax. Don't call F.scaled_dot_product_attention; the test compares you to it.
    """
    raise NotImplementedError("TODO 3")


class Block(nn.Module):
    """One transformer layer: tokens exchange information (attention), then each thinks alone (MLP)."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.q, self.k, self.v = nn.Linear(width, width), nn.Linear(width, width), nn.Linear(width, width)
        self.proj = nn.Linear(width, width)
        self.fc1, self.fc2 = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, x, mask):
        """x: [B, T, W] -> [B, T, W].

        1. h = norm1(x), then make q, k and v from h
        2. split each into heads: [B, T, W] -> [B, T, heads, W // heads] -> [B, heads, T, W // heads]
           (.view first, then .transpose(1, 2); going straight to the last shape scrambles the tokens)
        3. attention, undo the split, self.proj, and ADD the result to x
        4. norm2, fc1, F.gelu, fc2, and ADD that to x as well
        """
        raise NotImplementedError("TODO 4")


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
        """block [B, 3], state [B, D], x_tau [B, H, D], tau [B] -> velocity [B, H, D].

        1. prefix [B, 2, W]: one token from block_in(block), one from state_in(state)
        2. action tokens [B, H, W]: join action_in(x_tau) with the time embedding (width self.width,
           repeated for all H steps) on the last dimension, pass through action_time, add action_pos
        3. put prefix and actions in one sequence and run every block with self.mask
        4. keep only the action tokens, then self.norm and self.out
        """
        raise NotImplementedError("TODO 5")
