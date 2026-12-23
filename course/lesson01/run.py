"""Lesson 1 experiment: a block sits in front of Maven, within reach of both hands. In the demos a
coin decides which arm goes. Same data and same size of network, trained two ways:

    regression     block + state -> the chunk             (mean squared error)
    flow matching  block + state + noisy chunk + tau -> velocity

    uv run python lesson01/run.py              uses your flow.py
    uv run python lesson01/run.py --solution   uses solution.py

Kinematics only: "success" means a hand gets there, not that it grasps anything.
"""
import argparse
import copy
import importlib
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from robot import ARM_SLICE, DIM, GRIP, HOME, SIDES, Maven  # noqa: E402

H, NEAR = 16, 0.03                                 # steps per chunk; "arrived" = within 3 cm


def make_demos(robot, n, seed):
    """obs [n, 19] = block xyz + 16-D state;  act [n, H, 16] = absolute pose targets."""
    g = np.random.default_rng(seed)
    obs, act, sides = [], [], []
    s = np.linspace(0, 1, H + 1)[1:]
    ease = 10 * s**3 - 15 * s**4 + 6 * s**5        # minimum-jerk: starts and stops gently
    while len(obs) < n:
        block = g.uniform([0.40, -0.06, 0.08], [0.52, 0.06, 0.25])
        start = HOME.copy()
        start[:14] = np.clip(g.normal(0, 0.03, 14), robot.low, robot.high)
        side = SIDES[g.integers(2)]                # the coin. The model never sees it.
        goal = robot.reach(side, block, start)
        if goal is None:
            continue
        chunk = start + ease[:, None] * (goal - start)
        chunk[-3:, GRIP[side]] = 0                 # close the gripper that went
        obs.append(np.concatenate([block, start]))
        act.append(chunk)
        sides.append(side)
    return np.array(obs, np.float32), np.array(act, np.float32), sides


class Net(nn.Module):
    """An MLP. flow=True adds the noisy chunk and tau as inputs; nothing else differs."""

    def __init__(self, n_obs, flow, width=768):
        super().__init__()
        self.flow = flow
        n_in = n_obs + (H * DIM + 64 if flow else 0)
        self.net = nn.Sequential(nn.Linear(n_in, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, H * DIM))
        self.register_buffer("freq", 2 * math.pi / (4e-3 * 1000 ** torch.linspace(0, 1, 32)))

    def forward(self, obs, x=None, tau=None):
        if self.flow:
            angle = tau[:, None] * self.freq       # tau as sines and cosines at many speeds
            obs = torch.cat([obs, x.flatten(1), angle.sin(), angle.cos()], 1)
        return self.net(obs).view(-1, H, DIM)


def train(net, loss_fn, obs, act, steps, dev, val):
    """Leaves `net` at its best checkpoint on the validation scenes."""
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g, t0, total, every = torch.Generator(dev).manual_seed(0), time.time(), 0.0, steps // 32
    best, best_step, weights = math.inf, 0, None
    for i in range(1, steps + 1):
        idx = torch.randint(len(obs), (256,), device=dev, generator=g)
        loss = loss_fn(net, obs[idx], act[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        total += loss.detach()
        if i % every == 0:
            with torch.no_grad():
                v = loss_fn(net, *val).item()
            if not math.isfinite(v):
                raise SystemExit(f"    step {i}: validation loss is {v}. Run lesson01/test_flow.py to find the function at fault.")
            if v < best:
                best, best_step, weights = v, i, copy.deepcopy(net.state_dict())
            if i % (every * 4) == 0 or i == every:
                print(f"    step {i:5d}  training loss {total.item() / every:.4f}   validation loss {v:.4f}")
            total = 0.0
    net.load_state_dict(weights)
    print(f"    {time.time() - t0:.0f} s; keeping step {best_step}, validation loss {best:.4f}")


def score(robot, obs, chunks):
    """Forward kinematics on the last step of every chunk: which hands arrived at the block?"""
    dist = []
    for o, c in zip(obs, chunks):
        hands = robot.hands(c[-1])
        dist.append([np.linalg.norm(hands[s] - o[:3]) for s in SIDES])
    dist = np.array(dist)
    near = dist < NEAR
    left, right = near[:, 0] & ~near[:, 1], near[:, 1] & ~near[:, 0]
    return dict(one_hand_arrives=float((left | right).mean()), left=float(left.mean()), right=float(right.mean()),
                both_arrive=float(near.all(1).mean()), closest_hand_cm=float(100 * np.median(dist.min(1))))


def draw(robot, block, state, samples, path):
    """Top view of every sampled chunk for ONE scene, as traced by both hands."""
    fig, axes = plt.subplots(1, len(samples), figsize=(5.2 * len(samples), 2.6), sharex=True, sharey=True)
    for ax, (name, chunks) in zip(axes, samples.items()):
        for c in chunks:
            path3 = [robot.hands(a) for a in np.concatenate([state[None], c])]
            for s, colour in zip(SIDES, ("#2a6fbb", "#c8553d")):
                p = np.array([q[s] for q in path3])
                ax.plot(p[:, 1], p[:, 0], color=colour, alpha=0.5, lw=1.2, label=f"{s} hand")
        ax.add_patch(plt.Circle((block[1], block[0]), NEAR, color="#444", alpha=0.35))
        ax.set_title(name)
        ax.set_xlabel("y, metres (Maven's left is on the left)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("x, metres forward")
    axes[0].set_xlim(0.32, -0.32)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h[:2], l[:2], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.06))
    fig.savefig(path, dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--solution", action="store_true")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--demos", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    F = importlib.import_module("solution" if a.solution else "flow")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    robot = Maven()

    print(f"making {a.demos} demos with inverse kinematics ...")
    obs, act, _ = make_demos(robot, a.demos, a.seed)
    v_obs, v_act, _ = make_demos(robot, 2000, a.seed + 10_000)      # validation: picks the checkpoint
    t_obs, t_act, _ = make_demos(robot, 500, a.seed + 20_000)       # test: scored once, at the end

    # Normalise with TRAINING statistics only. Constant channels keep a scale of 1.
    norm = lambda z: (z.mean(0), np.where(z.std(0) < 1e-4, 1, z.std(0)).astype(np.float32))
    (om, os_), (am, as_) = norm(obs), norm(act.reshape(-1, DIM))
    T = lambda z: torch.tensor(z, device=dev)
    O, A, TO = T((obs - om) / os_), T((act - am) / as_), T((t_obs - om) / os_)
    VAL = T((v_obs - om) / os_), T((v_act - am) / as_)
    back = lambda z: z.cpu().numpy() * as_ + am    # model units -> radians

    def flow_objective(net, o, x):
        noise, tau = torch.randn_like(x), F.sample_tau(len(x)).to(dev)
        x_tau, u = F.training_pair(x, noise, tau)
        return F.flow_loss(net(o, x_tau, tau), u, torch.ones(x.shape[:2], device=dev))

    reg, flow = Net(19, False).to(dev), Net(19, True).to(dev)
    print("regression")
    train(reg, lambda n, o, x: ((n(o) - x) ** 2).mean(), O, A, a.steps, dev, VAL)
    print("flow matching")
    train(flow, flow_objective, O, A, a.steps, dev, VAL)

    def sample(o, steps, seed=1):
        noise = torch.randn(len(o), H, DIM, device=dev, generator=torch.Generator(dev).manual_seed(seed))
        return back(F.euler_sample(lambda x, tau: flow(o, x, tau), noise, steps))

    with torch.no_grad():
        reg_chunks = back(reg(TO))
    results = {"demonstrations": score(robot, t_obs, t_act), "regression": score(robot, t_obs, reg_chunks)}
    for k in (1, 2, 5, 10, 50):
        results[f"flow, {k} steps"] = score(robot, t_obs, sample(TO, k))
    print(f"\n{'':18s}{'one hand arrives':>18s}{'left':>8s}{'right':>8s}{'both':>8s}{'closest hand':>15s}")
    for name, r in results.items():
        print(f"{name:18s}{r['one_hand_arrives']:18.1%}{r['left']:8.1%}{r['right']:8.1%}{r['both_arrive']:8.1%}"
              f"{r['closest_hand_cm']:12.1f} cm")

    out = HERE / "out"
    out.mkdir(exist_ok=True)
    (out / f"results-seed{a.seed}.json").write_text(json.dumps(dict(vars(a), results=results), indent=2) + "\n")
    i = int(np.argmin(np.abs(t_obs[:, 1])))        # a block almost exactly in the middle
    one = TO[i:i + 1].repeat(30, 1)
    draw(robot, t_obs[i, :3], t_obs[i, 3:], {"regression": reg_chunks[i:i + 1], "flow matching, 30 samples": sample(one, 10)},
         out / f"one-scene-seed{a.seed}.png")
    print(f"\npicture: {out / f'one-scene-seed{a.seed}.png'}")
