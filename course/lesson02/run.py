"""Lesson 2 experiment: lesson 1's data, sampler and loss, with the network swapped.

    MLP          lesson 1's network: everything flattened into one long vector
    transformer  your ActionHead: one token per thing, similar number of weights

    uv run python lesson02/run.py                       uses your head.py and your lesson01/flow.py
    uv run python lesson02/run.py --solution            uses both reference solutions
    uv run python lesson02/run.py --without positions   removes one part and trains again (or: time)

Kinematics only: "arrives" means a hand gets within 3 cm, not that it grasps anything.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


L1 = load("lesson01_run", HERE.parent / "lesson01" / "run.py")
from robot import DIM, GRIP, SIDES, Maven  # noqa: E402  (lesson01/run.py puts the course folder on the path)

H = L1.H


class Wrapped(nn.Module):
    """Gives ActionHead the same call as lesson 1's MLP, and can take one part away."""

    def __init__(self, head, without):
        super().__init__()
        self.head, self.without = head, without
        if without == "positions":
            head.action_pos.data.zero_()
            head.action_pos.requires_grad_(False)

    def forward(self, obs, x, tau):
        if self.without == "time":
            tau = torch.full_like(tau, 0.5)
        return self.head(obs[:, :3], obs[:, 3:], x, tau)


def both_answers(robot, obs):
    """For each scene, the chunks the demonstrator could have given: [n, 2, H, 16], and which are possible."""
    s = np.linspace(0, 1, H + 1)[1:]
    ease = (10 * s**3 - 15 * s**4 + 6 * s**5)[:, None]
    chunks, ok = np.zeros((len(obs), 2, H, DIM)), np.zeros((len(obs), 2), bool)
    for i, o in enumerate(obs.astype(np.float64)):
        for j, side in enumerate(SIDES):
            goal = robot.reach(side, o[:3], o[3:])
            if goal is not None:
                chunks[i, j], ok[i, j] = o[3:] + ease * (goal - o[3:]), True
                chunks[i, j, -3:, GRIP[side]] = 0
    return chunks, ok


def perfect_velocity(x_tau, tau, answers, ok):
    """The best possible prediction, by Bayes' rule: weigh each possible chunk by how well it explains
    x_tau, average them, and point away from that average. No network can have a lower expected loss."""
    t = tau[:, None, None]
    misfit = ((x_tau[:, None] - (1 - t[:, None]) * answers) ** 2).sum((2, 3)) / (2 * tau[:, None] ** 2)
    weight = (-misfit).masked_fill(~ok, -torch.inf).softmax(1)
    return (x_tau - (weight[:, :, None, None] * answers).sum(1)) / t


def shake(robot, chunks):
    """How jagged is the motion? Mean size of the second difference of both hands' paths, in mm."""
    paths = np.array([[np.concatenate(list(robot.hands(a).values())) for a in c] for c in chunks])
    return float(1000 * np.linalg.norm(np.diff(paths, 2, axis=1).reshape(len(chunks), H - 2, 2, 3), axis=-1).mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--solution", action="store_true")
    ap.add_argument("--without", choices=["positions", "time"])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--demos", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    F = load("flow", HERE.parent / "lesson01" / ("solution.py" if a.solution else "flow.py"))
    M = load("head", HERE / ("solution.py" if a.solution else "head.py"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    robot = Maven()
    nets = {"MLP": L1.Net(19, True), "transformer": Wrapped(M.ActionHead(), a.without)}
    if a.without:
        nets = {f"no {a.without}": nets["transformer"]}

    print(f"making {a.demos} demos with inverse kinematics ...")
    obs, act, _ = L1.make_demos(robot, a.demos, a.seed)
    v_obs, v_act, _ = L1.make_demos(robot, 2000, a.seed + 10_000)      # validation: picks the checkpoint
    t_obs, t_act, _ = L1.make_demos(robot, 500, a.seed + 20_000)       # test: scored once, at the end
    norm = lambda z: (z.mean(0), np.where(z.std(0) < 1e-4, 1, z.std(0)).astype(np.float32))
    (om, os_), (am, as_) = norm(obs), norm(act.reshape(-1, DIM))        # training statistics only
    T = lambda z: torch.tensor(z, device=dev, dtype=torch.float32)
    O, A, TO, TA = T((obs - om) / os_), T((act - am) / as_), T((t_obs - om) / os_), T((t_act - am) / as_)
    VAL = T((v_obs - om) / os_), T((v_act - am) / as_)
    back = lambda z: z.cpu().numpy() * as_ + am                        # model units -> radians
    answers, ok = both_answers(robot, t_obs)
    answers, ok = T((answers - am) / as_), torch.tensor(ok, device=dev)

    def objective(net, o, x):
        noise, tau = torch.randn_like(x), F.sample_tau(len(x)).to(dev)
        x_tau, u = F.training_pair(x, noise, tau)
        return F.flow_loss(net(o, x_tau, tau), u, torch.ones(x.shape[:2], device=dev))

    @torch.no_grad()
    def test_loss(velocity, draws=100):
        """Same test scenes, noise and times for everyone, so differences come from the model."""
        g, total = torch.Generator().manual_seed(7), 0.0
        for _ in range(draws):
            noise, tau = torch.randn(TA.shape, generator=g).to(dev), F.sample_tau(len(TA), g).to(dev)
            x_tau, u = F.training_pair(TA, noise, tau)
            total += F.flow_loss(velocity(x_tau, tau), u, torch.ones(TA.shape[:2], device=dev)).item()
        return total / draws

    def evaluate(velocity):
        noise = torch.randn(len(TO), H, DIM, device=dev, generator=torch.Generator(dev).manual_seed(1))
        chunks = back(F.euler_sample(velocity, noise, 10))
        r = L1.score(robot, t_obs, chunks)
        return dict(test_loss=test_loss(velocity), arrives=r["one_hand_arrives"], closest_hand_cm=r["closest_hand_cm"],
                    shake_mm=shake(robot, chunks))

    results = {}
    for name, net in nets.items():
        net.to(dev)
        print(f"{name}: {sum(p.numel() for p in net.parameters() if p.requires_grad) / 1e6:.2f}M weights")
        L1.train(net, objective, O, A, a.steps, dev, VAL)
        results[name] = evaluate(lambda x, tau: net(TO, x, tau))
    results["perfect model"] = evaluate(lambda x, tau: perfect_velocity(x, tau, answers, ok))
    r = L1.score(robot, t_obs, t_act)
    results["demonstrations"] = dict(test_loss=None, arrives=r["one_hand_arrives"], closest_hand_cm=r["closest_hand_cm"],
                                     shake_mm=shake(robot, t_act))

    print(f"\n{'10 sampling steps':18s}{'test loss':>11s}{'one hand arrives':>18s}{'closest hand':>15s}{'shake':>11s}")
    for name, r in results.items():
        loss = "-" if r["test_loss"] is None else f"{r['test_loss']:.4f}"
        print(f"{name:18s}{loss:>11s}{r['arrives']:18.1%}{r['closest_hand_cm']:12.2f} cm{r['shake_mm']:8.2f} mm")
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    path = out / f"results-seed{a.seed}{'-no-' + a.without if a.without else ''}.json"
    path.write_text(json.dumps(dict(vars(a), results=results), indent=2) + "\n")
    print(f"\nsaved: {path}")
