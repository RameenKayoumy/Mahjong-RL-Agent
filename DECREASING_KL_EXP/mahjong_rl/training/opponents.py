"""Sample three independent frozen controllers for a complete game."""
import numpy as np

from mahjong_rl.agents.controllers import BASELINES, NETWORK
from mahjong_rl.simulation import Player


def lineup(cfg, update, rng, policies, history, seat):
    stage = next(s for s in reversed(cfg.curriculum) if s["start"] <= update)
    kinds, weights = zip(*stage["weights"].items())
    weights = np.asarray(weights) / sum(weights)
    players, labels = [], []
    for i in range(4):
        if i == seat:
            name = "current"
        else:
            name = str(rng.choice(kinds, p=weights))
            if name == "recent":
                name = history[-1]
            elif name == "older":
                name = str(rng.choice(history[:-1] or history))
            labels.append(name)
        if name in BASELINES:
            players.append(Player(BASELINES[name]))
        else:
            players.append(Player(NETWORK, policies[name]))
    return players, labels


def snapshot(policies, history, update, capacity):
    name = f"history-{update}"
    policies[name] = policies["current"]  # JAX updates allocate new immutable arrays.
    history.append(name)
    if len(history) > capacity:
        del policies[history.pop(0)]
