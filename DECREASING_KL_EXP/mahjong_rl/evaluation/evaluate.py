"""Evaluation on fixed deals with the candidate in each of the four seats."""
from itertools import batched

from mahjong_rl.evaluation.metrics import choice_value_sums, game_row, summarize
from mahjong_rl.agents.controllers import BASELINES, NETWORK
from mahjong_rl.simulation import Player, simulator
from mahjong_rl.training.checkpointing import read


def resolve(selector, cfg):
    if selector in BASELINES:
        return Player(BASELINES[selector])
    trained, params, _ = read(selector)
    if trained.game != cfg.game:
        raise ValueError(f"Checkpoint rules {trained.game} differ from evaluation rules {cfg.game}")
    return Player(NETWORK, params)


def evaluate(cfg, candidate, opponent, deals, seed, *, sim=None, on_episode=None, score_critic=False):
    if deals < 1 or seed < 0:
        raise ValueError("Evaluation needs a positive deal count and a nonnegative seed")
    if score_critic and (candidate.kind != NETWORK or cfg.gamma != 1 or cfg.reward != "score"
                         or cfg.game.round_mode != "single"):
        raise ValueError("Critic scoring requires a network predicting undiscounted single-hand net points")
    needs_candidates = any(p.params is not None and "discard_w" in p.params
                           for p in (candidate, opponent))
    if sim is None:
        needs_ukeire = any(p.params is not None and "ukeire_w" in p.params for p in (candidate, opponent))
        sim = simulator(cfg.game, needs_candidates, needs_ukeire)
    def tables():
        for deal in range(seed, seed + deals):
            for seat in range(4):
                players = [opponent] * 4
                players[seat] = candidate
                yield deal, seat, players

    rows = []
    # Fill larger GPU batches across deals while retaining the published deal/seat order.
    for wave in batched(tables(), max(4, cfg.num_envs)):
        for ep in sim.play_many(wave, cfg.num_envs):
            row = game_row(ep, cfg.game, cfg.reward, cfg.score_scale)
            if score_critic:
                row.update(choice_value_sums(ep, cfg.score_scale))
            rows.append(row)
            if on_episode is not None:
                on_episode(ep)
    return summarize(rows), rows
