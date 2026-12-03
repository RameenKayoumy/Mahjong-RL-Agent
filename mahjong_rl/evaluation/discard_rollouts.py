"""Paired discard interventions for the no-red, single-hand seed-43 experiment."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from mahjax import Action, Tile
from mahjax.mahjong_4p.constants import DORA_ARRAY

from mahjong_rl.agents.neural_agent import discard_ids, distribution, encode, forward
from mahjong_rl.agents.rule_based_agent import act as hard_action
from mahjong_rl.simulation import simulator


FEATURES = ("ukeire", "live_waits", "discarded_dora", "safe_riichi_opponents",
            "held_copies", "visible_copies", "outside_rank", "honor", "policy_log_probability",
            "ukeire_wall", "discarded_dora_wall", "live_waits_wall")
N_ROWS = Tile.NUM_TILE_TYPE_WITH_RED + 1
ZERO = np.zeros(len(FEATURES), dtype=np.float32)
TURN_LIMIT = 512


class Options(NamedTuple):
    original: jax.Array
    row: jax.Array
    candidates: jax.Array
    features: jax.Array


def options(obs, x, mask, original, logp):
    """One legal representative per tile type, preserving the sampled discard exactly."""
    ids = discard_ids()
    row = jnp.where(original == Action.TSUMOGIRI, N_ROWS - 1, original).clip(0, N_ROWS - 1)
    legal = mask[ids]
    shanten = x["discards"][:, 0]
    minimum = jnp.min(jnp.where(legal, shanten, 99))
    fastest = legal & (shanten == minimum)
    draw = obs["last_draw"].clip(0, 36)
    duplicate = (obs["last_draw"] >= 0) & fastest[-1] & fastest[draw]
    # For another tile's alternatives, prefer a hand discard when both aliases exist.
    omit = jnp.where(original == Action.TSUMOGIRI, draw, N_ROWS - 1)
    fastest = fastest.at[omit].set(fastest[omit] & ~duplicate)
    eligible = (obs["is_discard_node"] & (legal.sum() == mask.sum()) & fastest[row]
                & (fastest.sum() >= 2))
    tiles = Tile.to_tile_type(jnp.append(jnp.arange(37), draw))
    indicators = obs["dora_indicators"]
    bonus = DORA_ARRAY[Tile.to_tile_type(indicators).clip(0, 33)]
    dora = ((tiles[:, None] == bonus) & (indicators >= 0)).sum(axis=1)
    raw = x["discards"].astype(jnp.float32)
    width = x["ukeire"].astype(jnp.float32) / 64
    waits = raw[:, 5] / 16
    wall = obs["wall_remaining"] / 70
    features = jnp.stack([width, waits, dora, raw[:, 8] / 3, raw[:, 6] / 4, raw[:, 7] / 4,
                          raw[:, 10] / 4, raw[:, 11], logp[ids].clip(-8, 0) / 8,
                          width * wall, dora * wall, waits * wall], axis=-1)
    return Options(original, row, fastest & eligible, features)


def choose(pair, weights):
    scores = pair.features @ weights
    best = jnp.argmax(jnp.where(pair.candidates, scores, -jnp.inf))
    switch = pair.candidates.any() & (scores[best] > scores[pair.row])
    return jnp.where(switch, discard_ids()[best], pair.original)


class ForkTable:
    """Locate a decision before stepping it, then play immutable forks to settlement."""

    def __init__(self, cfg):
        if cfg.game.env_id != "no_red_4p" or cfg.game.round_mode != "single" or not cfg.ukeire:
            raise ValueError("Discard pilot needs the no-red, single-hand ukeire policy")
        sim = simulator(cfg.game, True, True)
        self.init = sim.init
        env = sim.env
        empty = Options(jnp.int32(Action.DUMMY), jnp.int32(0), jnp.zeros(N_ROWS, bool),
                        jnp.zeros((N_ROWS, len(FEATURES)), jnp.float32))

        def decision(s, seat, key, params):
            def learner():
                obs = env.observe(s)
                x = encode(obs, True, True)
                lp = distribution(forward(params, x, s.legal_action_mask)[0], s.legal_action_mask)
                action = jax.random.categorical(key, lp).astype(jnp.int32)
                return options(obs, x, s.legal_action_mask, action, lp)

            def play():
                return jax.lax.cond(s.current_player == seat, learner,
                    lambda: empty._replace(original=hard_action(s, key).astype(jnp.int32)))
            forced = s.legal_action_mask[Action.DUMMY] & (s.legal_action_mask.sum() == 1)
            return jax.lax.cond(forced, lambda: empty, play)

        @jax.jit
        def seek(state, key, seat, params, skip):
            def condition(c):
                s, _, steps, found, valid, _ = c
                return ~(s.terminated | s.truncated | found) & valid & (steps < TURN_LIMIT)

            def tick(c):
                s, key, steps, _, _, _ = c
                key, policy_key, step_key = jax.random.split(key, 3)
                pair = decision(s, seat, policy_key, params)
                found = (steps >= skip) & pair.candidates.any()
                valid = s.legal_action_mask[pair.original]
                s = jax.lax.cond(found | ~valid, lambda: s, lambda: env.step(s, pair.original, step_key))
                return s, key, steps + (~found).astype(jnp.int32), found, valid, pair

            s, _, steps, found, valid, pair = jax.lax.while_loop(
                condition, tick, (state, key, jnp.int32(0), False, True, empty))
            return s, steps, found, valid & ~s.truncated & (found | s.terminated), pair

        self.seek = seek
        self.force = jax.jit(env.step)

        @jax.jit
        def finish(state, key, seat, params, weights):
            def condition(c):
                s, _, steps, _, _, _, _, valid = c
                return ~(s.terminated | s.truncated) & valid & (steps < TURN_LIMIT)

            def tick(c):
                s, key, steps, eligible, switches, wins, losses, _ = c
                key, policy_key, step_key = jax.random.split(key, 3)
                pair = decision(s, seat, policy_key, params)
                a = choose(pair, weights)
                valid = s.legal_action_mask[a]
                after = jax.lax.cond(valid, lambda: env.step(s, a, step_key), lambda: s)
                end = ~s.round_state.terminated_round & after.round_state.terminated_round
                won = end & after.players.has_won[seat]
                ron = end & after.players.has_won.any() & ((a == Action.RON) | (a == Action.PASS))
                return (after, key, steps+1, eligible+pair.candidates.any(), switches+(a != pair.original),
                        wins+won, losses+(ron & (s.round_state.last_player == seat)), valid)

            z = jnp.int32(0)
            s, _, steps, eligible, switches, wins, losses, valid = jax.lax.while_loop(
                condition, tick, (state, key, z, z, z, z, z, True))
            return (s.round_state.score[seat].astype(jnp.int32) * 100, steps, eligible, switches,
                    wins, losses, valid & s.terminated & ~s.truncated)

        self.finish = finish

    def opening(self, deal):
        key, wall = jax.random.split(jax.random.PRNGKey(deal))
        return self.init(wall), key

    def settle(self, state, key, seat, params, weights, opening_points):
        score, steps, eligible, switches, wins, losses, valid = np.asarray(
            self.finish(state, key, seat, params, weights)).tolist()
        if not valid:
            raise RuntimeError("Illegal action, truncation or unsettled branch in discard pilot")
        return dict(net_points=int(score - opening_points), steps=int(steps), eligible=int(eligible),
                    switches=int(switches), wins=int(wins), deal_ins=int(losses))

    def position(self, deal, params, repeats):
        seat = deal % 4
        state, key = self.opening(deal)
        opening = int(state.round_state.score[seat]) * 100
        skip = int(np.random.default_rng([deal, 73]).choice([0, 16, 32, 48]))
        state, turn, found, valid, pair = self.seek(state, key, seat, params, skip)
        if not bool(valid):
            raise RuntimeError(f"Invalid prefix on deal {deal}")
        record = dict(deal=deal, seat=seat, skip=skip, turn=int(turn), candidates=[])
        if not bool(found):
            return record
        original, _, candidates, features = jax.device_get(pair)
        record["original"] = int(original)
        ids = np.asarray(discard_ids())
        # Fork RNG is independent of the prefix. Within a repetition both the
        # forced step and all subsequent policy/step keys are paired by table tick.
        branch_root = jax.random.fold_in(key, 9081)
        keys = [jax.random.split(jax.random.fold_in(branch_root, i)) for i in range(repeats)]
        for row in np.flatnonzero(candidates):
            action = int(ids[row])
            if not bool(state.legal_action_mask[action]):
                raise RuntimeError(f"Illegal forced discard on deal {deal}")
            scores = []
            for step_key, continuation in keys:
                after = self.force(state, jnp.int32(action), step_key)
                scores.append(self.settle(after, continuation, seat, params, ZERO, opening)["net_points"])
            record["candidates"].append(dict(action=action, features=features[row].tolist(), points=scores))
        return record

    def game(self, deal, seat, params, weights):
        state, key = self.opening(deal)
        return dict(seed=deal, seat=seat, **self.settle(state, key, seat, params, weights,
                                                       int(state.round_state.score[seat]) * 100))
