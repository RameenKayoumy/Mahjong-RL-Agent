"""Chunked, headless four-seat games with separate policy and scoring paths."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from mahjax import Action

from mahjong_rl.agents import random_agent, rule_based_agent
from mahjong_rl.agents.controllers import HARD_UKEIRE, NETWORK, RANDOM, RULE
from mahjong_rl.agents.neural_agent import encode, init_params, sample, with_public_critic
from mahjong_rl.config import Game

class Player(NamedTuple):
    kind: int
    params: dict | None = None


@dataclass
class Episode:
    trace: dict
    initial: np.ndarray
    final: np.ndarray
    placements: np.ndarray
    wins: np.ndarray
    deal_ins: np.ndarray
    hands: int
    seed: int
    seat: int

    @property
    def steps(self):
        return len(self.trace["actor"])

    @property
    def points(self):
        return (self.final - self.initial) * 100

    def reward(self, objective, scale):
        if objective == "placement":
            return 2.5 - self.placements[self.seat]
        return self.points[self.seat] / scale


class Simulator:
    def __init__(self, game, candidate_head=False, ukeire=False, *, sample_policy=sample):
        self.game = game
        self.env = env = game.make()
        self.init = jax.jit(env.init)
        state_shape = jax.eval_shape(env.init, jax.random.PRNGKey(0))
        raw = jax.eval_shape(env.observe, state_shape)
        self.spec = {k: [list(v.shape), str(v.dtype)] for k, v in raw.items()}
        def encode_visible(obs):
            return encode(obs, candidate_head, ukeire)
        self.features = jax.eval_shape(encode_visible, raw)
        self.actions = state_shape.legal_action_mask.shape[0]
        self.filler = self.initialize(0, 8)
        empty = jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), self.features)

        def chunk(state, key, kinds, params, demonstrations, use_teacher):
            def tick(carry, unused):
                s, key = carry
                key, policy_key, step_key = jax.random.split(key, 3)
                live = ~(s.terminated | s.truncated)
                actor = s.current_player
                mask = s.legal_action_mask
                kind = kinds[actor]
                x = jax.lax.cond(live & ((kind == NETWORK) | demonstrations),
                                 lambda: encode_visible(env.observe(s)), lambda: empty)

                def baseline(action):
                    return action.astype(jnp.int32), jnp.float32(0), jnp.float32(0)

                def neural():
                    # Each branch can use a different hidden width when evaluating checkpoints.
                    return jax.lax.switch(actor, [lambda p=p: sample_policy(p, x, mask, policy_key)
                                                  for p in params])

                def decide():
                    controller = jnp.where(kind == HARD_UKEIRE, RULE, kind) if use_teacher else kind
                    return jax.lax.switch(controller, [
                        lambda: baseline(random_agent.act(s, policy_key)),
                        lambda: baseline(rule_based_agent.act(s, policy_key)),
                        neural,
                        lambda: baseline(rule_based_agent.easy(env.observe(s), mask, policy_key)),
                        lambda: baseline(rule_based_agent.medium(env.observe(s), mask, policy_key)),
                    ])

                # Confirmation moves are forced and never treated as PPO decisions.
                forced = mask[Action.DUMMY] & (mask.sum() == 1)
                action, logp, value = jax.lax.cond(live & ~forced, decide,
                    lambda: (jnp.int32(Action.DUMMY), jnp.float32(0), jnp.float32(0)))
                if use_teacher:
                    original = action
                    action = jax.lax.cond(live & ~forced & (kind == HARD_UKEIRE),
                        lambda: rule_based_agent.ukeire_tiebreak(env.observe(s), mask, original),
                        lambda: original)
                after = jax.lax.cond(live, lambda: env.step(s, action, step_key), lambda: s)
                hand_end = live & ~s.round_state.terminated_round & after.round_state.terminated_round
                winners = after.players.has_won & hand_end
                ron = winners.any() & ((action == Action.RON) | (action == Action.PASS))
                loser = jnp.where(ron, s.round_state.last_player, -1)
                row = dict(x=x, mask=mask, action=action, actor=actor, logp=logp, value=value,
                           live=live, forced=forced, rewards=after.rewards, hand_end=hand_end,
                           wins=winners, loser=loser)
                if use_teacher:
                    row["ukeire_override"] = action != original
                return (after, key), row
            return jax.lax.scan(tick, (state, key), None, length=16)
        self.chunk = jax.jit(chunk, static_argnums=5)
        self.batch_chunk = jax.jit(jax.vmap(chunk, in_axes=(0, 0, 0, 0, None, None)), static_argnums=5)
        self.batch_init = jax.jit(jax.vmap(env.init))

    def initialize(self, seed, width, public_critic=False):
        params = init_params(jax.random.PRNGKey(seed), width, self.features, self.actions)
        return with_public_critic(params) if public_critic else params

    def _controllers(self, players):
        if len(players) != 4:
            raise ValueError("A table requires four controllers")
        fallback = next((p.params for p in players if p.params is not None), self.filler)
        params = tuple(p.params if p.kind == NETWORK else fallback for p in players)
        return jnp.array([p.kind for p in players]), params

    def play(self, seed, seat, players, demonstrations=False):
        key, deal = jax.random.split(jax.random.PRNGKey(seed))
        state = self.init(deal)
        initial = np.asarray(state.round_state.score)
        kinds, params = self._controllers(players)
        use_teacher = any(p.kind == HARD_UKEIRE for p in players)
        chunks = []
        while True:
            (state, key), rows = self.chunk(state, key, kinds, params, demonstrations, use_teacher)
            rows = jax.device_get(rows)
            chunks.append(rows)
            if bool(state.truncated):
                raise RuntimeError("Unexpected truncated game; refusing to label it a final outcome")
            if bool(state.terminated):
                break
            if len(chunks) * 16 >= 20000:
                raise RuntimeError("MahJax failed to terminate within 20000 table actions")
        return self._finish(chunks, initial, np.asarray(state.round_state.score),
                            np.asarray(state.round_state.init_wind), seed, seat)

    @staticmethod
    def _finish(chunks, initial, final, winds, seed, seat):
        trace = jax.tree.map(lambda *xs: np.concatenate(xs), *chunks)
        live = trace.pop("live")
        trace = jax.tree.map(lambda x: x[live], trace)
        if not trace["mask"][np.arange(live.sum()), trace["action"]].all():
            raise RuntimeError("Empty legal mask or illegal action in a live game")
        order = np.lexsort((winds, -final))
        losers = trace.pop("loser")
        return Episode(trace, initial, final, np.argsort(order) + 1,
                       trace.pop("wins").sum(0), np.bincount(losers[losers >= 0], minlength=4),
                       int(trace.pop("hand_end").sum()), int(seed), int(seat))

    def _vectorized(self, tables, demonstrations):
        keys = jnp.stack([jax.random.PRNGKey(t[0]) for t in tables])
        keys, deals = jax.vmap(jax.random.split)(keys).swapaxes(0, 1)
        states = self.batch_init(deals)
        initial = np.asarray(states.round_state.score)
        controllers = [self._controllers(t[2]) for t in tables]
        # Comparing models of different widths can require different shapes at each seat.
        widths = [tuple((p["b1"].shape, jax.tree.structure(p)) for p in ps) for _, ps in controllers]
        if any(w != widths[0] for w in widths):
            return [self.play(*t, demonstrations) for t in tables]
        kinds, params = jax.tree.map(lambda *a: jnp.stack(a), *controllers)
        use_teacher = any(p.kind == HARD_UKEIRE for _, _, players in tables for p in players)
        chunks = []
        for _ in range(1250):
            (states, keys), rows = self.batch_chunk(states, keys, kinds, params, demonstrations, use_teacher)
            chunks.append(jax.device_get(rows))
            if np.any(states.truncated):
                raise RuntimeError("Unexpected truncated game in batch")
            if np.all(states.terminated):
                break
        else:
            raise RuntimeError("MahJax failed to terminate within 20000 table actions")
        final = np.asarray(states.round_state.score)
        winds = np.asarray(states.round_state.init_wind)
        return [self._finish([jax.tree.map(lambda a: a[i], c) for c in chunks],
                             initial[i], final[i], winds[i], t[0], t[1]) for i, t in enumerate(tables)]

    def play_many(self, tables, workers=1, demonstrations=False, *, vectorized=None):
        """Independent CPU lanes or device batches. Transfer records once per 16 actions."""
        if vectorized is None:
            vectorized = jax.default_backend() in ("gpu", "cuda", "rocm")
        if vectorized:
            return [ep for i in range(0, len(tables), workers)
                    for ep in self._vectorized(tables[i:i + workers], demonstrations)]
        def play(args):
            return self.play(*args, demonstrations=demonstrations)
        if workers == 1 or len(tables) == 1:
            return list(map(play, tables))
        with ThreadPoolExecutor(max_workers=min(workers, len(tables))) as pool:
            return list(pool.map(play, tables))


_cached_simulator = lru_cache(maxsize=6)(Simulator)


def simulator(game=Game(), candidate_head=False, ukeire=False):
    return _cached_simulator(game, candidate_head, ukeire)
