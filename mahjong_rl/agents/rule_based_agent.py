"""MahJax's full heuristic and two closed-hand baselines using public observations."""
import jax
import jax.numpy as jnp
from mahjax import Action, Tile, rule_based_player as act
from mahjax.mahjong_4p.players import PRIORITY_MASK

from mahjong_rl.agents.ukeire import improving_copies


def ukeire_tiebreak(obs, mask, original):
    """Refine a hard-bot discard only on a strict pre-tenpai improvement in width."""
    ids = jnp.arange(mask.size)
    discard = (ids < Tile.NUM_TILE_TYPE_WITH_RED) | (ids == Action.TSUMOGIRI)
    physical = jnp.where(ids == Action.TSUMOGIRI, obs["last_draw"], ids).clip(0, 36)
    kind = Tile.to_tile_type(physical)
    detail = obs["discard_shanten"]
    opened = (obs["melds"][0, 0] >= 0).any()
    distance = jnp.where(opened, detail[:, 0], detail.min(axis=1))
    legal = mask & discard
    minimum = jnp.min(jnp.where(legal, distance[kind], 99))
    fastest = legal & (distance[kind] == minimum)
    eligible = (obs["is_discard_node"] & ~obs["riichi"].any() & (minimum > 0)
                & fastest[original] & (fastest.sum() > 1))

    def refine():
        counts = improving_copies(obs["hand"].astype(jnp.int32), obs["tiles_seen"], distance, True)
        widths = jnp.where(fastest, counts[kind], -1)
        widest = widths == widths.max()
        # Among widest alternatives retain MahJax's outside-tile priority and draw convention.
        alternative = jnp.argmax(jnp.where(widest, PRIORITY_MASK[kind], -1))
        alternative = jnp.where((alternative == obs["last_draw"]) & mask[Action.TSUMOGIRI],
                                Action.TSUMOGIRI, alternative)
        return jnp.where(widest[original], original, alternative).astype(jnp.int32)

    return jax.lax.cond(eligible, refine, lambda: jnp.int32(original))


def _closed_action(obs, mask, tile_cost, key):
    """Prefer wins, riichi and passing optional calls; minimize cost on discard turns."""
    ids = jnp.arange(mask.shape[0])
    # A tsumogiri action discards the draw; red and ordinary fives share shanten.
    tile_id = jnp.where(ids == Action.TSUMOGIRI, obs["last_draw"], ids)
    base_tile = Tile.to_tile_type(tile_id).clip(0, 33)
    costs = tile_cost[base_tile]
    discards = mask & ((ids < 37) | (ids == Action.TSUMOGIRI))
    best = discards & (costs == jnp.min(jnp.where(discards, costs, jnp.inf)))
    noise = jax.random.uniform(key, mask.shape)
    discard = jnp.argmax(jnp.where(best, noise, -1.0))
    action = jnp.where(discards.any(), discard, jnp.argmax(mask))
    for preferred in (Action.PASS, Action.RIICHI, Action.TSUMO, Action.RON):
        action = jnp.where(mask[preferred], preferred, action)
    return action.astype(jnp.int32)


def easy(obs, mask, key):
    """Discard singleton honors first, then break ties uniformly among legal discards."""
    singleton_honor = (jnp.arange(34) >= 27) & (obs["hand"] == 1)
    return _closed_action(obs, mask, (~singleton_honor).astype(jnp.float32), key)


def medium(obs, mask, key):
    """On 75% of discard decisions minimize post-discard shanten, with random ties."""
    skill_key, tie_key = jax.random.split(key)
    shanten = jnp.min(obs["discard_shanten"], axis=-1)
    cost = jnp.where(jax.random.bernoulli(skill_key, 0.75), shanten, 0)
    return _closed_action(obs, mask, cost, tie_key)
