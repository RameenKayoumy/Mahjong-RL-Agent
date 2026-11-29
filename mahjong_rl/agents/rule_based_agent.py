"""MahJax's full heuristic and two closed-hand baselines using public observations."""
import jax
import jax.numpy as jnp
from mahjax import Action, Tile, rule_based_player as act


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
