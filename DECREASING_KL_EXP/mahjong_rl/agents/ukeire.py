"""Public one-draw improvement counts for the structured discard encoder."""
import jax
import jax.numpy as jnp
from mahjax import Tile
from mahjax.common.shanten import Shanten


def pre_tenpai_ukeire(discards, is_discard_node):
    """Count unseen improving copies after each discard, in discard_features row order.

    Rows 0..33 already contain the base-type hand, visible counts and minimum
    applicable post-discard shanten. These same rows exist in legacy BC datasets.
    """
    base = discards[:34]
    hand = base[:, 6].astype(jnp.int32)
    shanten = base[:, 0]
    counts = improving_copies(hand, base[:, 7], shanten, is_discard_node)
    tiled = counts[Tile.to_tile_type(jnp.arange(37))]
    drawn = discards[:37, 13].astype(bool)
    return jnp.append(tiled, jnp.sum(jnp.where(drawn, tiled, 0))).astype(jnp.uint8)


def improving_copies(hand, seen, shanten, is_discard_node):
    """One public count per base tile, shared by the policy and the scripted teacher."""
    unseen = 4 - seen.astype(jnp.int32)
    eligible = (hand > 0) & (shanten > 0) & is_discard_node
    held = jnp.nonzero(eligible, size=14, fill_value=0)[0]
    eye = jnp.eye(34, dtype=jnp.int32)
    # At a discard node a meld (including an ankan) reduces concealed size below 14.
    allow_special = hand.sum() == 14

    def count(i, counts):
        tile = held[i]
        after = hand - eye[tile]
        # A fifth copy has zero unseen weight. Clamp before the shanten cache lookup.
        draws = jnp.minimum(after + eye, 4)
        costs = jax.vmap(Shanten.detailed_number)(draws) - 1
        distance = jnp.where(allow_special, costs.min(axis=1), costs[:, 0])
        return counts.at[tile].set(jnp.sum(jnp.where(distance < shanten[tile], unseen, 0)))

    return jax.lax.fori_loop(0, eligible.sum(), count, jnp.zeros(34, jnp.int32))
