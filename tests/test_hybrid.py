import unittest

import jax
import jax.numpy as jnp
import numpy as np
from mahjax import Action

from mahjong_rl.agents.neural_agent import encode, sample
from mahjong_rl.simulation import simulator
from scripts.evaluate_hybrids import sample_hybrid


class HybridTests(unittest.TestCase):
    def test_routes_whole_turn_using_legal_actions(self):
        sim = simulator()
        key = jax.random.PRNGKey(10)
        x = encode(sim.env.observe(sim.init(key)))
        p = sim.initialize(10, 8)
        discard = dict(p, v=jnp.zeros_like(p["v"]), bv=jnp.ones_like(p["bv"]))
        other = dict(p, v=jnp.zeros_like(p["v"]), bv=-jnp.ones_like(p["bv"]))
        pair = jax.tree.map(lambda a, b: jnp.stack([a, b]), discard, other)
        for ids, expected in [
            ([2, Action.TSUMOGIRI], discard), ([Action.TSUMOGIRI], discard),
            ([2, Action.RIICHI], other), ([2, Action.TSUMO], other),
            ([Action.PON, Action.PASS], other),
        ]:
            mask = jnp.zeros(sim.actions, dtype=bool).at[jnp.array(ids)].set(True)
            np.testing.assert_allclose(sample_hybrid(pair, x, mask, key), sample(expected, x, mask, key))
