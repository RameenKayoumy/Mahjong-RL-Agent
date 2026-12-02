"""Hand-calculated ukeire examples and backwards-compatible policy initialization."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from mahjax.common.shanten import Shanten

from mahjong_rl.agents.neural_agent import discard_features, encode, forward, with_ukeire_weights
from mahjong_rl.agents.ukeire import pre_tenpai_ukeire
from mahjong_rl.simulation import simulator
from mahjong_rl.training.behavior_cloning import reconstruct_ukeire
from scripts.evaluate_discards import ukeire_metrics


def counts(tiles, exposed=(), last_draw=-1):
    hand = jnp.array(np.bincount(tiles, minlength=34), dtype=jnp.int32)
    seen = hand + jnp.array(np.bincount(exposed, minlength=34))
    melds = jnp.full((3, 4, 4), -1)
    if len(tiles) < 14:
        melds = melds.at[0, 0, 0].set(75)
    obs = dict(hand=hand, tiles_seen=seen, last_draw=jnp.array(last_draw),
               discard_shanten=Shanten.detailed_discard_shanten(hand), melds=melds,
               discard_can_win=jnp.zeros((34, 34)), riichi=jnp.zeros(4, bool))
    return discard_features(obs, jnp.zeros((4, 34)))


class UkeireTests(unittest.TestCase):
    def test_archive_reconstruction_respects_turn_type_and_final_batch(self):
        hand = [0,0,8,8,9,9,17,17,27,27,4,13,22,31]
        rows = counts(hand, exposed=[13,13,13], last_draw=34)
        nodes = np.arange(257) % 2 == 0
        features = {"discards": np.repeat(np.asarray(rows)[None], len(nodes), axis=0),
                    "board": nodes.astype(np.float32)[:, None]}
        expected = np.asarray(pre_tenpai_ukeire(rows, True))
        np.testing.assert_array_equal(reconstruct_ukeire(features), nodes[:, None] * expected)

    def test_audit_uses_only_ties_before_tenpai(self):
        # Only the first turn has two minimum-shanten options with different counts.
        discards = np.zeros((3, 38, 15), dtype=np.int8)
        discards[:, :3, 0] = [[1, 1, 2], [0, 0, 1], [1, 2, 2]]
        counts = np.zeros((3, 38), dtype=np.uint8)
        counts[:, :3] = [2, 9, 30]
        masks = np.zeros((3, 87), dtype=bool)
        masks[:, :3] = True
        lp = np.full((3, 87), -np.inf)
        lp[:, :3] = np.log([0.3, 0.5, 0.2])
        self.assertEqual(ukeire_metrics(lp, masks, discards, counts),
                         dict(ukeire_tie_decisions=1, mass_on_widest_min_shanten=0.5))

    def test_seven_pairs_exposed_copies_and_tsumogiri(self):
        # After dropping the red five, any of the three remaining singletons can pair.
        tiles = [0,0,8,8,9,9,17,17,27,27,4,13,22,31]
        rows = counts(tiles, exposed=[13,13,13], last_draw=34)
        u = np.asarray(pre_tenpai_ukeire(rows, True))
        self.assertEqual(u.shape, (38,))
        self.assertEqual(int(u[4]), 6)
        self.assertEqual(u[4], u[34])
        self.assertEqual(u[4], u[-1])
        np.testing.assert_array_equal(pre_tenpai_ukeire(rows, False), 0)
        batched = jax.jit(jax.vmap(pre_tenpai_ukeire))(
            jnp.stack([rows, rows]), jnp.array([True, False]))
        np.testing.assert_array_equal(batched, np.stack([u, np.zeros_like(u)]))

    def test_orphans_and_open_hand(self):
        orphans = [0,8,9,17,18,26,27,28,29,30,31,32,33]
        tiles = orphans[:-2] + [0, 4, 15]
        u = pre_tenpai_ukeire(counts(tiles, exposed=[32]), True)
        self.assertEqual(int(u[15]), 7)  # Three copies of 32 and four of 33.
        opened = counts([0,1,9,10,33], exposed=[2,2])
        # Pair any of the four singles (12 copies), or finish either sequence (6).
        self.assertEqual(int(pre_tenpai_ukeire(opened, True)[33]), 18)
        ready = counts([0,1,2,9,33])
        self.assertEqual(int(pre_tenpai_ukeire(ready, True)[33]), 0)

    def test_clone_upgrade_preserves_outputs_and_enables_gradients(self):
        sim = simulator()
        state = sim.init(jax.random.PRNGKey(3))
        x = encode(sim.env.observe(state), True, True)
        p = simulator(candidate_head=True).initialize(4, 16)
        new = with_ukeire_weights(p)
        mask = state.legal_action_mask
        a, v = forward(p, x, mask)
        b, w = forward(new, x, mask)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(v, w)
        def loss(weight):
            logits, _ = forward(dict(new, ukeire_w=weight), x, mask)
            return jnp.where(mask, logits, 0).sum()
        self.assertGreater(float(jnp.linalg.norm(jax.grad(loss)(new["ukeire_w"]))), 0.)
