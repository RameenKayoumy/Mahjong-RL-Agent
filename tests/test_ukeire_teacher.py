"""The scripted intervention must only widen an equally fast pre-tenpai discard."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from mahjax import Action
from mahjax.common.shanten import Shanten

from mahjong_rl.agents.rule_based_agent import ukeire_tiebreak
from mahjong_rl.agents.controllers import HARD_UKEIRE, RULE
from mahjong_rl.simulation import Player, simulator


class UkeireTeacherTests(unittest.TestCase):
    choose = staticmethod(jax.jit(ukeire_tiebreak))

    def setUp(self):
        # Five pairs plus four singletons. All copies of 5p (13) are accounted for.
        tiles = [0, 0, 8, 8, 9, 9, 17, 17, 27, 27, 4, 13, 22, 31]
        hand = jnp.array(np.bincount(tiles, minlength=34), dtype=jnp.int32)
        self.obs = dict(hand=hand, tiles_seen=hand.at[13].add(3), last_draw=jnp.int32(13),
                        discard_shanten=Shanten.detailed_discard_shanten(hand),
                        melds=jnp.full((3, 4, 4), -1), riichi=jnp.zeros(4, bool),
                        is_discard_node=jnp.bool_(True))
        self.mask = jnp.zeros(Action.NUM_ACTION, bool).at[jnp.array([31, Action.TSUMOGIRI])].set(True)

    def test_changes_only_for_strict_legal_width_gain(self):
        self.assertEqual(self.choose(self.obs, self.mask, 31), Action.TSUMOGIRI)
        self.assertEqual(self.choose(self.obs, self.mask, Action.TSUMOGIRI), Action.TSUMOGIRI)
        self.assertEqual(self.choose(self.obs, self.mask.at[Action.TSUMOGIRI].set(False), 31), 31)
        equal = dict(self.obs, tiles_seen=self.obs["hand"])
        self.assertEqual(self.choose(equal, self.mask, 31), 31)

    def test_preserves_riichi_calls_and_shanten_boundaries(self):
        for seat in range(4):
            threat = dict(self.obs, riichi=self.obs["riichi"].at[seat].set(True))
            self.assertEqual(self.choose(threat, self.mask, 31), 31)
        for action in (Action.PASS, Action.PON, Action.RIICHI, Action.TSUMO, Action.RON):
            self.assertEqual(self.choose(self.obs, self.mask.at[action].set(True), action), action)
        self.assertEqual(self.choose(dict(self.obs, is_discard_node=False), self.mask, 31), 31)
        for tile, value in ((13, 0), (31, 2)):
            modified = self.obs["discard_shanten"].at[tile].set(value)
            self.assertEqual(self.choose(dict(self.obs, discard_shanten=modified), self.mask, 31), 31)

    def test_batched_variant_changes_only_candidate_actions(self):
        sim = simulator()
        tables = []
        for seat in (0, 1):
            players = [Player(RULE)] * 4
            players[seat] = Player(HARD_UKEIRE)
            tables.append((18330000, seat, players))
        changes = 0
        for table, batched in zip(tables, sim.play_many(tables, 2, vectorized=True)):
            single = sim.play(*table)
            np.testing.assert_array_equal(batched.trace["action"], single.trace["action"])
            changed = single.trace["ukeire_override"]
            self.assertTrue((single.trace["actor"][changed] == single.seat).all())
            changes += changed.sum()
        self.assertGreater(changes, 0)
