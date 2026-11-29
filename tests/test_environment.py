"""Four-player simulator contract and terminal scoring, checked on real deals."""
import unittest
import numpy as np

from mahjong_rl.config import Game
from mahjong_rl.simulation import simulator, Player, RANDOM, RULE


class EnvironmentTests(unittest.TestCase):
    def test_live_and_terminal_contract(self):
        sim = simulator()
        self.assertEqual(sim.actions, 87)
        self.assertEqual(sim.spec["hand"][0], [34])
        self.assertEqual(sim.spec["action_history"][0], [3, 200])
        self.assertNotIn("others_hand", sim.spec)
        for kind in [RANDOM, RULE]:
            outcomes = []
            for seed in (0, 1):
                ep = sim.play(seed, seed % 4, [Player(kind)] * 4)
                self.assertEqual(ep.hands, 1)
                self.assertGreater(ep.steps, 1)
                t = ep.trace
                self.assertTrue(t["mask"][np.arange(ep.steps), t["action"]].all())
                np.testing.assert_array_equal(t["rewards"].sum(0) * 100, ep.points)
                outcomes.append(ep.points)
            if kind == RULE:
                self.assertTrue(np.any(outcomes))

    def test_multihand_and_red_modes(self):
        for rules in (Game("no_red_4p", "east"), Game("red_4p", "half")):
            ep = simulator(rules).play(5, 2, [Player(RULE)] * 4)
            self.assertGreater(ep.hands, 1)
            self.assertEqual(ep.hands, int(ep.trace["forced"].sum() // 4) + 1)
            self.assertEqual(sorted(ep.placements), [1, 2, 3, 4])
            self.assertEqual(ep.reward("placement", 10000), 2.5 - ep.placements[2])
            self.assertTrue(ep.deal_ins.sum() <= ep.hands)
            self.assertEqual(ep.points.sum(), 0)

    def test_vectorized_terminal_padding(self):
        sim = simulator()
        tables = [(seed, seed, [Player(RULE)] * 4) for seed in (0, 1)]
        batched = sim.play_many(tables, workers=2, vectorized=True)
        self.assertNotEqual(batched[0].steps, batched[1].steps)
        for args, ep in zip(tables, batched):
            reference = sim.play(*args)
            np.testing.assert_array_equal(ep.trace["action"], reference.trace["action"])
            np.testing.assert_array_equal(ep.final, reference.final)
