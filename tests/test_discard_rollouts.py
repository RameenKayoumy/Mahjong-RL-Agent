import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np
from mahjax import Action

from mahjong_rl.agents.controllers import NETWORK, RULE
from mahjong_rl.evaluation.discard_rollouts import FEATURES, ZERO, ForkTable, choose, options
from mahjong_rl.simulation import Player, simulator
from mahjong_rl.training.checkpointing import read
from scripts.run_discard_rollouts import STARTER, SMOKE, collect, fit_ranker, held_out


class DiscardRolloutTests(unittest.TestCase):
    def test_only_distinct_fastest_discard_tiles_and_public_bonus(self):
        rows = jnp.zeros((38, 15), dtype=jnp.int8).at[3, 0].set(1)
        x = dict(discards=rows, ukeire=jnp.zeros(38))
        # Indicator 8 wraps to tile 0. A second revealed copy doubles its bonus.
        obs = dict(last_draw=jnp.int8(1), is_discard_node=True, wall_remaining=35,
                   dora_indicators=jnp.array([8, 8, -1, -1, -1]))
        mask = jnp.zeros(Action.NUM_ACTION, bool).at[jnp.array([0,1,3,Action.TSUMOGIRI])].set(True)
        logp = jnp.zeros(Action.NUM_ACTION)
        pair = options(obs, x, mask, Action.TSUMOGIRI, logp)
        np.testing.assert_array_equal(np.flatnonzero(pair.candidates), [0,37])
        self.assertEqual(pair.features[0, FEATURES.index("discarded_dora")], 2)
        self.assertEqual(pair.features[37, FEATURES.index("discarded_dora")], 0)
        self.assertEqual(int(choose(pair, ZERO)), Action.TSUMOGIRI)
        pair = options(obs, x, mask, 0, logp)
        np.testing.assert_array_equal(np.flatnonzero(pair.candidates), [0,1])
        costs = ZERO.copy()
        costs[FEATURES.index("discarded_dora")] = -100
        self.assertEqual(int(choose(pair, costs)), 1)
        for changed_mask, original in ((mask.at[Action.RIICHI].set(True), 0), (mask, 3)):
            restricted = options(obs, x, changed_mask, original, logp)
            self.assertFalse(restricted.candidates.any())
            self.assertEqual(int(choose(restricted, costs)), original)

    def test_within_position_fit_and_independent_scoring(self):
        a, b = ZERO.copy(), ZERO.copy()
        b[0] = 1
        def example(deal, offset):
            return dict(deal=deal, seat=0, turn=6, original=0, candidates=[
                dict(action=0, features=a.tolist(), points=[offset, offset+20]),
                dict(action=1, features=b.tolist(), points=[offset+80, offset+120])])
        fit = fit_ranker([example(1, 0), example(2, 10000)])
        np.testing.assert_allclose(fit, fit_ranker([example(1, 0), example(2, 0)]))
        r = example(3, 0)
        score = held_out([r], fit)[0]
        self.assertEqual((score["selected"], score["public_gain"]), (1, 90))
        r["candidates"][1]["points"] = [-120, -40]
        score = held_out([r], fit)[0]
        self.assertEqual((score["selected"], score["public_gain"]), (1, -90))
        self.assertEqual(held_out([r], ZERO)[0]["public_gain"], 0.)

    def test_block_resume_skips_finished_deals_and_refuses_changed_protocol(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            def interrupt(d):
                if d == 104:
                    raise KeyboardInterrupt
                return dict(deal=d)
            with self.assertRaises(KeyboardInterrupt):
                collect(root, "test", 100, 6, SMOKE, {"version": 1}, interrupt, 1)
            seen = []
            def resume(d):
                seen.append(d)
                return dict(deal=d)
            results = collect(root, "test", 100, 6, SMOKE, {"version": 1}, resume, 1)
            self.assertEqual(seen, [104, 105])
            self.assertEqual(len(results), 6)
            with self.assertRaisesRegex(ValueError, "different experiment"):
                collect(root, "test", 100, 6, SMOKE, {"version": 2}, resume, 1)

    def test_unmodified_continuation_matches_existing_frozen_game(self):
        cfg, p, _ = read(STARTER)
        table = ForkTable(cfg)
        production = simulator(cfg.game, True, True)
        for deal, seat in [(8031, 3), (8024, 0)]:
            players = [Player(RULE)] * 4
            players[seat] = Player(NETWORK, p)
            ep = production.play(deal, seat, players)
            g = table.game(deal, seat, p, ZERO)
            self.assertEqual((g["net_points"], g["steps"], g["wins"], g["deal_ins"], g["switches"]),
                             (ep.points[seat], ep.steps, ep.wins[seat], ep.deal_ins[seat], 0))
        # Forcing the actual prefix move and restoring the original RNG must
        # reproduce the recorded hand all the way to the same settlement.
        initial, key = table.opening(deal)
        state, turn, found, valid, pair = table.seek(initial, key, seat, p, 0)
        self.assertTrue(bool(valid) and bool(found))
        self.assertEqual(int(pair.original), ep.trace["action"][int(turn)])
        np.testing.assert_array_equal(state.legal_action_mask, ep.trace["mask"][int(turn)])
        for _ in range(int(turn) + 1):
            key, _, step_key = jax.random.split(key, 3)
        after = table.force(state, pair.original, step_key)
        result = table.settle(after, key, seat, p, ZERO, int(ep.initial[seat]) * 100)
        self.assertEqual(result["net_points"], ep.points[seat])
        self.assertEqual(result["steps"] + int(turn) + 1, ep.steps)
