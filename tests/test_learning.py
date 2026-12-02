"""Numerical regression tests for masked PPO, player identity and historical opponents."""
import unittest
from dataclasses import replace
import jax
import jax.numpy as jnp
import numpy as np

from mahjong_rl.agents.neural_agent import encode, distribution, forward, sample
from mahjong_rl.config import Config
from mahjong_rl.simulation import Player, RULE, NETWORK, simulator
from mahjong_rl.training.opponents import lineup, snapshot
from mahjong_rl.training.ppo import gae, trajectory, clipped_surrogate, make_update, optimizer


class LearningTests(unittest.TestCase):
    def test_single_and_multiple_legal(self):
        sim = simulator()
        state = sim.init(jax.random.PRNGKey(1))
        x = jax.jit(lambda s: encode(sim.env.observe(s)))(state)
        p = sim.initialize(2, 16)
        for mask in [state.legal_action_mask, jnp.arange(sim.actions) == 84]:
            logits, v = forward(p, x, mask)
            self.assertEqual(logits.shape, (87,))
            self.assertTrue(np.isfinite(v))
            prob = np.exp(distribution(logits, mask))
            np.testing.assert_array_equal(prob[~np.asarray(mask)], 0)
            self.assertAlmostEqual(float(prob.sum()), 1, places=6)
            a, lp, _ = jax.vmap(lambda k: sample(p, x, mask, k))(jax.random.split(jax.random.PRNGKey(3), 512))
            self.assertTrue(np.array(mask)[a].all() and np.isfinite(lp).all())

    def test_advantages_and_clipping(self):
        a, targets = gae([0, 2], np.array([0.5, 1]), 0.9, 0.5)
        np.testing.assert_allclose(a, [0.85, 1])
        np.testing.assert_allclose(targets, [1.35, 2])
        np.testing.assert_allclose(gae([-2], np.array([1]), 1, 1)[0], [-3])
        np.testing.assert_allclose(clipped_surrogate(jnp.array([1.5, 0.5, 0.5, 1.5]),
            jnp.array([1, -1, 1, -1]), 0.2), [1.2, -0.8, 0.5, -1.5])

    def test_behavior_logp_and_seat_credit(self):
        cfg = replace(Config(), gae_lambda=1, gamma=1)
        sim = simulator(cfg.game)
        p = sim.initialize(17, 16)
        ep = sim.play(7, 2, [Player(RULE), Player(RULE), Player(NETWORK, p), Player(RULE)])
        b = trajectory(ep, cfg)
        idx = ep.trace["actor"] == 2
        np.testing.assert_array_equal(b["action"], ep.trace["action"][idx])
        np.testing.assert_allclose(b["target"], ep.points[2] / 10000, atol=1e-6)
        logits, _ = forward(p, b["x"], b["mask"])
        lp = distribution(logits, b["mask"])
        np.testing.assert_allclose(b["logp"], lp[np.arange(len(b["action"])), b["action"]], atol=2e-6)
        tx = optimizer(cfg)
        step = make_update(cfg, tx)
        valid = np.ones(len(b["action"]), bool)
        _, _, first = step(p, tx.init(p), b, valid, None)
        self.assertLess(float(first["approx_kl"]), 1e-6)
        # Alter only the frozen behavior logps. Recomputing them in the loss would yield KL zero.
        _, _, shifted = step(p, tx.init(p), dict(b, logp=b["logp"] - 0.5), valid, None)
        self.assertAlmostEqual(float(shifted["approx_kl"]), float(np.expm1(0.5) - 0.5), places=5)
        self.assertTrue(np.isfinite(list(shifted.values())).all())

    def test_bounded_history_and_seats(self):
        cfg = replace(Config(), curriculum=[{"start": 1, "weights": {"recent": 1}}])
        rng = np.random.default_rng(0)
        policies, history = {"current": {"test": 1}}, []
        snapshot(policies, history, 0, 2)
        for seat in range(4):
            players, names = lineup(cfg, 1, rng, policies, history, seat)
            self.assertEqual(names, ["history-0"] * 3)
            self.assertEqual(len(players), 4)
        for i in (1, 2):
            policies["current"] = {"test": i + 1}
            snapshot(policies, history, i, 2)
        self.assertEqual(history, ["history-1", "history-2"])
        self.assertNotIn("history-0", policies)
        self.assertEqual(policies["history-1"]["test"], 2)
