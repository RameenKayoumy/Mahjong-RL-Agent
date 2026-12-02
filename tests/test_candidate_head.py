"""Discard features, paired exams and faithful continuation with the new network."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from mahjax import Action

from mahjong_rl.agents.neural_agent import discard_features, discard_ids, distribution, encode, forward
from mahjong_rl.config import Config
from mahjong_rl.evaluation.metrics import paired_points
from mahjong_rl.simulation import simulator
from mahjong_rl.training import checkpointing


class CandidateHeadTests(unittest.TestCase):
    def test_features_follow_actual_discard(self):
        sim = simulator()
        obs = sim.env.observe(sim.init(jax.random.PRNGKey(10)))
        obs = dict(obs, last_draw=jnp.int8(34), riichi=jnp.array([0, 1, 0, 0], bool),
                   tiles_seen=jnp.zeros(34, int).at[5].set(2),
                   discard_can_win=jnp.full((34, 34), -1).at[4, 5].set(1),
                   discard_shanten=jnp.full((34, 3), 3).at[4, 1].set(1),
                   melds=jnp.full((3, 4, 4), -1))
        rivers = jnp.zeros((4, 34)).at[1, 4].set(1)
        rows = np.asarray(discard_features(obs, rivers))
        # Normal five, red five, and discarding the red draw have the same waits and safety.
        np.testing.assert_array_equal(rows[4, :12], rows[34, :12])
        np.testing.assert_array_equal(rows[34, :-1], rows[-1, :-1])
        self.assertEqual(tuple(rows[34, [0, 4, 5, 8, 9, 12, 13, 14]]), (1, 1, 2, 1, 0, 1, 1, 0))
        self.assertEqual(rows[-1, -1], 1)
        self.assertEqual(discard_ids()[-1], Action.TSUMOGIRI)
        obs["melds"] = obs["melds"].at[0, 0, 0].set(Action.PON)
        self.assertEqual(discard_features(obs, rivers)[4, 0], 3)

    def test_batched_mask_and_checkpoint(self):
        cfg = replace(Config(), candidate_head=True, width=12)
        sim = simulator(cfg.game, True)
        p = sim.initialize(0, cfg.width)
        state = sim.init(jax.random.PRNGKey(3))
        x = encode(sim.env.observe(state), True)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "policy.npz"
            checkpointing.save(path, cfg, {"current": p})
            restored_cfg, restored, meta = checkpointing.read(path)
        self.assertTrue(restored_cfg.candidate_head)
        self.assertEqual(meta["encoder"], "public-discard-candidates-v1")
        mask = state.legal_action_mask
        logits, value = forward(p, x, mask)
        bx = jax.tree.map(lambda a: jnp.stack([a, a]), x)
        batch, values = forward(restored, bx, jnp.stack([mask, mask]))
        np.testing.assert_allclose(batch[0], logits, atol=2e-5)
        np.testing.assert_allclose(values[0], value, atol=2e-5)
        np.testing.assert_array_equal(jnp.exp(distribution(batch, mask))[:, ~mask], 0)
        self.assertTrue(np.isfinite(logits).all())

    def test_paired_exam(self):
        rows = [dict(seed=d, seat=s, net_points=s+d) for d in range(8) for s in range(4)]
        reference = [dict(r, net_points=r["net_points"] - 100) for r in reversed(rows)]
        self.assertEqual(paired_points(rows, reference),
                         dict(deals=8, paired_net_points=100, ci_low=100, ci_high=100))
        with self.assertRaises(ValueError):
            paired_points(rows, reference[:-1])
