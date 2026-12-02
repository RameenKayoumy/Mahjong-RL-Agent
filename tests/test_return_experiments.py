import unittest
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
from mahjax import Action

from mahjong_rl.training.ppo import gae
from scripts.run_public_critic_probe import predictors, ridge_prediction


class ReturnExperimentTests(unittest.TestCase):
    def test_lambda_one_returns_do_not_depend_on_old_critic(self):
        values = np.array([.8, -.1, .3, -.5], dtype=np.float32)
        advantages, targets = gae([0, 0, 0, -.23], values, gamma=1., lam=1.)
        np.testing.assert_allclose(targets, -.23, atol=1e-6)
        np.testing.assert_allclose(advantages, -.23-values, atol=1e-6)

    def test_probe_uses_only_legal_minimum_shanten_candidates(self):
        board = jnp.zeros((2, 8)).at[:, -4].set(.4).at[0, -1].set(1)
        rows = jnp.zeros((2, 38, 15)).at[:, :, 0].set(2)
        rows = rows.at[:, 1:3, 0].set(1).at[:, 1, 5].set(3).at[:, 0, 9].set(1)
        x = dict(board=board, discards=rows, ukeire=jnp.zeros((2, 38)).at[:, :3].set(jnp.array([30, 5, 50])))
        mask = jnp.zeros((2, Action.NUM_ACTION), bool).at[:, :2].set(True)
        with patch("scripts.run_public_critic_probe.shared_latent", return_value=jnp.zeros((2, 3))):
            result = predictors.__wrapped__({}, x, mask)
        np.testing.assert_allclose(result[:, -6:], [[.4,1,1,1,5,3],[.4,1,0,0,0,0]])

    def test_ridge_constant_feature_has_unpenalized_intercept(self):
        p = ridge_prediction(np.ones((4, 1)), np.array([1.,2.,3.,4.]), np.ones((2, 1)))
        np.testing.assert_allclose(p, [2.5, 2.5])
