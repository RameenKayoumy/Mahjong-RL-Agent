import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mahjong_rl.config import Config
from scripts.run_ppo_replication import ChoiceProbe


class ChoiceProbeTests(unittest.TestCase):
    def test_only_candidate_choices_predict_own_held_out_returns(self):
        probe = ChoiceProbe(102, Config())
        def episode(seed, outcome):
            return SimpleNamespace(seed=seed, seat=1, reward=lambda objective, scale: outcome,
                trace=dict(actor=np.array([1, 0, 1]), mask=np.array([[1,1],[1,1],[0,1]], bool),
                           value=np.array([outcome, 99., 99.]), x={"board":np.zeros((3,1))}))
        for seed, outcome in [(100, -1.), (101, 1.), (102, 9.)]:
            probe.collect(episode(seed, outcome))
        def probs(p, x, mask):
            return np.tile(p, (len(mask), 1))
        with patch("mahjong_rl.training.ppo.choice_probabilities", probs):
            r = probe.metrics([.2, .8], [.6, .4])
        self.assertEqual(r["choice_turns"], 2)
        self.assertAlmostEqual(r["mean_choice_tv"], .4)
        self.assertEqual(r["top_action_change_rate"], 1.)
        self.assertEqual(r["critic_explained_variance"], 1.)
        self.assertEqual(r["critic_rmse"], 0.)
        self.assertEqual(r["zero_prediction_rmse"], 1.)
