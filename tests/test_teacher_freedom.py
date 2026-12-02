"""Protect the matched KL experiment and its held-out policy diagnostic."""
from dataclasses import replace
from pathlib import Path
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from mahjong_rl.agents.neural_agent import distribution, forward
from mahjong_rl.config import KLDecay, load_config
from mahjong_rl.simulation import simulator
from mahjong_rl.training.behavior_cloning import validation_mask
from mahjong_rl.training.ppo import make_update, optimizer
from scripts.evaluate_discards import discard_metrics


class TeacherFreedomTests(unittest.TestCase):
    def test_matched_configs_and_weighted_teacher_loss(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        control = load_config(configs / "discard_league.yaml")
        weak = load_config(configs / "discard_league_low_kl.yaml")
        self.assertEqual(control.kl_coef, 0.05)
        self.assertEqual(weak.kl_coef, 0.005)
        self.assertEqual(weak, replace(control, kl_coef=0.005))

        sim = simulator(weak.game, weak.candidate_head)
        params = sim.initialize(0, 8)
        teacher = dict(params, bp=params["bp"].at[1].add(3))
        x = jax.tree.map(lambda spec: jnp.zeros((1, *spec.shape), spec.dtype), sim.features)
        mask = (jnp.arange(sim.actions) < 2)[None, :]
        policy_lp = distribution(forward(params, x, mask)[0], mask)
        teacher_lp = distribution(forward(teacher, x, mask)[0], mask)
        kl = float((jnp.exp(policy_lp) * (policy_lp - teacher_lp)).sum())
        self.assertGreater(kl, 0.1)
        batch = dict(x=x, mask=mask, logp=policy_lp[:, 0], action=jnp.array([0]),
                     adv=jnp.array([1.]), target=jnp.array([0.]))
        def stats(cfg, coefficient=None):
            tx = optimizer(cfg)
            _, _, result = make_update(cfg, tx)(params, tx.init(params), batch, jnp.array([True]),
                                                teacher, coefficient)
            return result
        original, reduced = stats(control), stats(weak)
        for result in (original, reduced):
            self.assertAlmostEqual(float(result["bc_kl"]), kl, places=5)
            self.assertAlmostEqual(float(result["approx_kl"]), 0., places=5)
        self.assertAlmostEqual(float(original["loss"] - reduced["loss"]),
                               (control.kl_coef - weak.kl_coef) * kl, places=5)
        self.assertAlmostEqual(float(stats(control, weak.kl_coef)["loss"]), float(reduced["loss"]), places=6)

    def test_schedule_boundaries_and_config(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        scheduled = load_config(configs / "discard_league_kl_decay.yaml")
        control = load_config(configs / "discard_league.yaml")
        self.assertEqual(replace(scheduled, updates=control.updates, kl_decay=None), control)
        weights = [scheduled.kl_decay.weight(scheduled.kl_coef, u) for u in (1, 20, 21, 80, 200, 460)]
        np.testing.assert_allclose(weights, [0.05, 0.05, 0.04975, 0.035, 0.005, 0.005])
        for bad in (KLDecay(20, 20, 0), KLDecay(0, 20, -0.1), KLDecay(0, 20, 0.06)):
            with self.assertRaises(ValueError):
                replace(control, kl_decay=bad).validate()

    def test_audit_split_and_disagreement(self):
        gids = np.repeat(np.arange(30), 4)
        val = validation_mask(gids, np.random.default_rng(57))
        expected = np.random.default_rng(57).permutation(30)[:3]
        np.testing.assert_array_equal(val, np.isin(gids, expected))
        clone = np.log([[0.8, 0.2], [0.4, 0.6]])
        policy = np.log([[0.6, 0.4], [0.7, 0.3]])
        result = discard_metrics(policy, clone)
        self.assertEqual(result["clone_top_agreement"], 0.5)
        self.assertAlmostEqual(result["mass_on_clone_top"], (0.6 + 0.3) / 2)
        self.assertAlmostEqual(result["kl_to_clone"], (0.6*np.log(0.6/0.8) + 0.4*np.log(0.4/0.2)
                               + 0.7*np.log(0.7/0.4) + 0.3*np.log(0.3/0.6)) / 2)
        self.assertEqual(discard_metrics(clone, clone)["kl_to_clone"], 0.)
