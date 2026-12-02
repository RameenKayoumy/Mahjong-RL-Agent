import csv
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from mahjong_rl.agents.neural_agent import encode, forward, with_public_critic
from mahjong_rl.config import Config
from mahjong_rl.evaluation.metrics import choice_value_metrics, choice_value_sums
from mahjong_rl.simulation import simulator
from mahjong_rl.training.checkpointing import read, save
from mahjong_rl.training.ppo import optimize
from mahjong_rl.training.train import train
from scripts.run_critic_comparison import run
from scripts.run_lambda_comparison import score_comparison


class PublicCriticTests(unittest.TestCase):
    def test_primary_endpoint_pairs_by_training_seed_and_weights_both_equally(self):
        def panel(offset):
            return [dict(seed=d, seat=s, net_points=100*d + 10*s + offset)
                    for d in range(8) for s in range(4)]
        panels = dict(clone=panel(0), control_43=panel(900), control_44=panel(-800),
                      public_critic_43=panel(1020), public_critic_44=panel(-820))
        with TemporaryDirectory() as tmp:
            primary = score_comparison(panels, "public_critic", Path(tmp))
            with (Path(tmp) / "paired.csv").open(newline="", encoding="utf8") as f:
                effects = {(r["policy"], r["reference"]): float(r["paired_net_points"]) for r in csv.DictReader(f)}
        self.assertEqual(effects["public_critic_43", "control_43"], 120.)
        self.assertEqual(effects["public_critic_44", "control_44"], -20.)
        self.assertEqual(primary, dict(deals=8, paired_net_points=50., ci_low=50., ci_high=50.))

    def test_inputs_can_change_only_the_value_at_fixed_parameters(self):
        with self.assertRaisesRegex(ValueError, "requires ukeire"):
            replace(Config(), public_critic=True).validate()
        sim = simulator(Config().game, True, True)
        state = sim.init(jax.random.PRNGKey(83))
        x = encode(sim.env.observe(state), True, True)
        p = sim.initialize(2, 8)
        enriched = with_public_critic(p)
        changed = dict(enriched, public_value_w=jnp.array([2., 0., 0., 0., 0., 0.]))
        logits, v = forward(p, x, state.legal_action_mask)
        act, new_v = forward(changed, x, state.legal_action_mask)
        np.testing.assert_array_equal(logits, act)
        self.assertGreater(float(x["board"][-4]), 0)
        self.assertAlmostEqual(float(new_v - v), 2 * float(x["board"][-4]), places=5)

    def test_diagnostics_use_only_the_evaluated_seats_choice_turns(self):
        episode = SimpleNamespace(seat=1, points=np.array([-6000, 2000, 2000, 2000]),
            trace=dict(actor=np.array([0, 1, 1, 1]), mask=np.array([[1,1],[0,1],[1,1],[1,1]], bool),
                       value=np.array([99, 99, 0, .4])))
        first = choice_value_sums(episode, 10000.)
        self.assertEqual(first["choices"], 2)
        episode.points[1] = 0
        second = choice_value_sums(episode, 10000.)
        metrics = choice_value_metrics([first, second])
        self.assertEqual(metrics["choices"], 4)
        self.assertEqual(metrics["bias_points"], 1000)
        self.assertAlmostEqual(metrics["rmse_points"], np.sqrt(6_000_000))
        self.assertEqual(metrics["explained_variance"], -4.)

    def test_two_seed_workflow_resumes_and_reuses_finished_panel(self):
        cfg = replace(Config(), candidate_head=True, ukeire=True, width=8, updates=2, epochs=1,
                      rollout_length=8, minibatch=16, num_envs=1, eval_every=0, kl_coef=.05,
                      curriculum=[{"start": 1, "weights": {"hard": .5, "recent": .25, "older": .25}}])
        with TemporaryDirectory() as tmp:
            models = Path(tmp) / "models"
            output = Path(tmp) / "results"
            clone_path = models / "ukeire-teacher-bc.npz"
            clone = simulator(cfg.game, True, True).initialize(4, cfg.width)
            save(clone_path, cfg, {"current": clone}, kind="bc")
            for seed in (43, 44):
                train(replace(cfg, seed=seed), models / f"ukeire-teacher-ppo-seed{seed}",
                      bc=clone_path, measure_choices=True)

            def interrupt_second_update(*args, **kwargs):
                if kwargs["update_number"] == 2:
                    raise KeyboardInterrupt
                return optimize(*args, **kwargs)

            options = dict(updates=2, deals=1, first_deal=112, block=1)
            with patch("mahjong_rl.training.train.optimize", side_effect=interrupt_second_update):
                with self.assertRaises(KeyboardInterrupt):
                    run(models, output, **options)
            endpoint = models / "ukeire-ppo-public-critic-seed43" / "latest.npz"
            self.assertEqual(read(endpoint)[2]["info"]["update"], 1)
            run(models, output, **options)
            arm, policies, info, _ = read(endpoint, resume=True)
            self.assertTrue(arm.public_critic)
            self.assertEqual(info["update"], 2)
            self.assertGreater(info["train_log"][-1]["public_value_weight_norm"], 0.)
            for k, v in with_public_critic(clone).items():
                np.testing.assert_array_equal(policies["bc"][k], v)
            with patch("scripts.run_lambda_comparison.train", side_effect=AssertionError), \
                    patch("scripts.evaluate_ppo_confirmation.evaluate", side_effect=AssertionError):
                run(models, output, **options)
            def rows(name):
                with (output / name).open(newline="", encoding="utf8") as f:
                    return list(csv.DictReader(f))
            self.assertEqual(len(rows("games.csv")), 5 * 4)
            self.assertTrue(all(float(r["rmse_points"]) >= 0 for r in rows("critic.csv")))
            self.assertEqual(len(rows("training_budget.csv")), 4)
            self.assertIn(("public_critic_mean", "control_mean"),
                          [(r["policy"], r["reference"]) for r in rows("paired.csv")])
