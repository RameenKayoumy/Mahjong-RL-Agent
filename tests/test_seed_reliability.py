import csv
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from mahjong_rl.training.checkpointing import read
from scripts import run_seed_reliability as study
from scripts.evaluate_ppo_confirmation import evaluate


class SeedReliabilityTests(unittest.TestCase):
    def test_between_seed_spread_survives_pairing_and_seat_rotation(self):
        clone = [dict(seed=d, seat=s, net_points=100*d + s) for d in range(8) for s in range(4)]
        panels = {"clone": clone}
        offsets = [-100, -50, 0, 50, 100]
        for seed, delta in zip(study.SEEDS, offsets, strict=True):
            panels[f"seed_{seed}"] = [
                dict(r, net_points=r["net_points"] + delta + (2*r["seat"] - 3)*100) for r in reversed(clone)]
        primary, rows = study.summarize_seeds(panels, study.SEEDS)
        self.assertEqual([r["paired_net_points"] for r in rows], offsets)
        self.assertEqual(primary["positive_seeds"], 2)
        self.assertEqual(primary["mean_gain"], 0)
        self.assertEqual((primary["deal_only_ci_low"], primary["deal_only_ci_high"]), (0, 0))
        self.assertLess(primary["seed_deal_ci_low"], 0)
        self.assertGreater(primary["seed_deal_ci_high"], 0)
        panels["seed_46"].pop()
        with self.assertRaisesRegex(ValueError, "same unique deal/seat"):
            study.summarize_seeds(panels, study.SEEDS)

    def test_shared_openings_keep_their_variation_across_cloned_rows(self):
        clone = [dict(seed=d, seat=s, net_points=0) for d in range(8) for s in range(4)]
        varied = [dict(r, net_points=100 if r["seed"] % 2 else -100) for r in clone]
        panels = {f"seed_{seed}": varied for seed in study.SEEDS}
        primary, _ = study.summarize_seeds(dict(clone=clone, **panels), study.SEEDS)
        # With identical fits the only variation is which eight openings were sampled.
        self.assertEqual(primary["seed_gain_sd"], 0)
        self.assertEqual((primary["seed_deal_ci_low"], primary["seed_deal_ci_high"]), (-75, 75))

    def test_small_real_run_resumes_without_refitting_or_replaying_finished_deals(self):
        cfg, clone = study.load_source(study.STARTER)
        smoke = replace(cfg, updates=1, epochs=1, eval_every=0, rollout_length=8,
                        num_envs=2, minibatch=16)
        with TemporaryDirectory() as tmp:
            runs, output = Path(tmp) / "models", Path(tmp) / "results"
            with (patch.object(study, "RUNS", runs), patch.object(study, "OUTPUT", output),
                  patch.object(study, "SEEDS", (701, 702)), patch.object(study, "FIRST_DEAL", 9100),
                  patch.object(study, "DEALS", 2), patch.object(study, "BLOCK_SIZE", 1),
                  patch.object(study, "load_source", return_value=(smoke, clone))):
                def stop_at_second_opening(cfg, candidate, opponent, deals, seed, **kwargs):
                    if seed == 9101:
                        raise KeyboardInterrupt
                    return evaluate(cfg, candidate, opponent, deals, seed, **kwargs)

                with patch("scripts.evaluate_ppo_confirmation.evaluate", side_effect=stop_at_second_opening):
                    with self.assertRaises(KeyboardInterrupt):
                        study.run()
                self.assertTrue((output / "blocks/9100.npz").exists())
                self.assertFalse((output / "reliability.csv").exists())
                with (patch("scripts.run_lambda_comparison.train", side_effect=AssertionError("refitted")),
                      patch("scripts.evaluate_ppo_confirmation.evaluate", wraps=evaluate) as resume_eval):
                    study.run()
                self.assertEqual([c.args[4] for c in resume_eval.call_args_list], [9101]*3)
                for seed in (701, 702):
                    path = runs / f"seed-{seed}" / "latest.npz"
                    arm, frozen, meta = read(path, member="bc")
                    self.assertEqual(arm, replace(smoke, seed=seed))
                    self.assertEqual(meta["info"]["update"], 1)
                    self.assertGreater(meta["info"]["train_log"][0]["parameter_delta"], 0)
                    for name in clone:
                        np.testing.assert_array_equal(frozen[name], clone[name])
                with (output / "games.csv").open(newline="") as f:
                    games = list(csv.DictReader(f))
                self.assertEqual(len(games), 24)
                with (output / "reliability.csv").open(newline="") as f:
                    result, = csv.DictReader(f)
                self.assertEqual((int(result["training_seeds"]), int(result["deals"])), (2, 2))
