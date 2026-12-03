import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mahjong_rl.agents.controllers import HARD_UKEIRE
from mahjong_rl.config import Config
from scripts import evaluate_ukeire_transfer as study
from scripts.evaluate_ppo_confirmation import matched_panels


class UkeireTransferTests(unittest.TestCase):
    def test_missing_and_replaced_archives_fail_before_loading(self):
        with TemporaryDirectory() as tmp:
            runs = Path(tmp)
            with self.assertRaisesRegex(FileNotFoundError, "starting-clone"):
                study.load_frozen_policies(runs)
            (runs / "starting-clone.npz").write_bytes(b"a different policy")
            with self.assertRaisesRegex(ValueError, "differs from the frozen archive"):
                study.load_frozen_policies(runs)

    def test_resumed_transfer_preserves_opponent_and_all_five_fits(self):
        cfg = Config()
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            labels = ["clone", *(f"seed_{s}" for s in study.SEEDS)]
            policies = {}
            for idx, label in enumerate(labels):
                path = output / f"{label}.npz"
                path.write_bytes(label.encode())
                policies[label] = (path, idx)

            def evaluate(cfg, candidate, opponent, deals, start, **kwargs):
                self.assertEqual(opponent.kind, HARD_UKEIRE)
                rows = []
                for opening in range(start, start + deals):
                    for seat in range(4):
                        points = candidate.params * 100 + seat
                        rows.append(dict(seed=opening, seat=seat, net_points=points,
                                         final_points=25000+points, reward=points/10000,
                                         env_id="no_red_4p", round_mode="single", objective="score",
                                         score_scale=10000, hands=1, wins=0, deal_ins=0, placement=2,
                                         ukeire_overrides=0, opponent_ukeire_overrides=3))
                return {}, rows

            def interrupt(cfg, candidate, opponent, deals, start, **kwargs):
                if start == 104:
                    raise KeyboardInterrupt
                return evaluate(cfg, candidate, opponent, deals, start, **kwargs)

            with patch("scripts.evaluate_ppo_confirmation.evaluate", side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    study.evaluate_transfer(cfg, policies, output, 100, 8, 4)
            self.assertFalse((output / "transfer.csv").exists())
            with self.assertRaisesRegex(ValueError, "differs from saved block"):
                matched_panels(cfg, policies, output, 100, 8, 4)  # Default hard cannot reuse this block.
            with patch("scripts.evaluate_ppo_confirmation.evaluate", side_effect=evaluate) as resume:
                primary = study.evaluate_transfer(cfg, policies, output, 100, 8, 4)
            self.assertEqual([c.args[4] for c in resume.call_args_list], [104] * 6)
            self.assertEqual((primary["mean_gain"], primary["positive_seeds"]), (300, 5))
            with (output / "per_seed.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([int(r["seed"]) for r in rows], list(study.SEEDS))
            self.assertEqual({r["opponent"] for r in rows}, {"hard_ukeire"})
            with (output / "summary.csv").open(newline="") as f:
                for row in csv.DictReader(f):
                    self.assertEqual(row["opponent"], "hard_ukeire")
                    self.assertEqual(float(row["opponent_ukeire_overrides_per_hand"]), 3)
