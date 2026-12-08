import csv
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import evaluate_head_to_head as exam


class HeadToHeadTests(unittest.TestCase):
    def test_seat_balance_sign_and_resume(self):
        # Fixed seat advantage cancels over the rotations. The common zero-sum
        # checkpoint effect varies by opening so replicating seats in the CI is detectable.
        first, count = 10, 9
        seen = {seed: [] for seed in range(first, first + count)}

        def play_many(tables, workers):
            episodes = []
            for seed, seat, players in tables:
                seats = tuple(i for i, p in enumerate(players) if p.params == "new")
                seen[seed].append(seats)
                points = np.array([s * 100 - 150 + (seed if s in seats else -seed) for s in range(4)])
                episodes.append(SimpleNamespace(seed=seed, seat=seat, hands=1, points=points))
            return episodes

        sim = Mock(play_many=play_many)
        cfg = SimpleNamespace(game=SimpleNamespace(round_mode="single", env_id="no_red_4p"),
                              candidate_head=True, ukeire=True)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            new, old, out = root / "new", root / "old", root / "out"
            new.write_bytes(b"new")
            old.write_bytes(b"old")
            with patch.object(exam, "simulator", return_value=sim), patch.object(
                    exam, "read", side_effect=lambda path: (cfg, path.name, {})):
                exam.run(new, old, first, count, 4, out)
                for seats in seen.values():
                    self.assertEqual(seats, list(combinations(range(4), 2)))
                with (out / "summary.csv").open(newline="") as f:
                    row, = csv.DictReader(f)
                self.assertEqual(int(row["hands"]), 6 * count)
                self.assertEqual(float(row["candidate_net_points"]), 14)
                self.assertEqual(float(row["reference_net_points"]), -14)
                rng = np.random.default_rng(123)
                draws = rng.choice(2 * np.arange(first, first + count), size=(2000, count)).mean(axis=1)
                np.testing.assert_allclose([float(row[k]) for k in ("ci_low", "ci_high")],
                                           np.percentile(draws, [2.5, 97.5]))
                with patch.object(exam, "play_block", side_effect=AssertionError("Replayed a cached block")):
                    exam.run(new, old, first, count, 4, out)
                    with self.assertRaisesRegex(ValueError, "Different protocol"):
                        exam.run(old, new, first, count, 4, out)
