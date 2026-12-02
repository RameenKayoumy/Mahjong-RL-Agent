"""Small CPU experiment covering resume, inference, evaluation, cloning and plotting."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import jax
import numpy as np

from mahjong_rl.config import Config, KLDecay
from mahjong_rl.evaluation.evaluate import evaluate
from mahjong_rl.simulation import RANDOM, RULE, NETWORK, Player, simulator
from mahjong_rl.training.behavior_cloning import clone, collect
from mahjong_rl.training import checkpointing
from mahjong_rl.training.checkpointing import read, save
from mahjong_rl.training.ppo import optimizer
from mahjong_rl.training.train import train
from scripts.plot_results import plot


class WorkflowTests(unittest.TestCase):
    def test_legacy_evaluation_panels_on_resume(self):
        cfg = replace(Config(), width=8)
        current = simulator(cfg.game).initialize(1, cfg.width)
        adam = optimizer(cfg).init(current)
        info = {"eval_log": [{"update": 10, "opponent": "medium"}], "best_update": 10}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "latest.npz"
            for panel in (["easy", "medium", "hard"], ["random", "rule"], ["medium"]):
                with self.subTest(panel=panel):
                    explicit = replace(cfg, eval_opponents=panel)
                    save(path, explicit, {"current": current}, kind="training", info=info, opt_state=adam)
                    restored, _, meta = read(path)
                    self.assertEqual(restored.eval_opponents, panel)
                    with np.load(path, allow_pickle=False) as archive:
                        arrays = {k: archive[k] for k in archive.files if k != "manifest"}
                    del meta["eval_schedule_version"]
                    checkpointing.write_archive(path, meta, arrays)
                    legacy, _, history, _ = read(path, resume=True)
                    self.assertEqual(legacy.eval_opponents, panel if panel == ["medium"] else ["hard"])
                    self.assertEqual(history, info)
                    self.assertEqual(read(path)[0], legacy)  # replication also inherits this schedule

    def test_evaluation_fills_large_batches_across_deals(self):
        cfg = replace(Config(), num_envs=8)
        sim = simulator(cfg.game)
        with patch.object(sim, "play_many", wraps=sim.play_many) as play:
            stats, rows = evaluate(cfg, Player(RANDOM), Player(RULE), deals=3, seed=50)
        self.assertEqual([len(call.args[0]) for call in play.call_args_list], [8, 4])
        self.assertEqual([(r["seed"], r["seat"]) for r in rows],
                         [(seed, seat) for seed in range(50, 53) for seat in range(4)])
        self.assertEqual((stats["deals"], stats["games"]), (3, 12))

    def test_policy_read_during_checkpoint_replacement(self):
        config = replace(Config(), width=8)
        sim = simulator(config.game)
        first, second = [sim.initialize(seed, 8) for seed in (1, 2)]
        validate = checkpointing.validate
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "latest.npz"
            save(path, config, {"current": first})

            def publish_next(manifest, cfg):
                validate(manifest, cfg)
                save(path, cfg, {"current": second})

            with patch.object(checkpointing, "validate", side_effect=publish_next):
                _, in_flight, _ = read(path)
            np.testing.assert_array_equal(in_flight["pi"], first["pi"])
            np.testing.assert_array_equal(read(path)[1]["pi"], second["pi"])

    def test_resume_replays_update_and_exports_policy(self):
        cfg = replace(Config(), width=16, updates=2, num_envs=2, rollout_length=20,
                      epochs=1, minibatch=16, snapshot_every=1, eval_every=0)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            complete = train(cfg, root / "control")
            path = train(replace(cfg, updates=1), root / "resume")
            _, frozen, _ = read(str(path) + "#history-1")
            train(None, None, resume=path, target_updates=2)
            _, policies, info, opt = read(path, resume=True)
            _, control, original, other_opt = read(complete, resume=True)
            for x, y in zip(jax.tree.leaves((policies, opt)), jax.tree.leaves((control, other_opt)), strict=True):
                np.testing.assert_array_equal(x, y)
            for k, a in frozen.items():
                np.testing.assert_array_equal(a, policies["history-1"][k])
            self.assertEqual(info["rng"], original["rng"])
            self.assertGreater(info["train_log"][-1]["parameter_delta"], 0)
            self.assertEqual(info["update"], 2)
            self.assertTrue(np.any(np.asarray(policies["current"]["pi"]) != policies["initial"]["pi"]))
            stats, rows = evaluate(cfg, Player(NETWORK, policies["current"]), Player(RULE), 1, 99)
            self.assertEqual([r["seat"] for r in rows], list(range(4)))
            self.assertEqual(stats["games"], 4)
            save(root / "agent.npz", cfg, {"current": policies["current"]})
            plot([path.parent], root / "plot.png")
            self.assertTrue((root / "plot.png").read_bytes().startswith(b"\x89PNG"))
            from mahjong_rl.ui import create_app
            with patch.dict("os.environ", MAHJONG_POLICY=str(root / "agent.npz")), patch("mahjax.ui.app._warm_in_background"):
                app = create_app()
            agent = app.state.registry.resolve("no_red_4p", "trained")
            state = simulator(cfg.game).init(jax.random.PRNGKey(0))
            self.assertTrue(state.legal_action_mask[agent.act(state, jax.random.PRNGKey(1))])

    def test_clone_then_regularized_ppo(self):
        cfg = replace(Config(), width=16, updates=1, num_envs=1, rollout_length=12,
                      epochs=1, minibatch=16, eval_deals=1, eval_every=1, kl_coef=0.1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds, bc = root / "demo.npz", root / "bc.npz"
            collect(cfg, 2, ds)
            clone(cfg, ds, bc)
            _, teacher, _ = read(bc)
            path = train(cfg, root / "rl", bc=bc)
            _, policies, info, _ = read(path, resume=True)
            for k, a in teacher.items():
                np.testing.assert_array_equal(a, policies["bc"][k])
            self.assertTrue(np.isfinite(info["train_log"][0]["bc_kl"]))
            self.assertIn("best", policies)
            self.assertEqual([(r["update"], r["opponent"]) for r in info["eval_log"]],
                             [(0, "hard"), (1, "hard")])
            # A scheduled run restored inside the decay must use the absolute update.
            scheduled = replace(cfg, updates=2, eval_every=0, kl_decay=KLDecay(1, 3, 0.01))
            interrupted = train(scheduled, root / "decay", bc=bc)
            train(None, None, resume=interrupted, target_updates=3)
            complete = train(replace(scheduled, updates=3), root / "uninterrupted", bc=bc)
            restored_cfg, restored, after, adam = read(interrupted, resume=True)
            _, expected, control, expected_adam = read(complete, resume=True)
            self.assertEqual(restored_cfg.kl_decay, scheduled.kl_decay)
            np.testing.assert_allclose([r["kl_weight"] for r in after["train_log"]], [0.1, 0.055, 0.01])
            self.assertEqual(after["rng"], control["rng"])
            for a, b in zip(jax.tree.leaves((restored, adam)), jax.tree.leaves((expected, expected_adam)), strict=True):
                np.testing.assert_array_equal(a, b)
