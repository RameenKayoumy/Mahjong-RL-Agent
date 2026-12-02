"""Regression checks for tier behavior, public inputs, legal moves and routing."""
import unittest
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from mahjax import Action

from mahjong_rl.agents import rule_based_agent
from mahjong_rl.agents.controllers import BASELINES
from mahjong_rl.config import Config, Game
from mahjong_rl.evaluation.evaluate import resolve
from mahjong_rl.simulation import simulator
from mahjong_rl.training.opponents import lineup


class HeuristicBotTests(unittest.TestCase):
    def setUp(self):
        self.obs = dict(
            hand=jnp.zeros(34, jnp.int8).at[27].set(1).at[4].set(2),
            last_draw=jnp.int8(34),  # red five of characters
            discard_shanten=jnp.full((34, 3), 4).at[4, 0].set(0),
        )
        self.keys = jax.random.split(jax.random.PRNGKey(7), 128)

    def actions(self, bot, legal):
        mask = jnp.zeros(Action.NUM_ACTION, bool).at[jnp.array(legal)].set(True)
        acts = np.asarray(jax.vmap(lambda k: bot(self.obs, mask, k))(self.keys))
        self.assertTrue(np.isin(acts, legal).all())
        return acts

    def test_discard_strategies_and_red_draw(self):
        for five in (34, Action.TSUMOGIRI):
            choices = [27, five]
            self.assertTrue(np.all(self.actions(rule_based_agent.easy, choices) == 27))
            efficient = np.count_nonzero(self.actions(rule_based_agent.medium, choices) == five)
            self.assertGreater(efficient, 90)
            self.assertLess(efficient, len(self.keys))

    def test_win_riichi_pass_and_forced_action(self):
        for bot in (rule_based_agent.easy, rule_based_agent.medium):
            for legal, expected in (
                ([Action.PASS, Action.RON], Action.RON),
                ([4, Action.RIICHI, Action.TSUMO], Action.TSUMO),
                ([4, Action.RIICHI], Action.RIICHI),
                ([Action.PON_RED, Action.PASS], Action.PASS),
                ([Action.DUMMY], Action.DUMMY),
            ):
                self.assertTrue(np.all(self.actions(bot, legal) == expected))

    def test_training_selection_and_red_four_player_game(self):
        cfg = Config(game=Game("red_4p"))
        self.assertEqual(resolve("hard", cfg), resolve("rule", cfg))
        policy = simulator(cfg.game).initialize(1, 8)
        for name in ("easy", "medium", "hard"):
            stage = {"start": 1, "weights": {name: 1}}
            players, labels = lineup(replace(cfg, curriculum=[stage]).validate(), 1,
                                     np.random.default_rng(2), {"current": policy}, [], 2)
            self.assertEqual(labels, [name] * 3)
            self.assertEqual([p.kind for i, p in enumerate(players) if i != 2], [BASELINES[name]] * 3)
        mixed = [resolve(n, cfg) for n in ("easy", "medium", "hard", "random")]
        ep = simulator(cfg.game).play(13, 0, mixed)
        self.assertEqual(ep.hands, 1)
        self.assertTrue(ep.trace["mask"][np.arange(ep.steps), ep.trace["action"]].all())
