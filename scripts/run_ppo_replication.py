"""Fixed-budget PPO replications from the frozen ukeire clone."""
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np

from mahjong_rl.agents.controllers import NETWORK, RULE
from mahjong_rl.evaluation.evaluate import evaluate
from mahjong_rl.evaluation.metrics import paired_points
from mahjong_rl.logging import write_csv
from mahjong_rl.simulation import Player
from mahjong_rl.training.checkpointing import read
from mahjong_rl.training.ppo import choice_shift
from mahjong_rl.training.train import train


class ChoiceProbe:
    """Compare both actors on identical observations and score the on-policy critic."""

    def __init__(self, end_seed, cfg):
        self.end_seed = end_seed
        self.cfg = cfg
        self.rows = []

    def collect(self, ep):
        if ep.seed >= self.end_seed:
            return
        t = ep.trace
        choices = (t["actor"] == ep.seat) & (t["mask"].sum(axis=1) > 1)
        if choices.any():
            self.rows.append(dict(x=jax.tree.map(lambda a: a[choices], t["x"]),
                                  mask=t["mask"][choices], value=t["value"][choices],
                                  target=np.full(choices.sum(), ep.reward(self.cfg.reward, self.cfg.score_scale))))

    def metrics(self, policy, clone):
        if not self.rows:
            raise ValueError("Probe panel has no candidate decisions with multiple legal actions")
        batch = jax.tree.map(lambda *xs: np.concatenate(xs), *self.rows)
        n, tv, switch_rate = choice_shift(clone, policy, batch["x"], batch["mask"])
        y = batch["target"]
        error = batch["value"] - y
        return dict(choice_turns=n, mean_choice_tv=tv, top_action_change_rate=switch_rate,
                    critic_rmse=float(np.sqrt(np.mean(error**2))), critic_bias=float(error.mean()),
                    critic_explained_variance=float(1 - error.var()/y.var()) if y.var() > 0 else None,
                    zero_prediction_rmse=float(np.sqrt(np.mean(y**2))))


def checkpoint_status(path, expected, clone):
    cfg, reference, meta = read(path, member="bc")
    if (cfg != expected or meta["kind"] != "training" or reference.keys() != clone.keys()
            or any(not np.array_equal(reference[k], clone[k]) for k in clone)):
        raise ValueError(f"Unexpected run configuration or frozen clone in {path}")
    return meta["info"]["update"]


def replicate(bc_path, original, new_runs, output, updates=460, deals=1024,
              first_deal=21000000, probe_deals=64):
    _, clone, _ = read(bc_path)
    cfg, prior, _ = read(original)
    if cfg.gamma != 1 or cfg.reward != "score" or cfg.game.round_mode != "single":
        raise ValueError("This probe expects undiscounted terminal single-hand score returns.")
    if cfg.updates != updates or checkpoint_status(original, cfg, clone) != updates:
        raise ValueError(f"Expected the original run at update {updates}")

    policies = {"clone": clone, f"seed_{cfg.seed}": prior}
    replications = []
    for seed, folder in new_runs.items():
        arm = replace(cfg, seed=seed)
        path = folder / "latest.npz"
        if path.exists():
            at = checkpoint_status(path, arm, clone)
            if at > updates:
                raise ValueError(f"{path} has passed the fixed endpoint")
            if at < updates:
                train(arm, folder, resume=path, target_updates=updates, measure_choices=True)
        else:
            train(arm, folder, bc=bc_path, measure_choices=True)
        if checkpoint_status(path, arm, clone) != updates:
            raise ValueError(f"Incomplete run at {path}")
        label = f"seed_{seed}"
        policies[label] = read(path)[1]
        replications.append(label)

    games, scores, diagnostics, pairs, panels = [], [], [], [], {}
    for label, params in policies.items():
        print(f"Evaluating {label} on {deals} seat-rotated deals.", flush=True)
        probe = ChoiceProbe(first_deal + min(probe_deals, deals), cfg)
        stats, rows = evaluate(cfg, Player(NETWORK, params), Player(RULE), deals, first_deal,
                               on_episode=probe.collect)
        panels[label] = rows
        games.extend(dict(policy=label, **r) for r in rows)
        scores.append(dict(policy=label, **stats))
        diagnostics.append(dict(policy=label, first_deal=first_deal, probe_deals=min(probe_deals, deals),
                                **probe.metrics(params, clone)))
        if label != "clone":
            pairs.append(dict(policy=label, **paired_points(rows, panels["clone"])))
    # Each deal/seat contributes once to the average across the newly trained policies.
    cells = {}
    for label in replications:
        for r in panels[label]:
            cells.setdefault((r["seed"], r["seat"]), []).append(r["net_points"])
    means = [dict(seed=s, seat=i, net_points=np.mean(v)) for (s, i), v in cells.items()]
    primary = paired_points(means, panels["clone"])
    pairs.append(dict(policy="new_seed_mean", **primary))
    for name, table in [("games", games), ("summary", scores), ("diagnostics", diagnostics), ("paired", pairs)]:
        write_csv(output / f"{name}.csv", table)
    print(f"New-seed mean vs clone: {primary}. Results in {output}", flush=True)


if __name__ == "__main__":
    models = Path("models")
    replicate(models / "ukeire-teacher-bc.npz", models / "ukeire-teacher-ppo-seed42/latest.npz",
              {s: models / f"ukeire-teacher-ppo-seed{s}" for s in (43, 44)},
              Path("results/ukeire-ppo-replication"))
