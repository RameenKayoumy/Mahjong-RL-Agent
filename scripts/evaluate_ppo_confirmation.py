"""Matched confirmation panel for two frozen PPO policies against the frozen clone."""
import hashlib
import json
from pathlib import Path

import numpy as np

from mahjong_rl.agents.controllers import BASELINES, NETWORK
from mahjong_rl.evaluation.evaluate import evaluate
from mahjong_rl.evaluation.metrics import choice_value_metrics, paired_points, summarize
from mahjong_rl.logging import write_csv
from mahjong_rl.simulation import Player
from mahjong_rl.training.checkpointing import read, write_archive


def confirm(models, output, first_deal=22000000, deals=4096, block_size=64):
    clone_path = models / "ukeire-teacher-bc.npz"
    cfg, clone, meta = read(clone_path)
    if (meta["kind"] != "bc" or cfg.game.env_id != "no_red_4p" or cfg.game.round_mode != "single"
            or cfg.reward != "score" or not cfg.ukeire):
        raise ValueError("Expected the single-hand no-red ukeire behavior clone")
    policies = {"clone": (clone_path, clone)}
    for seed in (43, 44):
        path = models / f"ukeire-teacher-ppo-seed{seed}/latest.npz"
        arm, params, meta = read(path)
        if (meta["kind"] != "training" or meta["info"]["update"] != 460 or arm.seed != seed
                or arm.game != cfg.game or not arm.ukeire):
            raise ValueError(f"Unexpected final policy in {path}")
        frozen = read(path, member="bc")[1]
        if frozen.keys() != clone.keys() or any(not np.array_equal(frozen[k], clone[k]) for k in clone):
            raise ValueError(f"{path} used a different reference clone")
        policies[f"seed_{seed}"] = (path, params)

    panels = matched_panels(cfg, policies, output, first_deal, deals, block_size)
    baseline = panels["clone"]
    paired = [dict(policy=label, **paired_points(rows, baseline))
              for label, rows in panels.items() if label != "clone"]
    primary = paired_points(mean_panel(panels["seed_43"], panels["seed_44"]), baseline)
    paired.append(dict(policy="new_seed_mean", **primary))
    write_csv(output / "paired.csv", paired)
    print(f"Mean PPO gain over clone: {primary}. Results in {output}", flush=True)


def mean_panel(first, second):
    """Average two policies on identically ordered, complete seat rotations."""
    return [dict(seed=a["seed"], seat=a["seat"], net_points=(a["net_points"] + b["net_points"]) / 2)
            for a, b in zip(first, second, strict=True)]


def matched_panels(cfg, policies, output, first_deal, deals, block_size, *, score_critics=False, opponent="hard"):
    if opponent not in BASELINES:
        raise ValueError(f"Unknown fixed evaluation opponent: {opponent}")
    bot = Player(BASELINES[opponent])
    protocol = dict(first_deal=first_deal, deals=deals, block_size=block_size, opponent=opponent,
                    checkpoints={label: hashlib.sha256(path.read_bytes()).hexdigest()
                                 for label, (path, _) in policies.items()})
    if score_critics:
        protocol["critic_diagnostics"] = "choice-net-points-v1"
    panels = {label: [] for label in policies}
    for start in range(first_deal, first_deal + deals, block_size):
        count = min(block_size, first_deal + deals - start)
        block = output / "blocks" / f"{start}.npz"
        if block.exists():
            with np.load(block, allow_pickle=False) as archive:
                if json.loads(str(archive["manifest"])) != protocol:
                    raise ValueError(f"Checkpoint or panel differs from saved block {block}")
                rows = json.loads(str(archive["rows"]))
        else:
            rows = {}
            for label, (_, params) in policies.items():
                _, rows[label] = evaluate(cfg, Player(NETWORK, params), bot, count, start,
                                          score_critic=score_critics)
            write_archive(block, protocol, {"rows": np.array(json.dumps(rows, allow_nan=False))})
        expected = [(s, i) for s in range(start, start + count) for i in range(4)]
        for label in policies:
            if [(r["seed"], r["seat"]) for r in rows[label]] != expected:
                raise ValueError(f"Invalid deal/seat coverage in {block} for {label}")
            panels[label].extend(rows[label])
        print(f"{start + count - first_deal}/{deals} matched deals complete", flush=True)

    write_csv(output / "games.csv", [dict(policy=k, opponent=opponent, **r) for k, rows in panels.items() for r in rows])
    write_csv(output / "summary.csv", [dict(policy=k, opponent=opponent, **summarize(rows)) for k, rows in panels.items()])
    if score_critics:
        write_csv(output / "critic.csv", [dict(policy=k, **choice_value_metrics(rows)) for k, rows in panels.items()])
    return panels


if __name__ == "__main__":
    confirm(Path("models"), Path("results/ukeire-ppo-confirmation"))
