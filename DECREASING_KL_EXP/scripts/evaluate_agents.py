"""Evaluate a candidate against one or more fixed three-opponent tables."""
import argparse
from pathlib import Path
from dataclasses import replace
from mahjong_rl.agents.controllers import BASELINES
from mahjong_rl.config import load_config
from mahjong_rl.evaluation.evaluate import evaluate, resolve
from mahjong_rl.evaluation.metrics import paired_points
from mahjong_rl.logging import write_csv
from mahjong_rl.training.checkpointing import read


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", help=f"One of {', '.join(BASELINES)}, or path.npz[#member]")
    p.add_argument("--against", nargs="+", default=["random", "rule"])
    p.add_argument("--compare", nargs="+", default=[], help="Reference candidates on the same deals and seats")
    p.add_argument("--deals", type=int, default=8, help="Each deal is played from four seats")
    p.add_argument("--seed", type=int, default=2000000)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--config", help="Rules/objective for baseline-only evaluation")
    p.add_argument("--output", default="results/evaluation")
    a = p.parse_args()
    cfg = load_config(a.config) if a.candidate in BASELINES or a.config else read(a.candidate)[0]
    cfg = replace(cfg, num_envs=a.workers).validate()
    candidates = {label: resolve(label, cfg) for label in [a.candidate, *a.compare]}
    summaries, all_games, differences = [], [], []
    for other in a.against:
        opponent = resolve(other, cfg)
        for label, policy in candidates.items():
            stats, games = evaluate(cfg, policy, opponent, a.deals, a.seed)
            summaries.append(dict(candidate=label, opponent=other, **stats))
            all_games.extend(dict(candidate=label, opponent=other, **r) for r in games)
            print(summaries[-1], flush=True)
            if label == a.candidate:
                primary_games = games
            else:
                differences.append(dict(candidate=a.candidate, reference=label, opponent=other,
                                        **paired_points(primary_games, games)))
                print(differences[-1], flush=True)
    write_csv(Path(a.output) / "summary.csv", summaries)
    write_csv(Path(a.output) / "games.csv", all_games)
    write_csv(Path(a.output) / "paired.csv", differences)


if __name__ == "__main__":
    main()
