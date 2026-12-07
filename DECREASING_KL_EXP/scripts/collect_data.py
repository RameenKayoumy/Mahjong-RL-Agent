"""Generate masked rule-based demonstrations."""
import argparse
from mahjong_rl.config import load_config
from mahjong_rl.training.behavior_cloning import collect


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/bc.yaml")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--teacher", choices=("hard", "hard_ukeire"), default="hard")
    p.add_argument("--output", default="data/rule.npz")
    p.add_argument("--set", action="append", default=[])
    a = p.parse_args()
    collect(load_config(a.config, a.set), a.games, a.output, teacher=a.teacher)


if __name__ == "__main__":
    main()
