"""Fit a behavior-cloned policy and evaluate it in seat-rotated games."""
import argparse
from mahjong_rl.config import load_config
from mahjong_rl.training.behavior_cloning import clone


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/bc.yaml")
    p.add_argument("--data", default="data/rule.npz")
    p.add_argument("--output", default="models/bc.npz")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--save-epochs", action="store_true", help="Also save a checkpoint after every epoch")
    a = p.parse_args()
    clone(load_config(a.config, a.set), a.data, a.output, save_epochs=a.save_epochs)


if __name__ == "__main__":
    main()
