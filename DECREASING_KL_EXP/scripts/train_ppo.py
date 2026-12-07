"""Train a masked PPO Mahjong policy or resume a complete run."""
import argparse
from mahjong_rl.config import load_config
from mahjong_rl.training.train import train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config")
    p.add_argument("--run", default="models/scratch")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    p.add_argument("--resume")
    p.add_argument("--bc")
    p.add_argument("--init", help="Warm start from any compatible policy selector")
    p.add_argument("--updates", type=int, help="Total target update number, including restored updates")
    a = p.parse_args()
    if a.resume and (a.config or a.set or a.init or a.bc):
        p.error("--resume restores the original configuration; use --updates to extend its target")
    overrides = a.set + ([f"updates={a.updates}"] if a.updates is not None else [])
    path = train(load_config(a.config, overrides), a.run, resume=a.resume, init=a.init, bc=a.bc,
                 target_updates=a.updates)
    print(f"Checkpoint: {path}")


if __name__ == "__main__":
    main()
