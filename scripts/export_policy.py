"""Export one named policy from an archive."""
import argparse
from mahjong_rl.training.checkpointing import read, save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("output")
    args = p.parse_args()
    from pathlib import Path
    if Path(args.output).exists():
        p.error("Output already exists; choose a new export path")
    cfg, params, _ = read(args.source)
    save(args.output, cfg, {"current": params})
    print(args.output)


if __name__ == "__main__":
    main()
