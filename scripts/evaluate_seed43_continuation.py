"""Resume the matched update-10,300 evaluation against the bundled hard bot."""
import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from mahjong_rl.evaluation.metrics import paired_points, summarize
from mahjong_rl.logging import write_csv


FIRST = 29_000_000
DEALS = 4096
BLOCK = 64
OUTPUT = Path("results/seed43-u10300-hard")
CHECKPOINTS = {
    "update_10300": Path("models/ukeire-teacher-ppo-seed43-update10300.npz"),
    "update_460": Path("models/ukeire-teacher-ppo-seed43-update0460.npz"),
}
HASHES = {
    "update_10300": "aaea081655fa5662e09e77a1b16f06d24ddd73b6c5cb27dca7172eeaba520e4e",
    "update_460": "c86e938ec2eab9286d8646d8cd23ec5e19526279e8546ea233a703bb0d2b1068",
}
PROTOCOL = dict(first_deal=FIRST, deals=DEALS, block_size=BLOCK, checkpoints=HASHES,
                opponent="hard", mode="all-seats-single-no-red-v1")


def load_block(path):
    with np.load(path, allow_pickle=False) as archive:
        if json.loads(str(archive["manifest"])) != PROTOCOL:
            raise ValueError(f"Different evaluation protocol in {path}")
        return json.loads(str(archive["rows"]))


def run(check_only=False):
    for label, path in CHECKPOINTS.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[label]:
            raise ValueError(f"Expected the frozen {label} checkpoint at {path}")
    blocks = {start: OUTPUT / "blocks" / f"{start}.npz" for start in range(FIRST, FIRST + DEALS, BLOCK)}
    cached = {start: load_block(path) for start, path in blocks.items() if path.is_file()}
    labels = (*CHECKPOINTS, "hard")

    def validate(start, rows):
        keys = [(d, seat) for d in range(start, start + BLOCK) for seat in range(4)]
        if set(rows) != set(labels) or any([(r["seed"], r["seat"]) for r in rows[k]] != keys for k in labels):
            raise ValueError(f"Incomplete or mismatched deal/seat coverage at {start}")

    for start, rows in cached.items():
        validate(start, rows)
    print(f"{len(cached) * BLOCK:,}/{DEALS:,} openings already saved and verified.", flush=True)
    if check_only:
        return

    from concurrent.futures import ThreadPoolExecutor
    from mahjong_rl.agents.controllers import NETWORK, RULE
    from mahjong_rl.evaluation.evaluate import evaluate
    from mahjong_rl.evaluation.metrics import game_row
    from mahjong_rl.simulation import Player, simulator
    from mahjong_rl.training.checkpointing import read, write_archive

    cfg = replace(read(CHECKPOINTS["update_10300"])[0], num_envs=4)
    policies = {k: Player(NETWORK, read(path)[1]) for k, path in CHECKPOINTS.items()}
    hard = Player(RULE)
    sim = simulator(cfg.game)

    def all_hard(deal):
        # With four identical controllers, one settled hand supplies every seat's result.
        ep = sim.play(deal, 0, [hard] * 4)
        return [game_row(replace(ep, seat=s), cfg.game, cfg.reward, cfg.score_scale) for s in range(4)]

    with ThreadPoolExecutor(cfg.num_envs) as pool:
        for start, path in blocks.items():
            if start in cached:
                continue
            rows = {k: evaluate(cfg, policy, hard, BLOCK, start)[1] for k, policy in policies.items()}
            rows["hard"] = [row for game in pool.map(all_hard, range(start, start + BLOCK)) for row in game]
            validate(start, rows)
            write_archive(path, PROTOCOL, {"rows": np.array(json.dumps(rows, allow_nan=False))})
            cached[start] = rows
            print(f"{len(cached) * BLOCK:,}/{DEALS:,} openings saved.", flush=True)

    panels = {k: [row for start in blocks for row in cached[start][k]] for k in labels}
    candidate = "update_10300"
    pairs = [dict(candidate=candidate, reference=k, opponent="hard", **paired_points(panels[candidate], panels[k]))
             for k in ("update_460", "hard")]
    write_csv(OUTPUT / "games.csv", [dict(policy=k, opponent="hard", **r) for k in labels for r in panels[k]])
    write_csv(OUTPUT / "summary.csv", [dict(policy=k, opponent="hard", **summarize(panels[k])) for k in labels])
    write_csv(OUTPUT / "paired.csv", pairs)
    for r in pairs:
        print(f"10,300 minus {r['reference']}: {r['paired_net_points']:+.1f} points/hand "
              f"(95% interval {r['ci_low']:+.1f} to {r['ci_high']:+.1f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Verify saved work without playing any games")
    run(parser.parse_args().check_only)
