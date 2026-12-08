"""Compare two frozen checkpoints at a four-player table with two seats per policy."""
import argparse
import hashlib
import json
from itertools import batched, combinations
from pathlib import Path

import numpy as np

from mahjong_rl.agents.controllers import NETWORK
from mahjong_rl.evaluation.metrics import deal_interval
from mahjong_rl.logging import write_csv
from mahjong_rl.simulation import Player, simulator
from mahjong_rl.training.checkpointing import read, write_archive


CANDIDATE_SEATS = tuple(combinations(range(4), 2))
BLOCK = 64


def play_block(sim, candidate, reference, start, count, workers):
    tables = ((seed, seats[0], [candidate if i in seats else reference for i in range(4)])
              for seed in range(start, start + count) for seats in CANDIDATE_SEATS)
    points = []
    for wave in batched(tables, workers):
        for (seed, seat, _), episode in zip(wave, sim.play_many(wave, workers), strict=True):
            if episode.seed != seed or episode.seat != seat or episode.hands != 1:
                raise ValueError("Unexpected opening, seat or hand count in head-to-head evaluation")
            points.append(episode.points)
    return np.stack(points).reshape(count, len(CANDIDATE_SEATS), 4)


def summarize(points):
    # One contrast per opening. Both policies play every seat three times.
    mask = np.array([[i in seats for i in range(4)] for seats in CANDIDATE_SEATS])
    candidate = np.where(mask, points, 0).sum(axis=2) / 2
    reference = np.where(mask, 0, points).sum(axis=2) / 2
    return dict(hands=candidate.size, candidate_net_points=float(candidate.mean()),
                reference_net_points=float(reference.mean()),
                **deal_interval((candidate - reference).mean(axis=1)))


def run(candidate_path, reference_path, seed, deals, workers, output):
    if deals < 1 or workers < 1 or seed < 0 or seed + deals > 2**32:
        raise ValueError("Use positive deal and worker counts and a valid uint32 opening range")
    paths = (candidate_path, reference_path)
    hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    cfg, candidate_params, _ = read(candidate_path)
    other, reference_params, _ = read(reference_path)
    if cfg.game != other.game or cfg.game.round_mode != "single":
        raise ValueError("Both policies must use the same single-hand rules")
    if (cfg.candidate_head, cfg.ukeire) != (other.candidate_head, other.ukeire):
        raise ValueError("This evaluator requires matching observation encoders")
    sim = simulator(cfg.game, cfg.candidate_head, cfg.ukeire)
    candidate, reference = Player(NETWORK, candidate_params), Player(NETWORK, reference_params)
    protocol = dict(format=1, layout="two-per-policy-six-rotations", sha256=hashes,
                    first_seed=seed, deals=deals, env_id=cfg.game.env_id, round_mode="single")
    blocks = []
    for start in range(seed, seed + deals, BLOCK):
        count = min(BLOCK, seed + deals - start)
        path = output / "blocks" / f"{start}.npz"
        manifest = dict(protocol, start=start, count=count)
        if path.exists():
            with np.load(path, allow_pickle=False) as archive:
                if json.loads(str(archive["manifest"])) != manifest:
                    raise ValueError(f"Different protocol or checkpoints in {path}. Use another output directory.")
                points = archive["points"]
        else:
            points = play_block(sim, candidate, reference, start, count, workers)
            write_archive(path, manifest, {"points": points})
        if points.shape != (count, len(CANDIDATE_SEATS), 4) or not np.isfinite(points).all():
            raise ValueError(f"Invalid seat scores in {path}")
        blocks.append(points)
        print(f"{start + count - seed:,}/{deals:,} openings complete", flush=True)

    points = np.concatenate(blocks)
    games = []
    for opening, rotations in enumerate(points, start=seed):
        for (seat_a, seat_b), scores in zip(CANDIDATE_SEATS, rotations, strict=True):
            games.append(dict(opening=opening, candidate_seat_a=seat_a, candidate_seat_b=seat_b,
                              **{f"net_points_seat_{i}": int(score) for i, score in enumerate(scores)}))
    write_csv(output / "games.csv", games)
    result = dict(candidate=str(candidate_path), reference=str(reference_path),
                  candidate_sha256=hashes[0], reference_sha256=hashes[1],
                  env_id=cfg.game.env_id, round_mode="single", first_seed=seed, **summarize(points))
    write_csv(output / "summary.csv", [result])
    print(f"Candidate minus reference: {result['paired_net_points']:+.2f} net points per seat per hand.")
    if result["ci_low"] is not None:
        print(f"95% interval over openings: [{result['ci_low']:+.2f}, {result['ci_high']:+.2f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--deals", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.candidate, args.reference, args.seed, args.deals, args.workers, args.output)
