"""Measure complete games on the active backend with one neural seat and three heuristics."""
import argparse
from time import perf_counter
import jax
from mahjong_rl.config import load_config
from mahjong_rl.simulation import Player, RULE, NETWORK, simulator


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config")
    p.add_argument("--games", type=int, default=8)
    p.add_argument("--set", action="append", default=[])
    a = p.parse_args()
    if a.games < 1:
        p.error("--games must be positive")
    cfg = load_config(a.config, a.set)
    sim = simulator(cfg.game, cfg.candidate_head, cfg.ukeire)
    policy = Player(NETWORK, sim.initialize(cfg.seed, cfg.width, cfg.public_critic))
    def table(i):
        seat = i % 4
        players = [Player(RULE)] * 4
        players[seat] = policy
        return cfg.seed + i, seat, players
    workers = min(cfg.num_envs, a.games)
    print(f"Benchmark device: {jax.devices()[0].device_kind}, concurrent games: {workers}", flush=True)
    start = perf_counter()
    # GPU batches and their final partial wave have different compiled shapes.
    for size in sorted({workers, a.games % workers} - {0}):
        sim.play_many([table(a.games + i) for i in range(size)], workers)
    warmup = perf_counter() - start
    start = perf_counter()
    steps = 0
    for offset in range(0, a.games, workers):
        tables = [table(i) for i in range(offset, min(offset + workers, a.games))]
        steps += sum(ep.steps for ep in sim.play_many(tables, workers))
    elapsed = perf_counter() - start
    print(f"Warmup {warmup:.2f}s | {a.games} games | {steps} table actions in {elapsed:.2f}s | "
          f"{steps/elapsed:.1f} steps/s | estimated {3600*a.games/elapsed:.0f} games/hour before optimizer and evaluation")


if __name__ == "__main__":
    main()
