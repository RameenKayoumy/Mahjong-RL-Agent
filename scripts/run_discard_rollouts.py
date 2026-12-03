"""Measure single-discard action values, fit a public tie-breaker and test it against hard."""
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import jax
import numpy as np

from mahjong_rl.agents.neural_agent import discard_ids
from mahjong_rl.evaluation.discard_rollouts import FEATURES, N_ROWS, ZERO, ForkTable, Options, choose
from mahjong_rl.evaluation.metrics import paired_points
from mahjong_rl.logging import write_csv
from mahjong_rl.training.checkpointing import read, write_archive


STARTER = Path("models/ukeire-teacher-ppo-seed43-update0460.npz")
SHA256 = "c86e938ec2eab9286d8646d8cd23ec5e19526279e8546ea233a703bb0d2b1068"
RIDGE = .001


@dataclass(frozen=True)
class Design:
    first: int = 26_000_000
    fit_deals: int = 768
    test_deals: int = 512
    match_deals: int = 2048
    fit_repeats: int = 4
    test_repeats: int = 8
    block: int = 16


SMOKE = Design(first=8040, fit_deals=8, test_deals=8, match_deals=2,
               fit_repeats=2, test_repeats=2, block=4)


def collect(output, phase, first, count, design, protocol, work, workers):
    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(first, first + count, design.block):
            seeds = list(range(start, min(start + design.block, first + count)))
            path = output / "blocks" / phase / f"{start}.npz"
            expected = dict(protocol, phase=phase, start=start, count=len(seeds))
            if path.exists():
                with np.load(path, allow_pickle=False) as archive:
                    if json.loads(str(archive["manifest"])) != expected:
                        raise ValueError(f"Saved block belongs to a different experiment: {path}")
                    block = json.loads(str(archive["rows"]))
            else:
                block = list(pool.map(work, seeds))
                write_archive(path, expected, {"rows": np.array(json.dumps(block, allow_nan=False))})
            if [r["deal"] for r in block] != seeds:
                raise ValueError(f"Incomplete deal coverage in {path}")
            records.extend(block)
            print(f"{phase}: {len(records)}/{count} deals", flush=True)
    return records


def fit_ranker(records):
    """Ridge regression on within-position differences, with equal weight per position."""
    gram = np.zeros((len(FEATURES), len(FEATURES)))
    rhs = np.zeros(len(FEATURES))
    n = 0
    for r in records:
        choices = r["candidates"]
        if not choices:
            continue
        x = np.array([a["features"] for a in choices], dtype=np.float64)
        points = np.array([np.mean(a["points"]) for a in choices])
        x -= x.mean(axis=0)
        gram += x.T @ x / len(x)
        rhs += x.T @ (points - points.mean()) / len(x)
        n += 1
    if n == 0:
        raise ValueError("No eligible fitting positions")
    weights = np.linalg.solve(gram + n * RIDGE * np.eye(len(FEATURES)), rhs).astype(np.float32)
    if not np.isfinite(weights).all():
        raise ValueError("Non-finite discard coefficients")
    return weights


_choose = jax.jit(choose)


def held_out(records, weights):
    """Select with public inputs, then reveal branch payoffs on unseen deals."""
    ids = np.asarray(discard_ids()).tolist()
    rows = []
    for r in records:
        choices = r["candidates"]
        if not choices:
            continue
        actions = [a["action"] for a in choices]
        original = actions.index(r["original"])
        indexes = [ids.index(a) for a in actions]
        features = np.zeros((N_ROWS, len(FEATURES)), np.float32)
        features[indexes] = [a["features"] for a in choices]
        allowed = np.zeros(N_ROWS, bool)
        allowed[indexes] = True
        choice = int(_choose(Options(r["original"], indexes[original], allowed, features), weights))
        points = np.array([a["points"] for a in choices], dtype=np.float64)
        diffs = points - points[original]
        # An exploratory check of repeatability on one hidden wall. This selector
        # sees simulated outcomes and is never used to play a move in a game.
        halves = [diffs[:, i::2].mean(axis=1) for i in range(2)]
        def winner(values):
            return original if values[original] == values.max() else int(values.argmax())
        repeat_gain = (halves[0][winner(halves[1])] + halves[1][winner(halves[0])]) / 2
        rows.append(dict(deal=r["deal"], seat=r["seat"], turn=r["turn"], original=r["original"],
                         selected=choice, switched=int(choice != r["original"]),
                         public_gain=float(diffs[actions.index(choice)].mean()),
                         same_wall_repeat_gain=float(repeat_gain)))
    return rows


def branch_effect(rows, key):
    if not rows:
        raise ValueError("No eligible held-out positions")
    values = np.array([r[key] for r in rows])
    # At most one position per opening deal. Keep all actions and repetitions together.
    lo = hi = None
    if len(values) >= 8:
        means = np.random.default_rng(123).choice(values, size=(2000, len(values))).mean(1)
        lo, hi = map(float, np.quantile(means, [.025, .975]))
    return dict(metric=key, eligible_deals=len(values), points_per_position=float(values.mean()),
                ci_low=lo, ci_high=hi)


def run(output, design=Design(), workers=4):
    if workers < 1:
        raise ValueError("workers must be positive")
    digest = hashlib.sha256(STARTER.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Expected the bundled seed-43 update-460 checkpoint at {STARTER}")
    cfg, params, _ = read(STARTER)
    table = ForkTable(cfg)
    protocol = dict(version=1, design=asdict(design), checkpoint=digest, ridge=RIDGE,
                    features=list(FEATURES), backend=jax.default_backend(), mahjax_rules=asdict(cfg.game))
    started = time.perf_counter()
    print(f"Frozen update 460 on {protocol['backend']}. First use compiles JAX. Output: {output}", flush=True)
    train = collect(output, "fit", design.first, design.fit_deals, design, protocol,
                    lambda d: table.position(d, params, design.fit_repeats), workers)
    weights = fit_ranker(train)
    write_csv(output / "weights.csv", [dict(feature=f, weight_points=float(w))
                                      for f, w in zip(FEATURES, weights, strict=True)])
    test_start = design.first + design.fit_deals
    test = collect(output, "test", test_start, design.test_deals, design, protocol,
                   lambda d: table.position(d, params, design.test_repeats), workers)
    cases = held_out(test, weights)
    write_csv(output / "test_choices.csv", cases)
    effects = [branch_effect(cases, key) for key in ("public_gain", "same_wall_repeat_gain")]
    write_csv(output / "branch_effect.csv", effects)
    budget = []
    for phase, data in (("fit", train), ("test", test)):
        candidates = [a for r in data for a in r["candidates"]]
        budget.append(dict(phase=phase, attempted_deals=len(data),
                           eligible_deals=sum(bool(r["candidates"]) for r in data),
                           actions=len(candidates), branch_continuations=sum(len(a["points"]) for a in candidates)))
    write_csv(output / "coverage.csv", budget)
    print(f"Held-out public tie-breaker: {effects[0]}", flush=True)

    def match(deal):
        return dict(deal=deal, games=[dict(policy=label, **table.game(deal, seat, params, w))
                    for seat in range(4) for label, w in (("incumbent", ZERO), ("tie_breaker", weights))])

    panel_protocol = dict(protocol, frozen_weights=weights.tolist())
    matches = collect(output, "matches", test_start + design.test_deals, design.match_deals,
                      design, panel_protocol, match, workers)
    games = [g for r in matches for g in r["games"]]
    write_csv(output / "games.csv", games)
    panels = {label: [g for g in games if g["policy"] == label] for label in ("tie_breaker", "incumbent")}
    summaries = []
    for label, panel in panels.items():
        summaries.append(dict(policy=label, hands=len(panel), net_points=np.mean([g["net_points"] for g in panel]),
                              wins=sum(g["wins"] for g in panel), deal_ins=sum(g["deal_ins"] for g in panel),
                              eligible_turns=sum(g["eligible"] for g in panel),
                              changed_discards=sum(g["switches"] for g in panel)))
    write_csv(output / "match_summary.csv", summaries)
    effect = paired_points(panels["tie_breaker"], panels["incumbent"])
    write_csv(output / "match_effect.csv", [dict(policy="tie_breaker", reference="incumbent", **effect)])
    print(f"Complete games, tie-breaker minus incumbent: {effect}. Elapsed {time.perf_counter()-started:.0f}s.",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Use a small, separate verification panel")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent deals (default 4)")
    args = parser.parse_args()
    output = Path("results/discard-rollouts-smoke" if args.smoke else "results/discard-rollouts")
    run(output, SMOKE if args.smoke else Design(), workers=args.workers)
