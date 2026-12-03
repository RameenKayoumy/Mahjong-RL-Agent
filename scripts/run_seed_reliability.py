"""Replicate the original PPO recipe on five fresh training seeds, then evaluate against hard."""

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np

from mahjong_rl.evaluation.metrics import deal_interval, paired_deal_differences
from mahjong_rl.logging import write_csv
from mahjong_rl.training.checkpointing import read, save
from scripts.evaluate_ppo_confirmation import matched_panels
from scripts.run_lambda_comparison import fit_matched_arm


SEEDS = (46, 47, 48, 49, 50)
FIRST_DEAL = 27_000_000
DEALS = 4096
BLOCK_SIZE = 64
STARTER = Path("models/ukeire-teacher-ppo-seed43-update0460.npz")
STARTER_SHA256 = "c86e938ec2eab9286d8646d8cd23ec5e19526279e8546ea233a703bb0d2b1068"
RUNS = Path("models/ukeire-ppo-seed-reliability")
OUTPUT = Path("results/ukeire-ppo-seed-reliability")


def load_source(starter):
    if hashlib.sha256(starter.read_bytes()).hexdigest() != STARTER_SHA256:
        raise ValueError(f"Expected the bundled seed-43 update-460 archive at {starter}")
    # Only the embedded BC weights initialize the new runs. Each gets a fresh optimizer and pool.
    cfg, clone, meta = read(starter, member="bc")
    if cfg.updates != 460 or meta["info"]["update"] != 460 or cfg.eval_opponents != ["hard"]:
        raise ValueError("Expected the 460-update recipe with hard-only development evaluation")
    return cfg, clone


def prepare_clone(path, cfg, clone):
    """Materialize a BC archive accepted by the trainer, including on a fresh team checkout."""
    if not path.exists():
        save(path, cfg, {"current": clone}, kind="bc",
             info={"source_sha256": STARTER_SHA256, "source_member": "bc"})
    saved_cfg, restored, meta = read(path)
    if (meta["kind"] != "bc" or saved_cfg != cfg or restored.keys() != clone.keys()
            or any(not np.array_equal(restored[k], clone[k]) for k in clone)):
        raise ValueError(f"Unexpected starting clone at {path}")


def summarize_seeds(panels, seeds):
    """Compare paired seed-by-deal effects, keeping four seat rotations together."""
    labels = [f"seed_{seed}" for seed in seeds]
    gains = np.stack([paired_deal_differences(panels[label], panels["clone"]) for label in labels])
    per_seed = [dict(seed=s, **deal_interval(row)) for s, row in zip(seeds, gains, strict=True)]
    seed_means = gains.mean(axis=1)
    conditional = deal_interval(gains.mean(axis=0))

    # Every resampled training seed sees the same resampled openings and the same clone.
    rng = np.random.default_rng(20261203)
    draws = np.empty(5000)
    for i in range(len(draws)):
        fits = rng.integers(len(seeds), size=len(seeds))
        deal_means = gains[fits].mean(axis=0)
        draws[i] = rng.choice(deal_means, size=len(deal_means)).mean()
    low, high = np.quantile(draws, [0.025, 0.975])
    primary = dict(training_seeds=len(seeds), deals=conditional["deals"],
                   mean_gain=conditional["paired_net_points"], seed_deal_ci_low=float(low),
                   seed_deal_ci_high=float(high), deal_only_ci_low=conditional["ci_low"],
                   deal_only_ci_high=conditional["ci_high"], positive_seeds=int(np.sum(seed_means > 0)),
                   seed_gain_sd=float(seed_means.std(ddof=1)))
    return primary, per_seed


def run(*, check_only=False):
    cfg, clone = load_source(STARTER)
    print(f"Verified frozen clone and original recipe. Training seeds {SEEDS}, "
          f"{cfg.updates} updates each. Final panel: {DEALS} openings, four seats, three hard bots.",
          flush=True)
    if check_only:
        return
    bc = RUNS / "starting-clone.npz"
    prepare_clone(bc, cfg, clone)
    policies = {"clone": (bc, clone)}
    for seed in SEEDS:
        print(f"Preparing PPO training seed {seed}.", flush=True)
        policies[f"seed_{seed}"] = fit_matched_arm(
            RUNS / f"seed-{seed}", replace(cfg, seed=seed), bc, clone)
    print(f"All {len(SEEDS)} update-{cfg.updates} policies are frozen. Starting the matched evaluation.",
          flush=True)
    panels = matched_panels(cfg, policies, OUTPUT, FIRST_DEAL, DEALS, block_size=BLOCK_SIZE)
    primary, by_seed = summarize_seeds(panels, SEEDS)
    write_csv(OUTPUT / "per_seed.csv", by_seed)
    write_csv(OUTPUT / "reliability.csv", [primary])
    print(f"Study complete. Mean gain {primary['mean_gain']:+.2f} points/hand "
          f"(95% seed-and-deal interval {primary['seed_deal_ci_low']:+.2f} to "
          f"{primary['seed_deal_ci_high']:+.2f}). Positive estimates for "
          f"{primary['positive_seeds']}/{len(SEEDS)} seeds. Results in {OUTPUT}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Verify the bundled source without starting any runs")
    run(check_only=parser.parse_args().check_only)
