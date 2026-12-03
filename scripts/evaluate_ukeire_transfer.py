"""Evaluate the five frozen PPO endpoints and their BC baseline against three ukeire-aware hard bots."""

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path

from mahjong_rl.logging import write_csv
from mahjong_rl.training.checkpointing import read
from scripts.evaluate_ppo_confirmation import matched_panels
from scripts.run_seed_reliability import BLOCK_SIZE, DEALS, RUNS, SEEDS, summarize_seeds


OPPONENT = "hard_ukeire"
FIRST_DEAL = 28_000_000
OUTPUT = Path("results/ukeire-ppo-opponent-transfer")

# The six files evaluated in every block of the original hard-bot reliability study.
SHA256 = {
    "clone": "9ff8b084dd90cb01a2b248d62a7d0504e888e2a78f78685c9a3d60eb4bd69b0d",
    "seed_46": "0fa309e51eab27ecbcd1cc30f47a4a53ff0b4b72b9352a7069c36473bad3f49b",
    "seed_47": "f146e8f31c1f6d4c84b3d769bbe82efcf319b074e37ca85f1b5536f3781af4f2",
    "seed_48": "b36b81fed0f717c1dc28fc5057f412c63c306af20764e1b15b0e1d5fee7a68db",
    "seed_49": "0c26983181c05ac21ad4b52de2dd20b9d2438afe26de11879ce42a9b75c42224",
    "seed_50": "82a9bb4a6c22dd763d9f0e8d74cbd57c67c66aff1d439f65a07910b2bf8a46d3",
}


def load_frozen_policies(runs):
    paths = {"clone": runs / "starting-clone.npz"}
    paths.update({f"seed_{s}": runs / f"seed-{s}" / "latest.npz" for s in SEEDS})
    for label, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Copy this archive from the completed five-seed run.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[label]:
            raise ValueError(f"{path} differs from the frozen archive in the original hard-bot comparison")

    bc = paths["clone"]
    cfg, clone, meta = read(bc)
    if meta["kind"] != "bc":
        raise ValueError(f"Expected the frozen starting clone at {bc}")
    policies = {"clone": (bc, clone)}
    for seed in SEEDS:
        label = f"seed_{seed}"
        path = paths[label]
        arm, params, meta = read(path)
        if arm != replace(cfg, seed=seed) or meta["kind"] != "training" or meta["info"]["update"] != 460:
            raise ValueError(f"Expected the original seed-{seed} update-460 endpoint at {path}")
        policies[label] = (path, params)
    return cfg, policies


def evaluate_transfer(cfg, policies, output, first_deal, deals, block_size):
    panels = matched_panels(cfg, policies, output, first_deal, deals, block_size, opponent=OPPONENT)
    primary, by_seed = summarize_seeds(panels, SEEDS)
    write_csv(output / "per_seed.csv", [dict(opponent=OPPONENT, **r) for r in by_seed])
    write_csv(output / "transfer.csv", [dict(opponent=OPPONENT, **primary)])
    return primary


def run(check_only=False):
    cfg, policies = load_frozen_policies(RUNS)
    print(f"Verified the frozen clone and all five update-460 policies. Each will face three "
          f"{OPPONENT} opponents on {DEALS:,} openings in four seats.", flush=True)
    if check_only:
        return
    primary = evaluate_transfer(cfg, policies, OUTPUT, FIRST_DEAL, DEALS, BLOCK_SIZE)
    print(f"Transfer evaluation complete. PPO minus clone: {primary['mean_gain']:+.2f} points/hand "
          f"(95% seed-and-deal interval {primary['seed_deal_ci_low']:+.2f} to "
          f"{primary['seed_deal_ci_high']:+.2f}). Positive estimates for "
          f"{primary['positive_seeds']}/{len(SEEDS)} seeds. Results in {OUTPUT}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Verify the six checkpoint files and exit")
    run(check_only=parser.parse_args().check_only)
