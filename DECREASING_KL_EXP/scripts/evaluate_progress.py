"""Score a running PPO run on a larger fresh panel than the built-in 32-deal check.

Freezes a copy of the run's latest.npz as models/<run>-update<NNNN>.npz, then plays it and each
reference against three hard bots on the same openings, every seat. Each update gets its own opening
range (60,000,000 + 1,000 x update), so repeated checks never reuse deals. Training is not touched.

Example (512 deals = 2,048 hands per policy):
  python -u -m scripts.evaluate_progress models/distill-ppo-seed6527 --deals 512 ^
      --compare models/distill-ppo-seed6527-update0460.npz ../models/ukeire-teacher-ppo-seed43-update10300.npz
"""
import argparse
import shutil
from dataclasses import replace
from pathlib import Path

from mahjong_rl.evaluation.evaluate import evaluate, resolve
from mahjong_rl.evaluation.metrics import paired_points
from mahjong_rl.logging import write_csv
from mahjong_rl.training.checkpointing import read

FIRST_SEED = 60_000_000


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="Training run directory containing latest.npz")
    p.add_argument("--compare", nargs="+", default=[], help="Reference checkpoints or bots on the same openings")
    p.add_argument("--deals", type=int, default=512, help="Openings; each is played from all four seats (max 1,000)")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if not 8 <= a.deals <= 1000:
        p.error("--deals must be between 8 and 1,000")

    run = Path(a.run)
    # Copy first, then read the update from the copy: the trainer keeps replacing latest.npz.
    tmp = run.parent / f"{run.name}-snapshot.tmp"
    shutil.copyfile(run / "latest.npz", tmp)
    cfg, _, meta = read(tmp)
    update = meta["info"]["update"]
    frozen = run.parent / f"{run.name}-update{update:04d}.npz"
    if frozen.exists():
        tmp.unlink()
    else:
        tmp.replace(frozen)
    seed = FIRST_SEED + 1000 * update
    out = Path("results") / f"{run.name}-progress-u{update:04d}"
    cfg = replace(cfg, num_envs=a.workers).validate()
    print(f"Update {update}: {frozen} vs three hard bots on openings {seed:,}-{seed + a.deals - 1:,} "
          f"({4 * a.deals:,} hands per policy).", flush=True)

    hard = resolve("hard", cfg)
    labels = [str(frozen), *a.compare]
    rows, summaries, paired = {}, [], []
    for label in labels:
        stats, games = evaluate(cfg, resolve(label, cfg), hard, a.deals, seed)
        rows[label] = games
        summaries.append(dict(candidate=label, opponent="hard", **stats))
        print(f"  {Path(label).stem:>45}: {stats['net_points']:+7.1f} pts/hand "
              f"({stats['net_points_ci_low']:+.0f} to {stats['net_points_ci_high']:+.0f})  "
              f"win {stats['win_rate']:.2%}  deal-in {stats['deal_in_rate']:.2%}", flush=True)
    for ref in a.compare:
        r = dict(candidate=str(frozen), reference=ref, opponent="hard", **paired_points(rows[str(frozen)], rows[ref]))
        paired.append(r)
        print(f"  update {update} minus {Path(ref).stem}: {r['paired_net_points']:+.1f} "
              f"(95% interval {r['ci_low']:+.1f} to {r['ci_high']:+.1f})", flush=True)
    write_csv(out / "summary.csv", summaries)
    write_csv(out / "games.csv", [dict(candidate=k, opponent="hard", **g) for k, v in rows.items() for g in v])
    write_csv(out / "paired.csv", paired)
    print(f"Results in {out}", flush=True)


if __name__ == "__main__":
    main()
