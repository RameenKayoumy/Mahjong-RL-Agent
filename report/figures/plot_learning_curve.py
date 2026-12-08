"""Plot the seed-43 PPO learning curve from the training log embedded in its checkpoint.

The bundled training archive stores every PPO update and every scheduled evaluation
in its JSON manifest, so the figure needs no files outside the repository:

    python report/figures/plot_learning_curve.py

Writes learning-curve.png and learning-curve.csv next to this script.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "models" / "ukeire-teacher-ppo-seed43-update35000.npz"
# Fresh 4,096-opening evaluations against three hard bots, from docs/EXPERIMENTS.md.
# They are independent of the repeated 32-opening development panel in the training log.
# Update 460 is from the seed-29,000,000 panel. Updates 10,300, 11,300 and 26,000 share
# the seed-33,000,000 panel (training-opponent comparison and the 26,000-update test),
# so those three diamonds are directly comparable with each other. Update 35,000 is
# from a third panel (seed 34,000,000), where update 26,000 scored +421.
FRESH = ((460, 304.41), (10_300, 349.77), (11_300, 472.86), (26_000, 450.82), (35_000, 468.71))
STANDARD_BUDGET = 460  # Update count used by every multi-seed PPO comparison.
INK, MUTED, GRID = "#142b3c", "#405a6d", "#dbe4ea"
SCORE, ENTROPY, KL = "#2e5484", "#096c70", "#7a4f9a"


def read_manifest(path):
    """Load the JSON manifest only, without JAX or the parameter arrays."""
    with np.load(path, allow_pickle=False) as archive:
        return json.loads(str(archive["manifest"]))


def rolling_mean(values, window):
    """Centered moving average that shrinks the window at the series ends."""
    values = np.asarray(values, dtype=float)
    kernel = np.ones(window)
    total = np.convolve(values, kernel, mode="same")
    count = np.convolve(np.ones_like(values), kernel, mode="same")
    return total / count


def style(ax, ylabel):
    ax.set_ylabel(ylabel, color=INK, fontsize=11)
    ax.tick_params(colors=MUTED, length=0, labelsize=10)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#9dafbc")
    # The standard multi-seed budget, shaded rather than dashed.
    ax.axvspan(0, STANDARD_BUDGET, color="#eef2f5", zorder=0, linewidth=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "learning-curve.png")
    parser.add_argument("--eval-window", type=int, default=50, help="Evaluations per smoothing window")
    parser.add_argument("--update-window", type=int, default=250, help="Updates per smoothing window")
    args = parser.parse_args()

    info = read_manifest(args.checkpoint)["info"]
    train = info["train_log"]
    # Early evaluations also played easy and medium tables; "rule" is an alias of "hard".
    evals = [e for e in info["eval_log"] if e["opponent"] in ("hard", "rule")]

    eval_update = np.array([e["update"] for e in evals])
    eval_points = np.array([e["net_points"] for e in evals], dtype=float)
    eval_smooth = rolling_mean(eval_points, args.eval_window)
    update = np.array([r["update"] for r in train])
    entropy = rolling_mean([r["entropy"] for r in train], args.update_window)
    bc_kl = rolling_mean([r["bc_kl"] for r in train], args.update_window)

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, facecolor="white",
                             gridspec_kw=dict(height_ratios=(2.2, 1, 1), hspace=0.12))
    fig.subplots_adjust(left=0.1, right=0.97, top=0.88, bottom=0.08)
    fig.text(0.1, 0.945, "Seed-43 PPO training from the ukeire-teacher clone",
             size=17, weight="bold", color=INK)
    fig.text(0.1, 0.91, f"{update[-1]:,} updates, {info['games']:,} training hands. "
             f"Shaded: the {STANDARD_BUDGET}-update budget used in the multi-seed studies.",
             size=11, color=MUTED)

    score_ax, entropy_ax, kl_ax = axes
    style(score_ax, "Net points per hand\nvs three hard bots")
    score_ax.axhline(0, color=MUTED, linewidth=1)
    score_ax.scatter(eval_update, eval_points, s=8, color=SCORE, alpha=0.18, linewidths=0)
    score_ax.plot(eval_update, eval_smooth, color=SCORE, linewidth=2)
    fresh_x, fresh_y = zip(*FRESH)
    score_ax.scatter(fresh_x, fresh_y, s=95, marker="D", color=INK, edgecolors="white",
                     linewidths=2, zorder=4, clip_on=False)
    # 10,300 and 11,300 sit close together: one label below, one above.
    offsets = {460: (9, -16), 10_300: (-9, -16), 11_300: (9, 9), 26_000: (-9, -18), 35_000: (-9, 12)}
    for x, y in FRESH:
        dx, dy = offsets.get(x, (10, -20))
        score_ax.annotate(f"{x:,}: {y:+.0f}", (x, y), xytext=(dx, dy),
                          textcoords="offset points", ha="left" if dx > 0 else "right",
                          color=INK, size=10, weight="bold", zorder=5,
                          bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
    # Direct label instead of a legend box, placed in the empty band above the data.
    score_ax.text(update[-1], 1130, f"Line: development panel, "
                  f"{args.eval_window}-evaluation moving average ({args.eval_window * 10} updates)",
                  color=INK, size=10, ha="right")
    score_ax.text(update[-1] * 0.5, -235, "Faint dots: individual evaluations on the same 32 openings × 4 seats. "
                  "Diamonds: fresh 4,096-opening evaluations.\n"
                  "Update 460 is from one panel; 10,300, 11,300 and 26,000 share a second; 35,000 is from a third.",
                  color=MUTED, size=9, ha="center", va="top", linespacing=1.4)
    score_ax.set_ylim(-400, 1250)

    style(entropy_ax, "Policy entropy\n(nats)")
    entropy_ax.plot(update, entropy, color=ENTROPY, linewidth=2)
    style(kl_ax, "KL to frozen\nclone (nats)")
    kl_ax.plot(update, bc_kl, color=KL, linewidth=2)
    kl_ax.set_xlabel("PPO update", color=INK, fontsize=11)
    kl_ax.set_xlim(0, update[-1])
    kl_ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    fig.text(0.1, 0.02, f"Entropy and KL are {args.update_window}-update moving averages over "
             "learner decisions in each training batch.", size=9.5, color=MUTED)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)

    print(args.output)

    # Table view of every plotted point, aligned to evaluation updates.
    by_update = {r["update"]: i for i, r in enumerate(train)}
    with args.output.with_suffix(".csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["update", "dev_net_points", "dev_net_points_smoothed",
                         "entropy_smoothed", "bc_kl_smoothed"])
        for u, points, smooth in zip(eval_update, eval_points, eval_smooth):
            i = by_update.get(int(u))
            writer.writerow([int(u), f"{points:.2f}", f"{smooth:.2f}",
                             "" if i is None else f"{entropy[i]:.4f}",
                             "" if i is None else f"{bc_kl[i]:.4f}"])


if __name__ == "__main__":
    main()
