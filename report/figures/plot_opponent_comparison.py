"""Run from the project root with python -m report.figures.plot_opponent_comparison."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mahjong_rl.evaluation.metrics import deal_interval


def main():
    folder = Path(__file__).resolve().parent
    scores = np.genfromtxt(folder / "opponent-comparison-deals.csv", delimiter=",", names=True)
    if not np.array_equal(scores["opening_seed"], np.arange(33_000_000, 33_004_096)):
        raise ValueError("Expected one seat-averaged row for each of the 4,096 test openings")

    groups = [
        ("Between training methods", "#284f6d", [
            ("Hard-only − mixed", "hard_only", "mixed"),
            ("Newest-only − mixed", "newest_only", "mixed"),
            ("Newest-only − hard-only", "newest_only", "hard_only"),
        ]),
        ("Gain over the starting clone", "#096e67", [
            ("Hard-only − clone", "hard_only", "clone"),
            ("Mixed − clone", "mixed", "clone"),
            ("Newest-only − clone", "newest_only", "clone"),
        ]),
    ]
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8.3, 5.0), layout="constrained")
    fig.suptitle("Policy score differences against three original hard bots", fontsize=15, weight="bold")
    for ax, (title, color, pairs) in zip(axes, groups, strict=True):
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.axvline(0, color="#67727a", linestyle="--", linewidth=1)
        for index, (_, left, right) in enumerate(pairs):
            result = deal_interval(scores[left] - scores[right])
            mean = result["paired_net_points"]
            errors = [[mean - result["ci_low"]], [result["ci_high"] - mean]]
            ax.errorbar(mean, index, xerr=errors, fmt="o", color=color, capsize=4, linewidth=1.8)
        ax.set_yticks(range(len(pairs)), [label for label, _, _ in pairs])
        ax.set_ylim(len(pairs) - 0.5, -0.5)
        ax.grid(axis="x", color="#e1e5e7")
        ax.set_axisbelow(True)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=8)
    axes[-1].set(xlim=(-65, 200), xticks=[-50, 0, 50, 100, 150, 200],
                 xlabel="Paired difference in net points per hand (95% interval over openings)")
    fig.savefig(folder / "opponent-comparison.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
