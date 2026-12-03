"""Rebuild the presentation figure from the adjacent paired-score-effects.csv."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    directory = Path(__file__).resolve().parent
    with (directory / "paired-score-effects.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))

    fig = plt.figure(figsize=(12.8, 7.4), facecolor="white")
    ax = fig.add_axes((0.28, 0.20, 0.45, 0.64))
    ink, muted = "#142b3c", "#405a6d"
    fig.text(0.04, 0.92, "Which changes earned more points?", size=24, weight="bold", color=ink)
    fig.text(0.04, 0.855, "Paired single-hand comparisons against three hard bots",
             size=15, color=muted)
    fig.text(0.77, 0.805, "Mean [95% interval]", size=13, weight="bold", color=muted)

    ax.set(xlim=(-112, 375), ylim=(-0.55, len(rows) - 0.45), yticks=[],
           xticks=[-100, 0, 100, 200, 300], xlabel="Difference in net points per hand")
    ax.xaxis.label.set_size(13)
    ax.tick_params(axis="x", colors=muted, length=0, labelsize=12)
    ax.xaxis.grid(True, color="#dbe4ea")
    ax.set_axisbelow(True)
    ax.axvline(0, color=muted, linewidth=1.3)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#9dafbc")
    for index, row in enumerate(rows):
        y = len(rows) - index - 1
        mean, low, high = (float(row[key]) for key in ("points_per_hand", "ci_low", "ci_high"))
        color = "#096c70" if index < 2 else "#2e5484"
        ax.errorbar(mean, y, xerr=[[mean - low], [high - mean]], fmt="o", color=color,
                    linewidth=2, markersize=8, capsize=5)
        # Labels and numeric intervals sit in aligned columns outside the plot.
        y_fig = fig.transFigure.inverted().transform(ax.transData.transform((0, y)))[1]
        fig.text(0.04, y_fig + 0.013, row["comparison"], va="center", size=14, weight="bold", color=ink)
        fig.text(0.04, y_fig - 0.02, f"vs. {row['reference']}", va="center", size=12, color=muted)
        interval = f"{mean:+.1f}  [{low:+.1f}, {high:+.1f}]".replace("-", "\N{MINUS SIGN}")
        fig.text(0.77, y_fig, interval, va="center", size=13, color=ink)

    fig.text(0.04, 0.071, "All four seats per deal. The first two rows use 1,024 opening deals each. "
             "The remaining rows use 4,096 each.", size=12, color=muted)
    fig.text(0.04, 0.033, "The five-seed interval resamples training seeds and deals. "
             "The other intervals resample deals for fixed policies.", size=12, color=muted)
    fig.savefig(directory / "paired-score-effects.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
