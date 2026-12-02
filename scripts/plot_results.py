"""Plot aligned training and fixed-opponent evaluation curves for one or more runs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mahjong_rl.agents.controllers import BASELINES


def plot(folders, output, opponent="rule"):
    fig, axes = plt.subplots(4, 2, figsize=(12, 13), constrained_layout=True)
    panels = [("training", "reward", "Mean terminal training reward"),
              ("training", "entropy", "Masked policy entropy (nats)"),
              ("training", "policy_loss", "PPO policy loss"),
              ("training", "value_loss", "Value loss"),
              ("evaluation", "net_points", f"Mean net points vs {opponent}"),
              ("evaluation", "deal_in_rate", f"Hand deal-in rate vs {opponent}"),
              ("evaluation", "win_rate", f"Hand win rate vs {opponent}"),
              ("evaluation", "placement", f"Mean match placement vs {opponent}")]
    for run_index, folder in enumerate(map(Path, folders)):
        for ax, (log, metric, title) in zip(axes.flat, panels):
            ax.set(xlabel="Training table actions", ylabel=title)
            if metric in ("win_rate", "deal_in_rate"):
                ax.set_ylim(0, 1)
            if metric == "placement":
                ax.set_ylim(4, 1)
            path = folder / f"{log}.csv"
            if not path.exists():
                continue
            with path.open(newline="", encoding="utf8") as f:
                rows = [r for r in csv.DictReader(f) if r.get(metric) and
                        (log == "training" or BASELINES.get(r["opponent"]) == BASELINES[opponent])]
            if rows:
                steps = [int(r["env_steps"]) for r in rows]
                line, = ax.plot(steps, [float(r[metric]) for r in rows], marker=".",
                                color=f"C{run_index % 10}", label=folder.name)
                if metric == "net_points" and all(r.get("net_points_ci_low") for r in rows):
                    ax.fill_between(steps, [float(r["net_points_ci_low"]) for r in rows],
                                    [float(r["net_points_ci_high"]) for r in rows],
                                    color=line.get_color(), alpha=0.15)
    for ax in axes.flat:
        if ax.lines:
            ax.legend()
        else:
            ax.text(0.5, 0.5, "No applicable measurements", ha="center", va="center", transform=ax.transAxes)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+")
    p.add_argument("--output", default="results/progress.png")
    p.add_argument("--opponent", choices=BASELINES, default="rule", help="Fixed evaluation table to plot")
    a = p.parse_args()
    plot(a.runs, a.output, a.opponent)
    print(a.output)


if __name__ == "__main__":
    main()
