"""Compare behavior-cloned policies on one matched panel against three hard bots.

Each arm is LABEL=PATH[:greedy] or LABEL=<scripted bot name>, e.g. teacher=hard_ukeire.
The first arm must be a checkpoint; it is the reference for paired differences.
Sampled arms draw each move from the policy (the repository's standard evaluator).
Greedy arms play the policy's most probable legal move.

Example:
  python -u -m scripts.evaluate_bc_variants --deals 1024 --seed 35000000 --output results/bc-variants ^
      control=models/ukeire-teacher-bc-from-u460.npz control_greedy=models/ukeire-teacher-bc-from-u460.npz:greedy
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path

from mahjong_rl.agents.controllers import BASELINES, NETWORK, RULE
from mahjong_rl.agents.neural_agent import greedy
from mahjong_rl.evaluation.evaluate import evaluate
from mahjong_rl.evaluation.metrics import paired_points, summarize
from mahjong_rl.logging import write_csv
from mahjong_rl.simulation import Player, Simulator, simulator
from mahjong_rl.training.checkpointing import read

BLOCK = 64


def parse_arm(text):
    label, sep, rest = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"Expected LABEL=PATH[:greedy], got {text}")
    if rest.endswith(":greedy"):
        return label, Path(rest.removesuffix(":greedy")), "greedy"
    return label, Path(rest), "sampled"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("arms", nargs="+", type=parse_arm)
    p.add_argument("--deals", type=int, default=1024)
    p.add_argument("--seed", type=int, required=True, help="First opening seed; use a range no earlier test used")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    if a.deals % BLOCK:
        p.error(f"--deals must be a multiple of {BLOCK}")
    out = Path(a.output)
    (out / "blocks").mkdir(parents=True, exist_ok=True)

    loaded = {}
    for label, path, mode in a.arms:
        if str(path) in BASELINES:
            loaded[label] = (None, None, "scripted", str(path))
            continue
        cfg, params, _ = read(path)
        loaded[label] = (replace(cfg, num_envs=a.workers), params, mode, str(path))
    if loaded[a.arms[0][0]][0] is None:
        p.error("The first (reference) arm must be a checkpoint")
    base_cfg = loaded[a.arms[0][0]][0]
    loaded = {k: (base_cfg if v[0] is None else v[0], *v[1:]) for k, v in loaded.items()}
    games = {c.game for c, *_ in loaded.values()}
    if len(games) != 1:
        raise ValueError("All arms must use the same game rules")
    hard = Player(RULE)

    rows = {label: [] for label in loaded}
    for label, (cfg, params, mode, path) in loaded.items():
        if mode == "scripted":
            sim, policy = None, Player(BASELINES[path])  # evaluate() builds the matching simulator
        else:
            sim = (Simulator(cfg.game, cfg.candidate_head, cfg.ukeire, sample_policy=greedy) if mode == "greedy"
                   else simulator(cfg.game, cfg.candidate_head, cfg.ukeire))
            policy = Player(NETWORK, params)
        for start in range(a.seed, a.seed + a.deals, BLOCK):
            cache = out / "blocks" / f"{label}-{start}.json"
            tag = dict(path=path, mode=mode, start=start, block=BLOCK)
            if cache.is_file():
                saved = json.loads(cache.read_text())
                if saved["tag"] == tag:
                    rows[label] += saved["rows"]
                    continue
            _, block = evaluate(cfg, policy, hard, BLOCK, start, sim=sim)
            cache.write_text(json.dumps(dict(tag=tag, rows=block)))
            rows[label] += block
        s = summarize(rows[label])
        print(f"{label:>22} ({mode}): net {s['net_points']:+7.1f}/hand  win {s['win_rate']:.2%}  "
              f"deal-in {s['deal_in_rate']:.2%}", flush=True)

    reference = a.arms[0][0]
    summary = [dict(arm=k, checkpoint=v[3], play=v[2], **summarize(rows[k])) for k, v in loaded.items()]
    paired = [dict(arm=k, reference=reference, **paired_points(rows[k], rows[reference]))
              for k in loaded if k != reference]
    write_csv(out / "summary.csv", summary)
    write_csv(out / "paired.csv", paired)
    write_csv(out / "games.csv", [dict(arm=k, **r) for k in loaded for r in rows[k]])
    print(f"\nPaired net points per hand vs {reference} (95% interval over deals):")
    for r in paired:
        print(f"  {r['arm']:>22}: {r['paired_net_points']:+7.1f}  ({r['ci_low']:+.1f} to {r['ci_high']:+.1f})")


if __name__ == "__main__":
    main()
