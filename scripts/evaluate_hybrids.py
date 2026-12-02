"""Compare PPO and BC on discard-only turns versus all other decisions."""
import argparse
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp

from mahjong_rl.agents.controllers import NETWORK, RULE
from mahjong_rl.agents.neural_agent import discard_ids, sample, with_public_critic, with_ukeire_weights
from mahjong_rl.evaluation.evaluate import evaluate
from mahjong_rl.evaluation.metrics import paired_points
from mahjong_rl.logging import write_csv
from mahjong_rl.simulation import Player, Simulator
from mahjong_rl.training.checkpointing import read


def sample_hybrid(params, x, mask, key):
    # Index 0 plays only when every legal action is a discard, including tsumogiri.
    other_legal = mask.at[discard_ids()].set(False).any()
    policy = jax.tree.map(lambda pair: pair[other_legal.astype(jnp.int32)], params)
    return sample(policy, x, mask, key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ppo", required=True)
    p.add_argument("--bc", required=True)
    p.add_argument("--deals", type=int, default=512)
    p.add_argument("--seed", type=int, default=13700000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg, ppo, _ = read(args.ppo)
    bc_cfg, bc, _ = read(args.bc)
    if (cfg.game, cfg.candidate_head, cfg.width) != (bc_cfg.game, bc_cfg.candidate_head, bc_cfg.width):
        p.error("Both policies must use the same rules, encoder and hidden width")
    cfg = replace(cfg, num_envs=args.workers).validate()
    hybrid_sim = Simulator(cfg.game, cfg.candidate_head, cfg.ukeire or bc_cfg.ukeire, sample_policy=sample_hybrid)
    def stack(a, b):
        if "ukeire_w" in a and "ukeire_w" not in b:
            b = with_ukeire_weights(b)
        if "ukeire_w" in b and "ukeire_w" not in a:
            a = with_ukeire_weights(a)
        if "public_value_w" in a and "public_value_w" not in b:
            b = with_public_critic(b)
        if "public_value_w" in b and "public_value_w" not in a:
            a = with_public_critic(a)
        return jax.tree.map(lambda x, y: jnp.stack([x, y]), a, b)
    policies = [
        ("full_ppo", ppo, None), ("full_bc", bc, None),
        ("ppo_discards_bc_other", stack(ppo, bc), hybrid_sim),
        ("bc_discards_ppo_other", stack(bc, ppo), hybrid_sim),
    ]
    games, summaries, panels = [], [], {}
    for label, params, sim in policies:
        stats, rows = evaluate(cfg, Player(NETWORK, params), Player(RULE), args.deals, args.seed, sim=sim)
        panels[label] = rows
        summaries.append(dict(candidate=label, ppo=args.ppo, bc=args.bc, opponent="hard", **stats))
        games.extend(dict(candidate=label, opponent="hard", **row) for row in rows)
        print(f"{label}: {stats['net_points']:+.1f} points/hand", flush=True)
    pairs = []
    for hybrid in ("ppo_discards_bc_other", "bc_discards_ppo_other"):
        for reference in ("full_ppo", "full_bc"):
            pairs.append(dict(candidate=hybrid, reference=reference, opponent="hard",
                              **paired_points(panels[hybrid], panels[reference])))
    write_csv(args.output / "games.csv", games)
    write_csv(args.output / "summary.csv", summaries)
    write_csv(args.output / "paired.csv", pairs)
    print(f"Paired score differences and 95% deal-bootstrap intervals: {args.output / 'paired.csv'}")


if __name__ == "__main__":
    main()
