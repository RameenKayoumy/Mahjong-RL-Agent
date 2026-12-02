"""Measure departure from the behavior clone on its original held-out discards."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from mahjong_rl.agents.neural_agent import discard_ids, distribution, forward
from mahjong_rl.agents.ukeire import pre_tenpai_ukeire
from mahjong_rl.logging import write_csv
from mahjong_rl.training import checkpointing as ck
from mahjong_rl.training.behavior_cloning import demonstration_features, validation_mask


def validation_discards(cfg, path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["manifest"]))
        games = data["game_id"]
        held = validation_mask(games, np.random.default_rng(cfg.seed))
        mask = data["mask"]
        discards = mask[:, np.asarray(discard_ids())].sum(axis=1)
        include = held & (discards >= 2) & (discards == mask.sum(axis=1))
        if not include.any():
            raise ValueError("No held-out decisions with at least two discards as the only legal actions")
        features = demonstration_features(cfg, data, meta, include)
        return features, mask[include], len(np.unique(games[include]))


@jax.jit
def policy_logp(params, features, mask):
    return distribution(forward(params, features, mask)[0], mask)


@jax.jit
def held_out_ukeire(discards):
    # validation_discards retained only real discard decisions.
    return jax.lax.map(lambda rows: pre_tenpai_ukeire(rows, True), discards)


def ukeire_metrics(logp, masks, discards, counts):
    """Probability of a widest minimum-shanten discard when ukeire breaks a tie."""
    ids = np.asarray(discard_ids())
    legal = masks[:, ids]
    shanten = discards[..., 0]
    minimum = np.where(legal, shanten, 14).min(axis=1, keepdims=True)
    efficient = legal & (shanten == minimum)
    widest = np.where(efficient, counts, 0).max(axis=1, keepdims=True)
    eligible = (minimum[:, 0] > 0) & (efficient & (counts < widest)).any(axis=1)
    best = efficient & (counts == widest)
    mass = (np.exp(logp[:, ids]) * best).sum(axis=1)
    return dict(ukeire_tie_decisions=int(eligible.sum()),
                mass_on_widest_min_shanten=float(mass[eligible].mean()) if eligible.any() else None)


def discard_metrics(policy_lp, clone_lp):
    """Unweighted means over the same held-out decisions for both policies."""
    actions = np.argmax(clone_lp, axis=1)
    p = np.exp(policy_lp)
    return dict(clone_top_agreement=float(np.mean(np.argmax(policy_lp, axis=1) == actions)),
                mass_on_clone_top=float(np.mean(p[np.arange(len(p)), actions])),
                kl_to_clone=float(np.mean(np.sum(p * (policy_lp - clone_lp), axis=1))))


def audit(clone, candidates, data_path=None, *, measure_ukeire=False):
    cfg, reference, meta = ck.read(clone)
    if meta["kind"] != "bc":
        raise ValueError("--bc must identify the behavior-cloning checkpoint")
    if measure_ukeire and not cfg.candidate_head:
        raise ValueError("--ukeire requires a structured discard demonstration dataset")
    path = data_path or meta["info"]["dataset"]
    features, masks, games = validation_discards(cfg, path)

    def log_probs(params):
        batches = []
        for start in range(0, len(masks), 256):
            rows = slice(start, start + 256)
            x = {k: v[rows] for k, v in features.items()}
            batches.append(np.asarray(policy_logp(params, x, masks[rows])))
        return np.concatenate(batches)

    clone_lp = log_probs(reference)
    results = []
    for candidate in candidates:
        other, policy, manifest = ck.read(candidate)
        if (cfg.game, cfg.candidate_head) != (other.game, other.candidate_head):
            raise ValueError(f"{candidate} needs the clone's rules and observation encoder")
        if (other.ukeire or measure_ukeire) and "ukeire" not in features:
            # Recover the new feature from the frozen clone's original validation set.
            features["ukeire"] = np.concatenate([
                np.asarray(held_out_ukeire(features["discards"][i:i + 256]))
                for i in range(0, len(masks), 256)
            ])
        lp = log_probs(policy)
        metrics = discard_metrics(lp, clone_lp)
        if measure_ukeire:
            metrics.update(ukeire_metrics(lp, masks, features["discards"], features["ukeire"]))
        results.append(dict(candidate=candidate, clone=clone, dataset=str(path),
                            checkpoint_update=manifest["info"].get("update"),
                            held_out_games=games, decisions=len(masks), **metrics))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", nargs="+")
    parser.add_argument("--bc", required=True)
    parser.add_argument("--data", help="Original demonstration file, if moved since cloning")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ukeire", action="store_true", help="Measure widest-discard mass for structured policies")
    args = parser.parse_args()
    rows = audit(args.bc, args.candidates, args.data, measure_ukeire=args.ukeire)
    write_csv(args.output, rows)
    for row in rows:
        print(f"{row['candidate']}: {row['decisions']} held-out discards, "
              f"clone agreement {row['clone_top_agreement']:.2%}, "
              f"probability on clone choice {row['mass_on_clone_top']:.2%}, "
              f"KL to clone {row['kl_to_clone']:.4f} nats")


if __name__ == "__main__":
    main()
