"""Paired, deal-held-out test of return prediction from public Mahjong features."""
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from mahjong_rl.agents.controllers import NETWORK, RULE
from mahjong_rl.agents.neural_agent import public_critic_features, shared_latent
from mahjong_rl.logging import write_csv
from mahjong_rl.simulation import Player, simulator
from mahjong_rl.training.checkpointing import read, write_archive


@jax.jit
def predictors(p, x, mask):
    latent = shared_latent(p, x, mask)
    public = public_critic_features(x, mask)
    return jnp.concatenate([latent, public], axis=1)


def collect_block(cfg, clone, first, count):
    sim = simulator(cfg.game, cfg.candidate_head, cfg.ukeire)
    student, hard = Player(NETWORK, clone), Player(RULE)
    features, masks, outcomes, ids = [], [], [], []
    for deal in range(first, first + count):
        tables = []
        for seat in range(4):
            # At initialization every historical policy is the starting clone.
            rng = np.random.default_rng([deal, seat])
            players = [hard if rng.random() < .5 else student for _ in range(4)]
            players[seat] = student
            tables.append((deal, seat, players))
        for ep in sim.play_many(tables, cfg.num_envs):
            keep = (ep.trace["actor"] == ep.seat) & (ep.trace["mask"].sum(axis=1) > 1)
            features.append(jax.tree.map(lambda a: a[keep], ep.trace["x"]))
            masks.append(ep.trace["mask"][keep])
            outcomes.extend([ep.reward(cfg.reward, cfg.score_scale)] * int(keep.sum()))
            ids.extend([deal] * int(keep.sum()))
    x = jax.tree.map(lambda *xs: np.concatenate(xs), *features)
    mask = np.concatenate(masks)
    chunks = []
    for start in range(0, len(mask), 256):
        indices = np.arange(start, min(start + 256, len(mask)))
        padded = np.pad(indices, (0, 256 - len(indices)), mode="edge")
        inputs = {k: v[padded] for k, v in x.items()}
        chunks.append(np.asarray(predictors(clone, inputs, mask[padded]))[:len(indices)])
    return dict(x=np.concatenate(chunks), y=np.asarray(outcomes), deal=np.asarray(ids))


def ridge_prediction(x, y, test):
    """Identical fixed regularization for all probes; fit scaling only on training rows."""
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale > 1e-6, scale, 1.)
    x = (x - mean) / scale
    penalty = 0.001 * len(y) * np.eye(x.shape[1])
    weights = np.linalg.solve(x.T @ x + penalty, x.T @ (y - y.mean()))
    return y.mean() + ((test - mean) / scale) @ weights


def run(bc, output, first_deal=24000000, fit_deals=1024, test_deals=256, block=32):
    cfg, clone, meta = read(bc)
    if meta["kind"] != "bc" or not cfg.ukeire or cfg.game.round_mode != "single" or cfg.reward != "score":
        raise ValueError("Expected the frozen single-hand ukeire clone")
    protocol = dict(clone_sha256=hashlib.sha256(bc.read_bytes()).hexdigest(), features_version=1,
                    first=first_deal, fit_deals=fit_deals, test_deals=test_deals, block=block)
    parts = []
    total = fit_deals + test_deals
    for offset in range(0, total, block):
        count = min(block, total - offset)
        file = output / "blocks" / f"{first_deal + offset}.npz"
        if not file.exists():
            write_archive(file, protocol, collect_block(cfg, clone, first_deal + offset, count))
        with np.load(file, allow_pickle=False) as f:
            if json.loads(str(f["manifest"])) != protocol:
                raise ValueError(f"Probe protocol or clone changed at {file}")
            parts.append({k: f[k] for k in ("x", "y", "deal")})
        print(f"Critic probe: {offset + count}/{total} deals", flush=True)
    data = jax.tree.map(lambda *xs: np.concatenate(xs), *parts)
    test = data["deal"] >= first_deal + fit_deals
    x = data["x"].astype(np.float64)
    y = data["y"]
    width = clone["b1"].size
    prediction = {"zero": np.zeros(test.sum())}
    for name, cols in [("phase", slice(width, width+1)), ("latent", slice(0, width)), ("enriched", slice(None))]:
        prediction[name] = ridge_prediction(x[~test, cols], y[~test], x[test, cols])
    target, wall, threat = y[test], x[test, width], x[test, width+1]
    scores = []
    for name, pred in prediction.items():
        for group, keep in [("all", np.ones(len(pred), bool)), ("early", wall >= .5), ("late", wall < .5),
                            ("riichi_threat", threat > 0), ("no_riichi_threat", threat == 0)]:
            if not keep.any():
                continue
            err = pred[keep] - target[keep]
            var = target[keep].var()
            scores.append(dict(probe=name, group=group, choices=int(keep.sum()), bias=err.mean(),
                               rmse=np.sqrt(np.mean(err**2)), explained_variance=1-err.var()/var if var else None))
    # Resample whole test deals; keep decisions weighted as in the primary MSE.
    improvement = (prediction["latent"] - target)**2 - (prediction["enriched"] - target)**2
    _, inv = np.unique(data["deal"][test], return_inverse=True)
    counts, sums = np.bincount(inv), np.bincount(inv, weights=improvement)
    idx = np.random.default_rng(123).integers(len(sums), size=(2000, len(sums)))
    lo, hi = np.quantile(sums[idx].sum(1)/counts[idx].sum(1), [.025, .975])
    primary = dict(held_out_deals=len(sums), latent_minus_enriched_mse=improvement.mean(), ci_low=lo, ci_high=hi)
    write_csv(output / "scores.csv", scores)
    write_csv(output / "paired.csv", [primary])
    print(f"Critic MSE improvement: {primary}", flush=True)


if __name__ == "__main__":
    run(Path("models/ukeire-teacher-bc.npz"), Path("results/ukeire-public-critic"))
