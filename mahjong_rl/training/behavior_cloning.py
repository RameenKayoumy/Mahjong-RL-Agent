"""Supervised warm starts from complete, game-disjoint rule-based demonstrations."""
from dataclasses import asdict, replace
from pathlib import Path
import json

import jax
import jax.numpy as jnp
import numpy as np
import optax

from mahjong_rl.agents.neural_agent import UKEIRE_ENCODER, discard_ids, distribution, forward
from mahjong_rl.agents.ukeire import pre_tenpai_ukeire
from mahjong_rl.agents.controllers import BASELINES
from mahjong_rl.evaluation.evaluate import evaluate
from mahjong_rl.logging import write_csv
from mahjong_rl.simulation import NETWORK, RULE, Player, simulator
from mahjong_rl.training import checkpointing as ck
from mahjong_rl.training.ppo import optimizer, minibatches


def discard_quality(logp, mask, actions, features, weight):
    """Sums over decisions with two or more discards and no non-discard alternative."""
    ids = discard_ids()
    legal = mask[..., ids]
    count = legal.sum(-1)
    include = weight * ((count >= 2) & (count == mask.sum(-1)))
    distance = features[..., 0]
    best = jnp.min(jnp.where(legal, distance, 14), axis=-1, keepdims=True)
    efficient = legal & (distance == best)
    teacher = (actions[:, None] == ids) & efficient
    mass = (jnp.exp(logp[..., ids]) * efficient).sum(-1)
    return jnp.stack([include.sum(), (include * mass).sum(),
                      (include * teacher.any(-1)).sum(),
                      (include * (logp.argmax(-1) == actions)).sum()])


def collect(cfg, games, path, *, teacher="hard"):
    if games < 2 or Path(path).exists():
        raise ValueError("Use at least two games and a fresh dataset path")
    controller = Player(BASELINES[teacher])
    sim = simulator(cfg.game, cfg.candidate_head, cfg.ukeire)
    buffers = []
    for start in range(0, games, cfg.num_envs):
        tables = [(cfg.seed + i, 0, [controller] * 4)
                  for i in range(start, min(start + cfg.num_envs, games))]
        for ep in sim.play_many(tables, cfg.num_envs, demonstrations=True):
            t = ep.trace
            valid = ~t["forced"]
            buffers.append(dict(**{k: v[valid] for k, v in t["x"].items()}, mask=t["mask"][valid],
                                action=t["action"][valid], game_id=np.full(valid.sum(), ep.seed, np.int64)))
    data = jax.tree.map(lambda *xs: np.concatenate(xs), *buffers)
    meta = dict(ck.specification(cfg), kind="demonstrations", config=asdict(cfg), games=games, teacher=teacher)
    ck.write_archive(path, meta, data)
    print(f"Wrote {len(data['action'])} visible observations and rule actions from {games} games to {path}")


def validation_mask(game_ids, rng):
    """Hold out whole demonstration games. The same split is used for policy audits."""
    games = rng.permutation(np.unique(game_ids))
    if len(games) < 2:
        raise ValueError("Need at least two distinct demonstration games")
    return np.isin(game_ids, games[:max(1, len(games) // 10)])


@jax.jit
def _ukeire_batch(rows, discard_nodes):
    return jax.lax.map(lambda pair: pre_tenpai_ukeire(*pair), (rows, discard_nodes))


def reconstruct_ukeire(features):
    """Recover the online feature from public-discard-candidates-v1 observations."""
    rows = features["discards"]
    # The final board scalar in this encoder is the observed is_discard_node flag.
    nodes = features["board"][:, -1].astype(bool)
    return np.concatenate([np.asarray(_ukeire_batch(rows[i:i+256], nodes[i:i+256]))
                           for i in range(0, len(rows), 256)])


def demonstration_features(cfg, archive, meta, rows=slice(None)):
    """Validate the stored encoder, then load exactly the student's public inputs."""
    stored_ukeire = meta["encoder"] == UKEIRE_ENCODER
    source_cfg = replace(cfg, ukeire=stored_ukeire) if cfg.candidate_head else cfg
    ck.validate(meta, source_cfg)
    if meta["kind"] != "demonstrations" or meta["config"]["game"] != asdict(cfg.game):
        raise ValueError("Demonstration format or table rules differ")
    keys = simulator(cfg.game, cfg.candidate_head, cfg.ukeire).features
    features = {k: archive[k][rows] for k in keys if k != "ukeire" or stored_ukeire}
    if cfg.ukeire and not stored_ukeire:
        print("Reconstructing public ukeire counts for the archived decisions.", flush=True)
        features["ukeire"] = reconstruct_ukeire(features)
    return features


def clone(cfg, data_path, path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Choose a new BC checkpoint path: {path}")
    sim = simulator(cfg.game, cfg.candidate_head, cfg.ukeire)
    with np.load(data_path, allow_pickle=False) as f:
        meta = json.loads(str(f["manifest"]))
        features = demonstration_features(cfg, f, meta)
        data = dict(x=features, action=f["action"], mask=f["mask"])
        gids = f["game_id"]
    actions, masks = data["action"], data["mask"]
    if (len(gids) != len(actions) or masks.shape != (len(actions), sim.actions)
            or np.any(actions < 0) or np.any(actions >= masks.shape[1])
            or not masks[np.arange(len(actions)), actions].all()):
        raise ValueError("Invalid demonstration actions or legal masks")
    rng = np.random.default_rng(cfg.seed)
    held = validation_mask(gids, rng)
    fit, val = np.flatnonzero(~held), np.flatnonzero(held)
    p = sim.initialize(cfg.seed, cfg.width, cfg.public_critic)
    tx = optimizer(cfg)
    opt_state = tx.init(p)

    def objective(params, b, valid):
        logits, _ = forward(params, b["x"], b["mask"])
        lp = distribution(logits, b["mask"])
        chosen = jnp.take_along_axis(lp, b["action"][:, None], axis=-1)[:, 0]
        accuracy = jnp.sum(valid * (lp.argmax(-1) == b["action"])) / valid.sum()
        return -(valid * chosen).sum() / valid.sum(), accuracy

    @jax.jit
    def step(p, opt_state, b, valid):
        (loss, acc), grad = jax.value_and_grad(objective, has_aux=True)(p, b, valid)
        updates, opt_state = tx.update(grad, opt_state, p)
        return optax.apply_updates(p, updates), opt_state, loss, acc

    assess = jax.jit(objective)
    @jax.jit
    def assess_discards(params, b, valid):
        logits, _ = forward(params, b["x"], b["mask"])
        return discard_quality(distribution(logits, b["mask"]), b["mask"],
                               b["action"], b["x"]["discards"], valid)

    log = []
    best_params, best_loss, best_epoch = p, np.inf, 0
    for epoch in range(1, cfg.epochs + 1):
        stats = dict(epoch=epoch)
        for name, subset in (("train", fit), ("validation", val)):
            sums = np.zeros(2)
            discard_sums = np.zeros(4)
            for ids, valid in minibatches(len(subset), cfg.minibatch, rng):
                b = jax.tree.map(lambda a: a[subset[ids]], data)
                if name == "train":
                    p, opt_state, loss, acc = step(p, opt_state, b, valid)
                else:
                    loss, acc = assess(p, b, valid)
                    if cfg.candidate_head:
                        discard_sums += np.asarray(assess_discards(p, b, valid))
                sums += np.array([loss, acc]) * valid.sum()
            stats[f"{name}_loss"], stats[f"{name}_accuracy"] = map(float, sums / len(subset))
            if discard_sums[0]:
                stats["validation_discard_count"] = int(discard_sums[0])
                for metric, total in zip(("min_shanten_mass", "teacher_min_shanten", "discard_accuracy"),
                                         discard_sums[1:], strict=True):
                    stats[f"validation_{metric}"] = float(total / discard_sums[0])
        if not np.isfinite(list(stats.values())).all():
            raise FloatingPointError(f"Non-finite BC metrics: {stats}")
        log.append(stats)
        if stats["validation_loss"] < best_loss:
            best_params, best_loss, best_epoch = p, stats["validation_loss"], epoch
        print(stats, flush=True)
    if cfg.candidate_head:
        p = best_params
    ck.save(path, cfg, {"current": p}, kind="bc",
            info=dict(dataset=str(data_path), teacher=meta.get("teacher", "hard"), train_games=len(np.unique(gids[fit])),
                      validation_games=len(np.unique(gids[val])),
                      selected_epoch=best_epoch if cfg.candidate_head else cfg.epochs))
    write_csv(path.with_suffix(".metrics.csv"), log)
    scores, rows = evaluate(cfg, Player(NETWORK, p), Player(RULE), cfg.eval_deals, cfg.eval_seed)
    write_csv(path.with_suffix(".evaluation.csv"), [dict(opponent="rule", **scores)])
    write_csv(path.with_suffix(".games.csv"), rows)
    print(f"Cloned checkpoint {path}, evaluation vs rule: {scores}", flush=True)
