"""Learner-decision GAE and masked PPO on one immutable behavior batch."""
import jax
import jax.numpy as jnp
import numpy as np
import optax

from mahjong_rl.agents.neural_agent import distribution, forward


def gae(rewards, values, gamma, lam, bootstrap=0.0):
    """One uninterrupted learner trajectory. Caller supplies zero for a terminal end."""
    advantages = np.empty(len(values), np.float32)
    following = float(bootstrap)
    tail = 0.0
    for i in reversed(range(len(values))):
        delta = float(rewards[i]) + gamma * following - float(values[i])
        tail = delta + gamma * lam * tail
        advantages[i] = tail
        following = values[i]
    return advantages, advantages + values


def trajectory(ep, cfg):
    t = ep.trace
    keep = (t["actor"] == ep.seat) & ~t["forced"]
    rows = {k: jax.tree.map(lambda x: x[keep], t[k]) for k in ("x", "mask", "action", "logp", "value")}
    rewards = np.zeros(keep.sum(), np.float32)
    if len(rewards):
        # The terminal outcome belongs to the last learner action even if another seat ended the game.
        rewards[-1] = ep.reward(cfg.reward, cfg.score_scale)
    rows["adv"], rows["target"] = gae(rewards, rows.pop("value"), cfg.gamma, cfg.gae_lambda)
    return rows


def optimizer(cfg):
    return optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.learning_rate))


def clipped_surrogate(ratio, advantage, clip):
    return jnp.minimum(ratio * advantage, jnp.clip(ratio, 1 - clip, 1 + clip) * advantage)


def make_update(cfg, tx):
    @jax.jit
    def update(params, opt_state, batch, weight, reference, kl_weight=None):
        def mean(a):
            return (weight * a).sum() / weight.sum()
        def loss(p):
            logits, v = forward(p, batch["x"], batch["mask"])
            lp = distribution(logits, batch["mask"])
            chosen = jnp.take_along_axis(lp, batch["action"][:, None], axis=1)[:, 0]
            lr = chosen - batch["logp"]
            ratio = jnp.exp(lr)
            policy = -mean(clipped_surrogate(ratio, batch["adv"], cfg.clip))
            value = 0.5 * mean(jnp.square(v - batch["target"]))
            prob = jnp.exp(lp)
            entropy = -mean(jnp.sum(prob * lp, -1))
            ref_kl = jnp.float32(0)
            if cfg.kl_coef:
                ref = distribution(forward(reference, batch["x"], batch["mask"])[0], batch["mask"])
                ref_kl = mean(jnp.sum(prob * (lp - ref), -1))
            coef = cfg.kl_coef if kl_weight is None else kl_weight
            total = policy + cfg.value_coef * value - cfg.entropy_coef * entropy + coef * ref_kl
            return total, dict(loss=total, policy_loss=policy, value_loss=value, entropy=entropy,
                               bc_kl=ref_kl, approx_kl=mean(jnp.expm1(lr) - lr),
                               clip_fraction=mean((jnp.abs(ratio - 1) > cfg.clip).astype(v.dtype)))
        (_, stats), grads = jax.value_and_grad(loss, has_aux=True)(params)
        steps, opt_state = tx.update(grads, opt_state, params)
        return optax.apply_updates(params, steps), opt_state, dict(stats, grad_norm=optax.tree.norm(grads))
    return update


def minibatches(count, size, rng):
    order = rng.permutation(count)
    for start in range(0, count, size):
        ids = order[start:start + size]
        valid = np.arange(size) < len(ids)
        yield np.pad(ids, (0, size - len(ids)), mode="edge"), valid


@jax.jit
def choice_probabilities(params, x, mask):
    return jnp.exp(distribution(forward(params, x, mask)[0], mask))


def choice_shift(before, after, x, mask):
    """Full-distribution movement on genuine choices, holding observations fixed."""
    indices = np.flatnonzero(mask.sum(axis=1) > 1)
    tv_sum, switches = 0., 0
    for start in range(0, len(indices), 256):
        idx = indices[start:start + 256]
        n = len(idx)
        idx = np.pad(idx, (0, 256 - n), mode="edge")
        inputs = {k: a[idx] for k, a in x.items()}
        p = np.asarray(choice_probabilities(before, inputs, mask[idx]))[:n]
        q = np.asarray(choice_probabilities(after, inputs, mask[idx]))[:n]
        tv_sum += float(np.abs(p - q).sum()) / 2
        switches += int((p.argmax(1) != q.argmax(1)).sum())
    return len(indices), tv_sum / max(1, len(indices)), switches / max(1, len(indices))


def optimize(rows, params, opt_state, reference, rng, cfg, update, *, update_number, measure_choices=False):
    batch = jax.tree.map(lambda *xs: np.concatenate(xs), *rows)
    adv = batch["adv"]
    n = len(adv)
    coef = cfg.kl_decay.weight(cfg.kl_coef, update_number) if cfg.kl_decay else cfg.kl_coef
    # The constant-weight path also reproduces runs saved before scheduling was added.
    kl_weight = None if coef == cfg.kl_coef else np.float32(coef)
    diagnostics = dict(kl_weight=coef, adv_mean=float(adv.mean()), adv_std=float(adv.std()),
                       return_mean=float(batch["target"].mean()))
    batch["adv"] = (adv - adv.mean()) / max(adv.std(), 1e-8)
    initial = params
    sums = {}
    for _ in range(cfg.epochs):
        for ids, valid in minibatches(n, cfg.minibatch, rng):
            b = jax.tree.map(lambda a: a[ids], batch)
            params, opt_state, stats = update(params, opt_state, b, valid, reference, kl_weight)
            for k, v in jax.device_get(stats).items():
                sums[k] = sums.get(k, 0.0) + float(v) * valid.sum()
    delta = optax.tree.norm(jax.tree.map(lambda a, b: a - b, params, initial))
    stats = dict(diagnostics, **{k: float(v / (n * cfg.epochs)) for k, v in sums.items()},
                 parameter_delta=float(delta), decisions=n)
    if measure_choices:
        stats["choice_count"], stats["update_choice_tv"], stats["update_choice_top_changed"] = choice_shift(
            initial, params, batch["x"], batch["mask"])
    if "ukeire_w" in params:
        stats["ukeire_weight_norm"] = float(jnp.linalg.norm(params["ukeire_w"]))
    if "public_value_w" in params:
        stats["public_value_weight_norm"] = float(jnp.linalg.norm(params["public_value_w"]))
    if not np.isfinite(list(stats.values())).all():
        raise FloatingPointError(f"Non-finite PPO update: {stats}")
    return params, opt_state, stats
