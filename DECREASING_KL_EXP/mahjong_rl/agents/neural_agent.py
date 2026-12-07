"""Seat-visible features and a compact shared actor-critic, using plain JAX."""
import jax
import jax.numpy as jnp
import mahjax
from mahjong_rl.agents.ukeire import pre_tenpai_ukeire

ENCODER = "public-board-events-v1"
CANDIDATE_ENCODER = "public-discard-candidates-v1"
UKEIRE_ENCODER = "public-discard-ukeire-v1"
HISTORY = 8
EMBED = 8
PUBLIC_VALUE_SCALES = (1, 3, 1, 8, 64, 16)


def discard_ids():
    return jnp.append(jnp.arange(mahjax.Tile.NUM_TILE_TYPE_WITH_RED), mahjax.Action.TSUMOGIRI)


def discard_features(obs, rivers):
    """Rows follow discard_ids(), including red variants and the actual drawn tile."""
    tile = jnp.append(jnp.arange(37), obs["last_draw"].clip(0, 36))
    kind = mahjax.Tile.to_tile_type(tile)
    sh = obs["discard_shanten"][kind]
    # Special closed hands cease to be possible once any meld exists, including a closed kan.
    minimum = jnp.where((obs["melds"][0, 0] >= 0).any(), sh[:, 0], sh.min(-1))
    waits = obs["discard_can_win"] > 0
    live = (4 - obs["tiles_seen"]).clip(0, 4).astype(jnp.int32)
    safe = (rivers[1:, kind] > 0) & obs["riichi"][1:, None]
    outside = jnp.where(kind < 27, jnp.minimum(kind % 9, 8 - kind % 9), 0)
    return jnp.stack([minimum, *sh.T, waits.sum(-1)[kind], (waits @ live)[kind],
                      obs["hand"][kind], obs["tiles_seen"][kind], safe.sum(0),
                      obs["riichi"][1:].sum() - safe.sum(0), outside, kind >= 27,
                      tile >= 34, tile == obs["last_draw"],
                      discard_ids() == mahjax.Action.TSUMOGIRI], axis=-1).astype(jnp.int8)


def encode(obs, candidate_head=False, ukeire=False):
    """Transform one unbatched env.observe dictionary. All indices are seat-relative."""
    seats, actions, drawn = obs["action_history"].astype(jnp.int32)
    tiles = mahjax.Tile.to_tile_type(actions)
    discard = (seats >= 0) & (actions >= 0) & (actions < 37) & (drawn >= 0)
    rivers = jnp.zeros((4, 34)).at[seats.clip(0, 3), tiles.clip(0, 33)].add(discard)
    # Last eight public events, oldest first, left-padded by -1.
    indices = jnp.sum(seats >= 0) - HISTORY + jnp.arange(HISTORY)
    events = jnp.where(indices[:, None] >= 0, obs["action_history"].T[indices.clip(0)], -1)
    def tile_indicator(value):
        return jax.nn.one_hot(value, 37)
    parts = [
        obs["hand"] / 4, obs["is_red"], obs["tiles_seen"] / 4, obs["can_win"],
        obs["discard_shanten"].reshape(-1) / 14, rivers.reshape(-1) / 4,
        tile_indicator(obs["dora_indicators"]).sum(0), tile_indicator(obs["last_draw"]),
        tile_indicator(obs["target"]), (obs["scores"].astype(jnp.float32) - 250) / 250,
        obs["riichi"], obs["ippatsu"], obs["is_hand_concealed"],
        jax.nn.one_hot(obs["last_player"], 4), jax.nn.one_hot(obs["seat_wind"], 4),
        jax.nn.one_hot(obs["prevalent_wind"], 4),
        jnp.stack([obs["round"] / 12, obs["round_limit"] / 8, obs["honba"] / 10,
                   obs["kyotaku"] / 10, obs["wall_remaining"] / 70, obs["shanten_count"] / 8,
                   obs["furiten"], obs["is_discard_node"]]),
    ]
    features = {"board": jnp.concatenate(parts).astype(jnp.float32), "events": events.astype(jnp.int8),
                "melds": obs["melds"].reshape(3, 16).T.astype(jnp.int8)}
    if candidate_head:
        features["discards"] = discard_features(obs, rivers)
        if ukeire:
            features["ukeire"] = pre_tenpai_ukeire(features["discards"], obs["is_discard_node"])
    return features


def init_params(key, width, features, num_actions):
    keys = iter(jax.random.split(key, 6))
    def weights(n, m, gain=1.0):
        return jax.random.normal(next(keys), (n, m)) * (gain / n**0.5)
    # Event embeddings concatenate action, relative seat one-hot and draw flag.
    size = features["board"].shape[-1] + num_actions + HISTORY * (EMBED + 4 + 2) + 16 * (2*EMBED + 4)
    params = {"actions": weights(num_actions + 1, EMBED), "tiles": weights(38, EMBED),
            "w1": weights(size, width), "b1": jnp.zeros(width),
            "w2": weights(width, width), "b2": jnp.zeros(width),
            "pi": weights(width, num_actions, 0.01), "bp": jnp.zeros(num_actions),
            "v": weights(width, 1), "bv": jnp.zeros(1)}
    if "discards" in features:
        # Distinct substream preserves the initialization of the shared backbone.
        keys = iter(jax.random.split(jax.random.fold_in(key, 1), 3))
        params.update(discard_w=weights(features["discards"].shape[-1] + 1, 24),
                      discard_context=weights(width, 24), discard_out=weights(24, 1))
    if "ukeire" in features:
        params = with_ukeire_weights(params)
    return params


def with_ukeire_weights(params):
    """Extend a structured policy while preserving its actor and critic outputs."""
    return dict(params, ukeire_w=jnp.zeros_like(params["discard_w"][0]))


def with_public_critic(params):
    """Add a trainable, initially zero contribution to the value prediction."""
    return dict(params, public_value_w=jnp.zeros(len(PUBLIC_VALUE_SCALES), dtype=params["v"].dtype))


def public_critic_features(x, mask):
    """Same six unscaled, seat-visible inputs as the held-out linear probe."""
    rows = x["discards"]
    wall = x["board"][..., -4]  # Already normalized by 70 in encode().
    threat = rows[..., 0, 8] + rows[..., 0, 9]  # Safe plus unsafe opposing riichis.
    legal = mask[..., discard_ids()] & (x["board"][..., -1:] > 0)
    shanten = rows[..., 0]
    minimum = jnp.min(jnp.where(legal, shanten, 99), axis=-1)
    fastest = legal & (shanten == minimum[..., None])
    width = jnp.max(jnp.where(fastest, x["ukeire"], 0), axis=-1)
    waits = jnp.max(jnp.where(fastest, rows[..., 5], 0), axis=-1)
    candidate = legal.any(axis=-1)
    return jnp.stack((wall, threat, candidate, jnp.where(candidate, minimum, 0), width, waits), axis=-1)


def candidate_scores(p, features, mask, h, ukeire=None):
    raw = features.astype(jnp.float32)
    legal = mask[..., discard_ids()]
    shanten = raw[..., 0]
    best = jnp.min(jnp.where(legal, shanten, 14), axis=-1, keepdims=True)
    gap = jnp.maximum(shanten - best, 0)
    scale = jnp.array([6, 8, 13, 13, 8, 16, 4, 4, 3, 3, 4, 1, 1, 1, 1])
    inputs = jnp.concatenate((gap[..., None], raw / scale), axis=-1)
    activation = inputs @ p["discard_w"] + (h @ p["discard_context"])[..., None, :]
    if "ukeire_w" in p:
        activation = activation + (ukeire.astype(jnp.float32) / 64)[..., None] * p["ukeire_w"]
    hidden = jax.nn.silu(activation)
    return (hidden @ p["discard_out"])[..., 0]


def shared_latent(p, x, mask):
    """Frozen public board and event representation shared by the actor and critic."""
    ev, meld = x["events"].astype(jnp.int32), x["melds"].astype(jnp.int32)
    events = jnp.concatenate([p["actions"][ev[..., 1] + 1], jax.nn.one_hot(ev[..., 0], 4),
                              jax.nn.one_hot(ev[..., 2], 2)], -1)
    sets = jnp.concatenate([p["actions"][meld[..., 0] + 1], p["tiles"][meld[..., 1] + 1],
                            jax.nn.one_hot(meld[..., 2], 4)], -1)
    prefix = mask.shape[:-1]
    inputs = jnp.concatenate([x["board"], mask, events.reshape((*prefix, -1)),
                              sets.reshape((*prefix, -1))], -1)
    h = jnp.tanh(inputs @ p["w1"] + p["b1"])
    return jnp.tanh(h @ p["w2"] + p["b2"])


def forward(p, x, mask):
    """Accept one observation or arbitrary leading batch dimensions."""
    h = shared_latent(p, x, mask)
    logits = h @ p["pi"] + p["bp"]
    if "discard_w" in p:
        logits = logits.at[..., discard_ids()].add(candidate_scores(p, x["discards"], mask, h, x.get("ukeire")))
    value = (h @ p["v"] + p["bv"])[..., 0]
    if "public_value_w" in p:
        features = public_critic_features(x, mask) / jnp.asarray(PUBLIC_VALUE_SCALES)
        value = value + features @ p["public_value_w"]
    return logits, value


def distribution(logits, mask):
    """Illegal probabilities are exactly zero. Finite sentinels keep 0*log(p) safe."""
    return jax.nn.log_softmax(jnp.where(mask, logits, jnp.finfo(logits.dtype).min), axis=-1)


def sample(p, x, mask, key):
    logits, value = forward(p, x, mask)
    logp = distribution(logits, mask)
    action = jax.random.categorical(key, logp).astype(jnp.int32)
    return action, logp[action], value


def greedy(p, x, mask, key):
    """Deterministic play: the most probable legal action. For evaluation only, not PPO collection."""
    logits, value = forward(p, x, mask)
    logp = distribution(logits, mask)
    action = jnp.argmax(logp).astype(jnp.int32)
    return action, logp[action], value
