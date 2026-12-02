"""Atomic numeric NPZ archives with a versioned JSON manifest. No pickle."""
import json
import os
import time
from dataclasses import asdict
from io import BytesIO
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import jax
import jax.numpy as jnp
import numpy as np

from mahjong_rl.agents.neural_agent import CANDIDATE_ENCODER, ENCODER, UKEIRE_ENCODER
from mahjong_rl.config import Config
from mahjong_rl.simulation import simulator
from mahjong_rl.training.ppo import optimizer


def write_archive(path, meta, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as f:
            np.savez_compressed(f, manifest=np.array(json.dumps(meta, allow_nan=False)), **arrays)
            f.flush()
            os.fsync(f.fileno())
        # A Windows reader can briefly hold the destination without delete-sharing.
        for attempt in range(20):
            try:
                os.replace(tmp, path)
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in (5, 32) or attempt == 19:
                    raise
                time.sleep(0.1)
    finally:
        tmp.unlink(missing_ok=True)


def specification(cfg):
    sim = simulator(cfg.game, cfg.candidate_head, cfg.ukeire)
    encoder = CANDIDATE_ENCODER if cfg.candidate_head else ENCODER
    if cfg.ukeire:
        encoder = UKEIRE_ENCODER
    return dict(format=1, encoder=encoder, actions=sim.actions, observation=sim.spec,
                versions={k: version(k) for k in ("mahjax", "jax", "jaxlib", "numpy", "optax")})


def validate(meta, cfg):
    expected = specification(cfg)
    for k in expected:
        if meta.get(k) != expected[k]:
            raise ValueError(f"Incompatible {k} in archive. Restore with its recorded environment.")


def save(path, cfg, policies, *, kind="policy", info=None, opt_state=None):
    meta = dict(specification(cfg), config=asdict(cfg), kind=kind, info=info or {}, members=list(policies))
    if kind == "training":
        meta["eval_schedule_version"] = 2
    arrays = {f"{name}/{key}": a for name, params in policies.items() for key, a in params.items()}
    if opt_state is not None:
        arrays.update({f"adam/{i}": a for i, a in enumerate(jax.tree.leaves(opt_state))})
    write_archive(path, meta, arrays)


def _restore_array(archive, key, expected):
    a = archive[key]
    if a.shape != expected.shape or a.dtype != expected.dtype or not np.isfinite(a).all():
        raise ValueError(f"Invalid tensor {key}: {a.shape}, {a.dtype}")
    return jnp.asarray(a)


def read(path, member="current", *, resume=False):
    """A path#member selector can address any embedded frozen snapshot."""
    parts = str(path).rsplit("#", 1)
    if len(parts) == 2:
        if resume:
            raise ValueError("Resume needs the whole training checkpoint")
        path, member = parts
    # Release the file handle before JAX initialization or tensor validation.
    # A concurrent trainer can publish its next checkpoint while this one loads.
    with np.load(BytesIO(Path(path).read_bytes()), allow_pickle=False) as f:
        meta = json.loads(str(f["manifest"]))
        settings = meta["config"]
        # Old training runs embedded the then-default panels. Apply today's default
        # when resuming or deriving a replication, while keeping the original record.
        if (meta["kind"] == "training" and meta.get("eval_schedule_version", 1) == 1
                and settings.get("eval_opponents") in (["easy", "medium", "hard"], ["random", "rule"])):
            settings = {**settings, "eval_opponents": ["hard"]}
        cfg = Config.from_dict(settings)
        validate(meta, cfg)
        if member not in meta["members"]:
            raise ValueError(f"Unknown policy {member}. Members: {meta['members']}")
        template = simulator(cfg.game, cfg.candidate_head, cfg.ukeire).initialize(0, cfg.width, cfg.public_critic)
        def restore(name):
            return {k: _restore_array(f, f"{name}/{k}", v) for k, v in template.items()}
        if not resume:
            return cfg, restore(member), meta
        if meta["kind"] != "training":
            raise ValueError("Resume requires a training checkpoint with Adam state")
        policies = {k: restore(k) for k in meta["members"]}
        leaves, tree = jax.tree.flatten(optimizer(cfg).init(template))
        opt_state = tree.unflatten([_restore_array(f, f"adam/{i}", a) for i, a in enumerate(leaves)])
        return cfg, policies, meta["info"], opt_state
