"""PPO league training with atomic checkpoints at complete rollout boundaries."""
import json
import os
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from mahjong_rl.agents.controllers import BASELINES, NETWORK, RULE
from mahjong_rl.agents.neural_agent import with_public_critic, with_ukeire_weights
from mahjong_rl.evaluation.evaluate import evaluate
from mahjong_rl.logging import write_csv
from mahjong_rl.simulation import Player, simulator
from mahjong_rl.training import checkpointing as ck
from mahjong_rl.training.opponents import lineup, snapshot
from mahjong_rl.training.ppo import make_update, optimize, optimizer, trajectory


def benchmark_policy(cfg, policies, info):
    candidate = Player(NETWORK, policies["current"])
    for label in cfg.eval_opponents:
        kind = BASELINES[label]
        stats, _ = evaluate(cfg, candidate, Player(kind), cfg.eval_deals, cfg.eval_seed)
        info["eval_log"].append(dict(update=info["update"], env_steps=info["env_steps"], opponent=label, **stats))
        if kind == RULE:
            criterion = -stats["placement"] if cfg.reward == "placement" else stats["net_points"]
            if info["best_score"] is None or criterion > info["best_score"]:
                info.update(best_score=criterion, best_update=info["update"])
                policies["best"] = policies["current"]
        print(f"Evaluation {label}: net {stats['net_points']:.1f} points/game, wins {stats['win_rate']:.1%}", flush=True)


def _logs(folder, info):
    write_csv(folder / "training.csv", info["train_log"])
    write_csv(folder / "evaluation.csv", info["eval_log"])


def train(cfg, folder, *, resume=None, init=None, bc=None, target_updates=None, measure_choices=False):
    folder = Path(resume).parent if resume else Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # The OS releases this advisory lock on normal exit, interruption or process death.
    with (folder / ".train.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another trainer owns {folder}") from error
        return _train(cfg, folder, resume, init, bc, target_updates, measure_choices)


def _train(cfg, folder, resume, init, bc, target_updates, measure_choices=False):
    if resume:
        if init or bc:
            raise ValueError("Use initialization only on a fresh run")
        cfg, policies, info, opt_state = ck.read(resume, resume=True)
        folder = Path(resume).parent
        if target_updates is not None:
            cfg = replace(cfg, updates=target_updates).validate()
        rng = np.random.default_rng()
        rng.bit_generator.state = info["rng"]
        if cfg.updates < info["update"]:
            raise ValueError("Target update precedes the restored update")
    else:
        folder = Path(folder)
        if any(p.name != ".train.lock" for p in folder.iterdir()):
            raise FileExistsError(f"Run directory is occupied: {folder}. Choose a new run or use --resume.")
        cfg.validate()
        rng = np.random.default_rng(cfg.seed)
        sim = simulator(cfg.game, cfg.candidate_head, cfg.ukeire)
        initial = sim.initialize(cfg.seed, cfg.width, cfg.public_critic)
        policies = dict(current=initial, initial=initial)
        if bc and init:
            raise ValueError("Choose --bc or --init")
        if bc or init:
            source, p, meta = ck.read(bc or init)
            if (cfg.game, cfg.width, cfg.candidate_head) != (source.game, source.width, source.candidate_head):
                raise ValueError("Initialization requires matching game rules, encoder and hidden width")
            if source.ukeire and not cfg.ukeire:
                raise ValueError("A ukeire checkpoint requires ukeire=true")
            if cfg.ukeire and not source.ukeire:
                p = with_ukeire_weights(p)
            if source.public_critic and not cfg.public_critic:
                raise ValueError("This initialization requires public_critic=true")
            if cfg.public_critic and not source.public_critic:
                p = with_public_critic(p)
            policies["current"] = p
            if bc:
                if meta["kind"] != "bc":
                    raise ValueError("--bc requires a behavior-cloning checkpoint")
                policies["bc"] = p
        if cfg.kl_coef and not bc:
            raise ValueError("Nonzero kl_coef requires --bc")
        info = dict(update=0, games=0, env_steps=0, history=[], best_score=None, best_update=None,
                    rng=rng.bit_generator.state, train_log=[], eval_log=[],
                    initialization=str(bc or init or "scratch"))
        snapshot(policies, info["history"], 0, cfg.pool_size)
        opt_state = optimizer(cfg).init(policies["current"])
        folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "latest.npz"
    sim = simulator(cfg.game, cfg.candidate_head, cfg.ukeire)
    update_fn = make_update(cfg, optimizer(cfg))
    (folder / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf8")

    def persist():
        ck.save(checkpoint, cfg, policies, kind="training", info=info, opt_state=opt_state)

    if not resume:
        persist()
    print(f"Run {folder}, starting from update {info['update']}. First use compiles JAX kernels.", flush=True)
    if cfg.eval_every and info["update"] == 0 and not info["eval_log"]:
        print(f"Evaluating initialization on {cfg.eval_deals} deals per opponent, four seats per deal.", flush=True)
        benchmark_policy(cfg, policies, info)
        persist()
    _logs(folder, info)
    for u in range(info["update"] + 1, cfg.updates + 1):
        started = time.perf_counter()
        outcomes, points, rows, counts = [], [], [], Counter()
        steps = 0
        decisions = 0
        while decisions < cfg.rollout_length:
            tables = []
            for i in range(cfg.num_envs):
                seat = (info["games"] + len(outcomes) + i) % 4
                players, labels = lineup(cfg, u, rng, policies, info["history"], seat)
                seed = int(rng.integers(0, 2**32, dtype=np.uint32))
                tables.append((seed, seat, players))
                counts.update(labels)
            for ep in sim.play_many(tables, cfg.num_envs):
                row = trajectory(ep, cfg)
                outcomes.append(ep.reward(cfg.reward, cfg.score_scale))
                points.append(ep.points[ep.seat])
                steps += ep.steps
                if len(row["action"]):
                    rows.append(row)
                    decisions += len(row["action"])
        elapsed = time.perf_counter() - started
        try:
            p, opt_state, stats = optimize(rows, policies["current"], opt_state, policies.get("bc"),
                                           rng, cfg, update_fn, update_number=u, measure_choices=measure_choices)
        except FloatingPointError as error:
            with (folder / "warnings.log").open("a", encoding="utf8") as f:
                f.write(f"update {u}: {error}\n")
            raise
        policies["current"] = p
        info.update(update=u, games=info["games"] + len(outcomes), env_steps=info["env_steps"] + steps,
                    rng=rng.bit_generator.state)
        if u % cfg.snapshot_every == 0:
            snapshot(policies, info["history"], u, cfg.pool_size)
        save_now = u % cfg.checkpoint_every == 0 or u == cfg.updates
        row = dict(update=u, env_steps=info["env_steps"], games=info["games"], batch_games=len(outcomes),
                   reward=float(np.mean(outcomes)), net_points=float(np.mean(points)),
                   checkpoint=checkpoint.name if save_now else "",
                   env_steps_per_second=steps / elapsed, update_seconds=time.perf_counter() - started,
                   opponents=json.dumps(counts, sort_keys=True), **stats)
        info["train_log"].append(row)
        if cfg.eval_every and u % cfg.eval_every == 0:
            benchmark_policy(cfg, policies, info)
        if save_now:
            persist()
        _logs(folder, info)
        teacher = f" | teacher KL {stats['bc_kl']:.4f} (weight {stats['kl_weight']:.5f})" if cfg.kl_coef else ""
        print(f"Update {u}/{cfg.updates} | games {info['games']} | table steps {info['env_steps']} | "
              f"decisions {decisions} | reward {row['reward']:.3f} | loss {stats['loss']:.4f} | "
              f"parameter delta {stats['parameter_delta']:.5f}{teacher} | {steps/elapsed:.1f} steps/s", flush=True)
    return checkpoint
