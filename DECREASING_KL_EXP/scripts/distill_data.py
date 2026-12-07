"""Build distillation datasets for behavior cloning.

label   : relabel one or more demonstration archives with a policy's full move distribution.
          Writes target_probs (soft labels), sets action to the policy's top move, keeps teacher_action.
collect : record the positions a student reaches while playing three hard bots (DAgger states).
          Only the student's own decisions are kept. Label them afterwards with `label`.

Examples:
  python -m scripts.distill_data label --policy ../models/ukeire-teacher-ppo-seed43-update10300.npz \
      --output data/distill-u10300.npz data/ukeire-teacher-6800.npz
  python -m scripts.distill_data collect --student models/distill.npz --games 12800 --seed 50000000 \
      --output data/student-states.npz
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import jax
import numpy as np

from mahjong_rl.agents.controllers import NETWORK, RULE
from mahjong_rl.agents.neural_agent import distribution, forward
from mahjong_rl.simulation import Player, simulator
from mahjong_rl.training import checkpointing as ck


def feature_keys(cfg):
    return list(simulator(cfg.game, cfg.candidate_head, cfg.ukeire).features)


def label(policy_path, inputs, output, batch=4096):
    if Path(output).exists():
        raise FileExistsError(output)
    cfg, params, _ = ck.read(policy_path)
    keys = feature_keys(cfg)
    parts, metas = [], []
    for path in inputs:
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["manifest"]))
            ck.validate(meta, cfg)  # same rules and encoder as the labeling policy
            parts.append({k: f[k] for k in [*keys, "mask", "action", "game_id"]})
            metas.append(meta)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if len(np.unique(data["game_id"])) != sum(len(np.unique(p["game_id"])) for p in parts):
        raise ValueError("Input archives share game IDs")
    probs = jax.jit(lambda p, x, m: jax.numpy.exp(distribution(forward(p, x, m)[0], m)))
    out = []
    for i in range(0, len(data["action"]), batch):
        x = {k: data[k][i:i + batch] for k in keys}
        out.append(np.asarray(probs(params, x, data["mask"][i:i + batch]), np.float32))
    target = np.concatenate(out)
    target = np.where(data["mask"], target, 0)
    target /= target.sum(1, keepdims=True)
    data["teacher_action"] = data["action"]
    data["action"] = target.argmax(1).astype(data["action"].dtype)
    data["target_probs"] = target.astype(np.float16)
    agree = float((data["action"] == data["teacher_action"]).mean())
    meta = dict(metas[0], games=int(len(np.unique(data["game_id"]))), teacher=str(policy_path),
                sources=[dict(path=str(p), games=m.get("games"), teacher=m.get("teacher")) for p, m in zip(inputs, metas)])
    ck.write_archive(output, meta, data)
    print(f"Labeled {len(target)} decisions from {meta['games']} games with {policy_path}. "
          f"Policy top move equals recorded move on {agree:.2%}.", flush=True)


def collect(student_path, games, seed, output, workers=4):
    if Path(output).exists():
        raise FileExistsError(output)
    cfg, params, _ = ck.read(student_path)
    sim = simulator(cfg.game, cfg.candidate_head, cfg.ukeire)
    student, hard = Player(NETWORK, params), Player(RULE)
    buffers = []
    for start in range(0, games, workers):
        tables = []
        for i in range(start, min(start + workers, games)):
            seat = i % 4
            players = [hard] * 4
            players[seat] = student
            tables.append((seed + i, seat, players))
        for ep in sim.play_many(tables, workers, demonstrations=True):
            t = ep.trace
            keep = ~t["forced"] & (t["actor"] == ep.seat)
            buffers.append(dict(**{k: v[keep] for k, v in t["x"].items()}, mask=t["mask"][keep],
                                action=t["action"][keep], game_id=np.full(keep.sum(), ep.seed, np.int64)))
        if (start // workers) % 500 == 0:
            print(f"{start + len(tables)}/{games} student games", flush=True)
    data = jax.tree.map(lambda *xs: np.concatenate(xs), *buffers)
    meta = dict(ck.specification(cfg), kind="demonstrations", config=asdict(cfg),
                games=games, teacher=f"student:{student_path}", opponents="hard")
    ck.write_archive(output, meta, data)
    print(f"Wrote {len(data['action'])} student decisions from {games} games to {output}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("label")
    a.add_argument("inputs", nargs="+")
    a.add_argument("--policy", required=True)
    a.add_argument("--output", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--student", required=True)
    c.add_argument("--games", type=int, required=True)
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--output", required=True)
    args = p.parse_args()
    if args.command == "label":
        label(args.policy, args.inputs, args.output)
    else:
        collect(args.student, args.games, args.seed, args.output, args.workers)


if __name__ == "__main__":
    main()
