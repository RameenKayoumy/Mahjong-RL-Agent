"""Exercise the research policy, PPO, checkpoint resume and hard-bot evaluation on CUDA."""
import argparse
import math
from pathlib import Path

import jax

from mahjong_rl.config import load_config
from mahjong_rl.training.checkpointing import read
from mahjong_rl.training.train import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    device = jax.local_devices()[0]
    if device.platform not in ("gpu", "cuda"):
        raise SystemExit(f"Expected a CUDA GPU, got {device}")

    cfg = load_config("configs/discard_league.yaml", [
        "ukeire=true", "updates=1", "rollout_length=32", "minibatch=32",
        "epochs=1", "snapshot_every=1", "eval_every=2", "eval_deals=1",
    ])
    path = train(cfg, args.run, bc="models/ukeire-teacher-bc.npz")
    train(None, None, resume=path, target_updates=2)
    _, policies, info, _ = read(path, resume=True)
    rows = info["train_log"]
    if ([r["update"] for r in rows] != [1, 2] or info["update"] != 2
            or not all(math.isfinite(r["loss"]) and math.isfinite(r["parameter_delta"])
                       and r["parameter_delta"] > 0 for r in rows)):
        raise RuntimeError("Checkpoint did not record two finite, nonzero PPO updates")
    if ("bc" not in policies or "history-1" not in policies
            or [(r["update"], r["opponent"]) for r in info["eval_log"]] != [(0, "hard"), (2, "hard")]):
        raise RuntimeError("Checkpoint is missing the clone, historical opponent or hard evaluation")
    print(f"GPU smoke passed on {device.device_kind}: two updates, resume, hard evaluation. {path}")


if __name__ == "__main__":
    main()
