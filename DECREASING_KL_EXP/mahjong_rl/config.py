"""Experiment settings shared by the command-line workflows."""
from dataclasses import asdict, dataclass, field
from pathlib import Path
import math

import mahjax
import yaml
from mahjong_rl.agents.controllers import BASELINES


@dataclass(frozen=True)
class Game:
    env_id: str = "no_red_4p"
    round_mode: str = "single"

    def __post_init__(self):
        if self.env_id not in ("no_red_4p", "red_4p") or self.round_mode not in ("single", "east", "half"):
            raise ValueError(f"Unsupported four-player rules: {self}")

    def make(self):
        # Confirm exposes the settled hand before MahJax deals the next wall.
        return mahjax.make(self.env_id, round_mode=self.round_mode, observe_type="dict",
                           order_points=[0] * 4, round_end="confirm")


@dataclass(frozen=True)
class KLDecay:
    """Linear decay of the fixed-clone penalty between two absolute PPO updates."""
    start: int
    end: int
    final: float

    def validate(self, initial):
        if type(self.start) is not int or type(self.end) is not int or not 0 <= self.start < self.end:
            raise ValueError("kl_decay requires integer updates 0 <= start < end")
        if not math.isfinite(self.final) or not 0 <= self.final < initial:
            raise ValueError("kl_decay.final must be nonnegative and below the initial kl_coef")

    def weight(self, initial, update):
        if update <= self.start:
            return initial
        if update >= self.end:
            return self.final
        fraction = (update - self.start) / (self.end - self.start)
        return initial + fraction * (self.final - initial)


@dataclass(frozen=True)
class Config:
    seed: int = 42
    game: Game = field(default_factory=Game)
    width: int = 64
    updates: int = 100
    num_envs: int = 2
    rollout_length: int = 128
    minibatch: int = 64
    epochs: int = 3
    learning_rate: float = 0.0003
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    kl_coef: float = 0.0
    max_grad_norm: float = 0.5
    reward: str = "score"
    score_scale: float = 10000.0
    snapshot_every: int = 5
    pool_size: int = 4
    checkpoint_every: int = 1
    eval_every: int = 10
    eval_deals: int = 2
    eval_seed: int = 1000000
    eval_opponents: list[str] = field(default_factory=lambda: ["hard"])
    curriculum: list = field(default_factory=lambda: [
        {"start": 1, "weights": {"random": 0.15, "rule": 0.45, "current": 0.2, "recent": 0.1, "older": 0.1}}])
    candidate_head: bool = False
    kl_decay: KLDecay | None = None
    ukeire: bool = False
    public_critic: bool = False
    # Behavior cloning only: "constant" (original) or "cosine" decay to 5% of learning_rate over all epochs.
    bc_schedule: str = "constant"

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        data["game"] = Game(**data.get("game", {}))
        if data.get("kl_decay") is not None:
            data["kl_decay"] = KLDecay(**data["kl_decay"])
        return cls(**data).validate()

    def validate(self):
        if type(self.candidate_head) is not bool:
            raise ValueError("candidate_head must be true or false")
        if type(self.ukeire) is not bool or (self.ukeire and not self.candidate_head):
            raise ValueError("ukeire must be boolean and requires candidate_head when enabled")
        if type(self.public_critic) is not bool or (self.public_critic and not self.ukeire):
            raise ValueError("public_critic must be boolean and requires ukeire when enabled")
        for name in ("width", "updates", "num_envs", "rollout_length", "minibatch", "epochs",
                     "snapshot_every", "pool_size", "checkpoint_every", "eval_deals"):
            v = getattr(self, name)
            if type(v) is not int or v < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.eval_every < 0 or self.seed < 0 or self.eval_seed < 0:
            raise ValueError("Invalid evaluation frequency or negative seed")
        if not (0 <= self.gamma <= 1 and 0 <= self.gae_lambda <= 1 and 0 < self.clip < 1):
            raise ValueError("Invalid discount, GAE lambda or PPO clip")
        for name in ("learning_rate", "max_grad_norm", "score_scale", "entropy_coef", "value_coef", "kl_coef"):
            v = getattr(self, name)
            if not math.isfinite(v) or v < 0 or (name in ("learning_rate","max_grad_norm","score_scale") and v == 0):
                raise ValueError(f"Invalid {name}")
        if self.kl_decay:
            self.kl_decay.validate(self.kl_coef)
        if self.bc_schedule not in ("constant", "cosine"):
            raise ValueError("bc_schedule must be constant or cosine")
        if self.reward not in ("score", "placement") or (self.reward == "placement" and self.game.round_mode == "single"):
            raise ValueError("Choose score for a single hand, or score/placement for matches")
        if not self.eval_opponents or any(name not in BASELINES for name in self.eval_opponents):
            raise ValueError(f"eval_opponents must contain fixed opponents from {list(BASELINES)}")
        if len({BASELINES[name] for name in self.eval_opponents}) != len(self.eval_opponents):
            raise ValueError("Duplicate evaluation opponent (hard and rule are the same controller)")
        starts = []
        for stage in self.curriculum:
            w = stage["weights"]
            if set(w) - BASELINES.keys() - {"current", "recent", "older"} or not w:
                raise ValueError(f"Unknown or empty opponent mixture: {w}")
            if any(not math.isfinite(v) or v < 0 for v in w.values()) or sum(w.values()) <= 0:
                raise ValueError(f"Invalid weights: {w}")
            starts.append(stage["start"])
        if not starts or starts[0] != 1 or starts != sorted(set(starts)):
            raise ValueError("Curriculum starts must increase, beginning at update 1")
        return self


def load_config(path=None, overrides=()):
    data = asdict(Config())
    if path:
        data.update(yaml.safe_load(Path(path).read_text(encoding="utf8")) or {})
    for item in overrides:
        name, sep, value = item.partition("=")
        if not sep or name not in data:
            raise ValueError(f"Expected a setting=value override, got {item}")
        data[name] = yaml.safe_load(value)
    return Config.from_dict(data)
