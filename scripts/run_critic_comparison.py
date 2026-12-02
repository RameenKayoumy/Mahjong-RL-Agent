"""Train the two public-critic PPO arms and compare frozen endpoints against hard."""
import argparse
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np

from mahjong_rl.agents.neural_agent import distribution, encode, forward, with_public_critic
from mahjong_rl.logging import write_csv
from mahjong_rl.simulation import simulator
from mahjong_rl.training.checkpointing import read
from scripts.evaluate_ppo_confirmation import matched_panels
from scripts.run_lambda_comparison import fit_matched_arm, load_matched_controls, score_comparison


def check_initialization(cfg, clone, enriched):
    """Compare both heads on real opening decisions outside the evaluation panel."""
    if np.any(np.asarray(enriched["public_value_w"]) != 0):
        raise ValueError("Expected zero initial public value weights")
    sim = simulator(cfg.game, True, True)
    for seed in (103, 104):
        state = sim.init(jax.random.PRNGKey(seed))
        mask = state.legal_action_mask
        x = encode(sim.env.observe(state), True, True)
        logits, value = forward(clone, x, mask)
        new_logits, new_value = forward(enriched, x, mask)
        for before, after in ((value, new_value), (distribution(logits, mask), distribution(new_logits, mask))):
            if not np.isfinite(before).all() or not np.array_equal(before, after):
                raise ValueError(f"Critic extension changed or invalidated the starting model on deal {seed}")


def training_budget(path, label):
    _, _, meta = read(path)
    info = meta["info"]
    return dict(policy=label, updates=info["update"], hands=info["games"], table_actions=info["env_steps"],
                learner_decisions=sum(r["decisions"] for r in info["train_log"]),
                learner_choices=sum(r["choice_count"] for r in info["train_log"]))


def run(models, output, *, check_only=False, updates=460, first_deal=25_000_000, deals=4096, block=64):
    cfg, policies, controls = load_matched_controls(models, updates)
    bc, clone = policies["clone"]
    league = [{"start": 1, "weights": {"hard": .5, "recent": .25, "older": .25}}]
    control = controls[43]
    if (cfg.public_critic or cfg.game.env_id != "no_red_4p" or cfg.score_scale != control.score_scale
            or cfg.reward != control.reward or cfg.gamma != control.gamma or cfg.width != control.width
            or not control.ukeire or control.curriculum != league or control.kl_coef != .05
            or control.kl_decay is not None or control.eval_opponents != ["hard"]):
        raise ValueError("Expected the original ukeire clone and fixed-penalty hard/history league controls")
    reference = with_public_critic(clone)
    check_initialization(cfg, clone, reference)
    print(f"Validated the frozen clone, both update-{updates} controls and identical starting predictions.",
          flush=True)
    if check_only:
        return

    for seed, control in controls.items():
        policies[f"public_critic_{seed}"] = fit_matched_arm(
            models / f"ukeire-ppo-public-critic-seed{seed}", replace(control, public_critic=True), bc, reference)
    budgets = [training_budget(path, name) for name, (path, _) in policies.items() if name != "clone"]
    write_csv(output / "training_budget.csv", budgets)
    print(f"Evaluating five frozen policies on {deals} matched deals in four seats against hard.", flush=True)
    panels = matched_panels(cfg, policies, output, first_deal, deals, block, score_critics=True)
    primary = score_comparison(panels, "public_critic", output)
    print(f"Public critic minus original PPO, points per hand: {primary}\nResults in {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Verify controls and initialization, then exit")
    run(Path("models"), Path("results/ukeire-ppo-public-critic"), check_only=parser.parse_args().check_only)
