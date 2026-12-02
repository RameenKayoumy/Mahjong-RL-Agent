"""Change only GAE lambda and compare the final policies at matched training budgets."""
from dataclasses import replace
from pathlib import Path

from mahjong_rl.evaluation.metrics import paired_points
from mahjong_rl.logging import write_csv
from mahjong_rl.training.checkpointing import read
from mahjong_rl.training.train import train
from scripts.evaluate_ppo_confirmation import matched_panels, mean_panel
from scripts.run_ppo_replication import checkpoint_status


def load_matched_controls(models, updates):
    bc = models / "ukeire-teacher-bc.npz"
    cfg, clone, meta = read(bc)
    if meta["kind"] != "bc" or not cfg.ukeire:
        raise ValueError("Expected the ukeire teacher clone")
    policies = {"clone": (bc, clone)}
    controls = {}
    for seed in (43, 44):
        path = models / f"ukeire-teacher-ppo-seed{seed}/latest.npz"
        arm, params, _ = read(path)
        if (arm.seed != seed or arm.updates != updates or arm.gae_lambda != .95 or arm.gamma != 1 or arm.public_critic
                or arm.reward != "score" or arm.game != cfg.game or arm.game.round_mode != "single"
                or checkpoint_status(path, arm, clone) != updates):
            raise ValueError(f"Expected the matched completed lambda=0.95 control at {path}")
        controls[seed] = arm
        policies[f"control_{seed}"] = (path, params)
    if replace(controls[43], seed=44) != controls[44]:
        raise ValueError("The two control recipes differ beyond seed")
    return cfg, policies, controls


def fit_matched_arm(folder, arm, bc, expected_reference):
    path = folder / "latest.npz"
    if path.exists():
        at = checkpoint_status(path, arm, expected_reference)
        if at > arm.updates:
            raise ValueError(f"Checkpoint passed the fixed endpoint in {path}")
        if at < arm.updates:
            train(arm, folder, resume=path, measure_choices=True)
    else:
        train(arm, folder, bc=bc, measure_choices=True)
    if checkpoint_status(path, arm, expected_reference) != arm.updates:
        raise ValueError(f"Wrong endpoint in {path}")
    return path, read(path)[1]


def score_comparison(panels, label, output):
    pairs = []
    for seed in (43, 44):
        name = f"{label}_{seed}"
        for ref in (f"control_{seed}", "clone"):
            pairs.append(dict(policy=name, reference=ref, **paired_points(panels[name], panels[ref])))
    variant = mean_panel(panels[f"{label}_43"], panels[f"{label}_44"])
    baseline = mean_panel(panels["control_43"], panels["control_44"])
    primary = paired_points(variant, baseline)
    pairs.append(dict(policy=f"{label}_mean", reference="control_mean", **primary))
    pairs.append(dict(policy=f"{label}_mean", reference="clone", **paired_points(variant, panels["clone"])))
    write_csv(output / "paired.csv", pairs)
    return primary


def run(models, output, updates=460, first_deal=23000000, deals=4096, block=64):
    cfg, policies, controls = load_matched_controls(models, updates)
    bc, clone = policies["clone"]
    for seed, control in controls.items():
        policies[f"lambda1_{seed}"] = fit_matched_arm(
            models / f"ukeire-ppo-lambda1-seed{seed}", replace(control, gae_lambda=1.), bc, clone)
    panels = matched_panels(cfg, policies, output, first_deal, deals, block)
    primary = score_comparison(panels, "lambda1", output)
    print(f"Lambda=1 minus lambda=0.95: {primary}", flush=True)


if __name__ == "__main__":
    run(Path("models"), Path("results/ukeire-ppo-lambda"))
