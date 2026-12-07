"""Stages A-C of the BC improvement study. Resumable: every step skips work whose output exists.

A  Distill PPO update 10,300 into a fresh clone on the 6,800 teacher games (soft labels, team recipe).
   Choose the epoch by game score on a selection panel.
B  DAgger: the selected A clone plays three hard bots; update 10,300 labels the positions it reaches.
   Refit on teacher positions + student positions. Choose the epoch the same way.
C  Head-to-head A vs B on another panel, refit the winning recipe with a second seed, choose its epoch.
Final  Every candidate plus the team clone, the scripted teacher and update 10,300 on 1,024 fresh deals.

Run from the DECREASING_KL_EXP folder:  ..\\.venv\\Scripts\\python.exe -u -m scripts.run_bc_distill_pipeline
"""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

PY = sys.executable
OUT = Path("results/bc-distill")
PPO = "../models/ukeire-teacher-ppo-seed43-update10300.npz"
TEAM = "models/ukeire-teacher-bc-from-u460.npz"
TEACHER_DATA = "data/ukeire-teacher-6800.npz"
EPOCHS = [2, 4, 6, 8, 10, 12]
FIT = ["--config", "configs/discard_bc.yaml", "--set", "ukeire=true", "--save-epochs"]
# Disjoint opening-seed ranges; none overlaps an earlier experiment.
SELECT_A, SELECT_B, SELECT_C, HEAD_TO_HEAD, FINAL = 37_000_000, 37_100_000, 37_200_000, 37_300_000, 36_000_000


def run(*args, log):
    print(f"\n$ {' '.join(map(str, args))}", flush=True)
    with open(OUT / log, "a", encoding="utf8") as f:
        subprocess.run([PY, "-u", "-m", *map(str, args)], check=True, stdout=f, stderr=subprocess.STDOUT)


def scores(folder):
    with open(Path(folder) / "summary.csv", encoding="utf8") as f:
        return {r["arm"]: float(r["net_points"]) for r in csv.DictReader(f)}


def fit(name, data, seed=57):
    model = Path(f"models/{name}.npz")
    if not model.exists():
        run("scripts.train_bc", *FIT, "--set", f"seed={seed}", "--data", data, "--output", model, log=f"fit-{name}.log")
    return model


def select(name, panel, deals=256):
    """Pick the epoch with the highest net points on its own selection panel."""
    folder = OUT / f"select-{name}"
    arms = [f"e{e:02d}=models/{name}.epoch{e:02d}.npz" for e in EPOCHS]
    if not (folder / "summary.csv").exists():
        run("scripts.evaluate_bc_variants", "--deals", deals, "--seed", panel, "--output", folder, *arms,
            log=f"select-{name}.log")
    s = scores(folder)
    best = max(s, key=s.get)
    choice = dict(name=name, panel=panel, deals=deals, scores=s, chosen=best,
                  checkpoint=f"models/{name}.epoch{best[1:]}.npz")
    (OUT / f"selection-{name}.json").write_text(json.dumps(choice, indent=2))
    print(f"{name}: epoch scores {s} -> chose {best}", flush=True)
    return choice["checkpoint"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(Path("../models/.jax-test-cache").resolve()))

    # Stage A
    labeled_a = "data/distill-u10300-teacher-states.npz"
    if not Path(labeled_a).exists():
        run("scripts.distill_data", "label", "--policy", PPO, "--output", labeled_a, TEACHER_DATA, log="label-A.log")
    fit("distillA", labeled_a)
    a = select("distillA", SELECT_A)

    # Stage B
    student = "data/student-states-distillA.npz"
    if not Path(student).exists():
        run("scripts.distill_data", "collect", "--student", a, "--games", 12800, "--seed", 50_000_000,
            "--output", student, log="collect-B.log")
    labeled_b = "data/distill-u10300-aggregate.npz"
    if not Path(labeled_b).exists():
        run("scripts.distill_data", "label", "--policy", PPO, "--output", labeled_b, TEACHER_DATA, student,
            log="label-B.log")
    fit("distillB", labeled_b)
    b = select("distillB", SELECT_B)

    # Stage C
    h2h = OUT / "head-to-head"
    if not (h2h / "summary.csv").exists():
        run("scripts.evaluate_bc_variants", "--deals", 512, "--seed", HEAD_TO_HEAD, "--output", h2h,
            f"A={a}", f"B={b}", log="head-to-head.log")
    s = scores(h2h)
    winner, data = ("distillB", labeled_b) if s["B"] > s["A"] else ("distillA", labeled_a)
    print(f"Head-to-head {s} -> refit {winner} recipe with seed 58", flush=True)
    fit(f"{winner}-seed58", data, seed=58)
    c = select(f"{winner}-seed58", SELECT_C)

    # Final matched comparison on untouched deals
    run("scripts.evaluate_bc_variants", "--deals", 1024, "--seed", FINAL, "--output", OUT / "final",
        f"team_clone={TEAM}", "teacher=hard_ukeire", f"ppo_u10300={PPO}",
        f"A_distill={a}", f"B_dagger={b}", f"C_{winner}_seed58={c}", log="final.log")
    print("\n".join((OUT / "final.log").read_text(encoding="utf8").splitlines()[-12:]))
    print("Done. See results/bc-distill/final/summary.csv and paired.csv", flush=True)


if __name__ == "__main__":
    main()
