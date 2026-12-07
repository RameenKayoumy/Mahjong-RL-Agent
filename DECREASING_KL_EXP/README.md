# DECREASING_KL_EXP: distilled clone + decaying KL penalty

A self-contained line of experiments, kept apart from the team's code so the original scripts, configs and results in the repository root are unchanged. Results and their intervals are in [EXPERIMENTS.md](EXPERIMENTS.md).

**Short version.** Distilling the team's PPO update 10,300 into a fresh clone, then running PPO from that clone with a decaying clone penalty (seed 6527), reached +229.6 points per hand over the team's seed-43 update 10,300 by update 2,827 (95% interval +46.9 to +408.1, 512 fresh openings).

## Current checkpoint · December 7, 2026

**`models/distill-ppo-seed6527-update2827.npz`** (SHA-256 `2b8b369c19e3fa8e8ae22296bfcb42852b0dfe34f01ddd251f70ca74cb188eb7`). Seed 6527 at PPO update 2,827, 97,588 training hands. It is a full training checkpoint: policy, optimizer state, training RNG, the 12-snapshot opponent pool and the frozen distilled clone used for the KL penalty. On 512 fresh openings (62,827,000–62,827,511, 2,048 hands per policy, three hard bots) it scored **+518.6 points per hand**: +229.6 over the team's seed-43 update 10,300 (95% interval +46.9 to +408.1), +152.0 over seed-43 update 11,300 (−17.8 to +312.5) and +244.5 over this run's update 460 (+65.3 to +423.4). [Results](results/u2827-eval/paired.csv)

Keep this file frozen and train from a working copy. Run everything from inside `DECREASING_KL_EXP`.

**Train on your machine (continue the run):**

```powershell
cd DECREASING_KL_EXP
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_COMPILATION_CACHE_DIR = Join-Path $PWD '../models/.jax-test-cache'
$py = '..\.venv\Scripts\python.exe'
if ((Get-FileHash -Algorithm SHA256 models/distill-ppo-seed6527-update2827.npz).Hash.ToLower() -ne '2b8b369c19e3fa8e8ae22296bfcb42852b0dfe34f01ddd251f70ca74cb188eb7') { throw 'Unexpected checkpoint file' }
New-Item -ItemType Directory -Force models/distill-ppo-seed6527 | Out-Null
if (-not (Test-Path models/distill-ppo-seed6527/latest.npz)) {
    Copy-Item models/distill-ppo-seed6527-update2827.npz models/distill-ppo-seed6527/latest.npz
}
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_distill_ppo_seed6527.ps1
```

The launcher resumes from `models/distill-ppo-seed6527/latest.npz`, saves after every update, and at update 11,300 freezes the endpoint and runs the planned 4,096-opening evaluation. Rerun the last line after any interruption. Like the team's downtime run, **take turns**: two people resuming the same file independently produce two different runs that cannot be merged. Hand off by sending the working `latest.npz`, its update (`& $py -m scripts.inspect_checkpoint models/distill-ppo-seed6527/latest.npz`) and its SHA-256.

**Evaluate it (no training needed):**

```powershell
& $py -u -m scripts.evaluate_agents models/distill-ppo-seed6527-update2827.npz `
    --compare models/distill-ppo-seed6527-update0460.npz ../models/ukeire-teacher-ppo-seed43-update10300.npz ../models/ukeire-teacher-ppo-seed43-update11300.npz hard `
    --against hard --deals 512 --seed <unused opening seed> --workers 4 --output results/<new folder>
```

The December 7 evaluation above used `--seed 62827000 --output results/u2827-eval`; choose a different seed and folder when you repeat it.

Each opening is played from all four seats against three hard bots (512 openings = 2,048 hands per policy, about 30–60 minutes on a laptop CPU). `results/u2827-eval/paired.csv` gives the paired difference to each reference with a 95% interval. Pick an opening range no earlier test used (see **Choosing opening seeds** below) and record it.

## How this folder relates to the main repository

- It has its **own copy of the `mahjong_rl` package**, so these experiments never change the team's code. Run every command below **from inside `DECREASING_KL_EXP`**; `python -m scripts.…` then loads this folder's code, not the root package.
- It reuses the root **virtual environment** (`..\.venv`) and the root **JAX compile cache** (`../models/.jax-test-cache`).
- It reads the team's **bundled checkpoints** from `../models/` (seed-43 updates 460, 10,300 and 11,300) without modifying them.
- Checkpoints produced here contain a `bc_schedule` setting, so they load only with this folder's `mahjong_rl`, not the root one.

### Changes to `mahjong_rl` compared with the root package

| File | Change | Default behavior |
|---|---|---|
| `mahjong_rl/agents/neural_agent.py` | `greedy()`: play the most probable legal move (evaluation only) | unchanged; sampling is still used everywhere else |
| `mahjong_rl/config.py` | `bc_schedule: constant \| cosine` for behavior cloning | `constant` (original) |
| `mahjong_rl/training/behavior_cloning.py` | Soft-label distillation when a dataset has `target_probs`; cosine LR option; `save_epochs` writes a checkpoint after every epoch | hard labels, no extra files |
| `mahjong_rl/logging.py` | CSV writes retry, then skip one write, if Windows reports the file locked (a monitor or Excel holding it open), instead of crashing training | same output |
| `scripts/train_bc.py` | `--save-epochs` flag | off |

### Files in this folder

| Path | What it is |
|---|---|
| `configs/distill_ppo_kl_decay_seed6527.yaml` | PPO recipe for seed 6527 (seed-43 settings + seed 6527 + KL decay 0.05 → 0.005 over updates 20–200) |
| `configs/ukeire_large_batch.yaml` | Paused large-batch PPO comparison (2,048 decisions per update) |
| `configs/discard_bc.yaml`, `configs/discard_league.yaml` | Copies of the team presets used by the scripts here |
| `scripts/run_distill_ppo_seed6527.ps1` | Trains seed 6527 to the 460 and 11,300 milestones, freezes each, and runs the 4,096-opening evaluation |
| `scripts/evaluate_progress.py` | Larger-sample check of a running PPO run (default 512 openings = 2,048 hands per policy) |
| `scripts/run_bc_distill_pipeline.py` | Stages A–C of the distillation study and the final 6-way comparison |
| `scripts/distill_data.py` | `label`: soft-label positions with a policy. `collect`: record positions a student reaches against hard bots |
| `scripts/evaluate_bc_variants.py` | Compare clones (sampled or greedy) and scripted bots on one matched panel |
| `scripts/run_bc_experiment.sh` | The 4×-data / width-128 / greedy behavior-cloning comparison |
| `scripts/train_ppo.py`, `train_bc.py`, `collect_data.py`, `evaluate_agents.py`, `inspect_checkpoint.py` | Copies of the team scripts, bound to this folder's package |
| `models/`, `data/`, `results/` | Outputs of these experiments (see **What gets pushed** below) |

## Setup

From the repository root, the existing environment is enough:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt   # once, if .venv is new
cd DECREASING_KL_EXP
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_COMPILATION_CACHE_DIR = Join-Path $PWD '../models/.jax-test-cache'
$py = '..\.venv\Scripts\python.exe'
```

The commands below assume this PowerShell session (inside `DECREASING_KL_EXP`, with `$py` set).

## 1. Continue the seed-6527 PPO run

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_distill_ppo_seed6527.ps1
```

- Resumes from `models/distill-ppo-seed6527/latest.npz`. Training saves after every update; rerun the same command after any interruption.
- At update **11,300** it freezes `models/distill-ppo-seed6527-update11300.npz`, then evaluates it against seed-43 update 11,300, its own update 460 and a hard bot on openings 39,000,000–39,004,095 (4,096 openings × 4 seats). Results go to `results/distill-ppo-seed6527-u11300-hard/`.
- `-Target 460` stops at the first milestone; `-EvaluateOnly` re-runs an evaluation without training.
- Roughly 5 seconds per update on a laptop CPU. Close heavy apps (browsers, Discord) to keep it near full speed.

Watch progress (the built-in check uses only 32 openings, so expect large swings):

```powershell
Import-Csv models/distill-ppo-seed6527/evaluation.csv | Select-Object -Last 5 | Format-Table update,net_points,win_rate,deal_in_rate
```

## 2. Larger-sample progress check (any time, without stopping training)

```powershell
& $py -u -m scripts.evaluate_progress models/distill-ppo-seed6527 --deals 512 `
    --compare models/distill-ppo-seed6527-update0460.npz ../models/ukeire-teacher-ppo-seed43-update10300.npz
```

Freezes the current checkpoint as `models/distill-ppo-seed6527-update<N>.npz`, plays it and each reference against three hard bots on 512 fresh openings from all four seats (2,048 hands per policy), and writes `results/distill-ppo-seed6527-progress-u<N>/` with `summary.csv`, `paired.csv` and `games.csv`. Each update gets its own openings (60,000,000 + 1,000 × update), so checks never reuse deals. Paired intervals are about ±145 points per hand at 512 openings.

## 3. Rebuild the distilled clone (stages A–C)

The demonstrations are not pushed (about 260 MB). Recreate them first; collection is deterministic, so the first 1,700 games reproduce the team's dataset exactly.

```powershell
& $py -m scripts.collect_data --config configs/discard_bc.yaml --set ukeire=true --teacher hard_ukeire --games 6800 --output data/ukeire-teacher-6800.npz
& $py -u -m scripts.run_bc_distill_pipeline
```

The pipeline labels the positions with `../models/ukeire-teacher-ppo-seed43-update10300.npz`, fits and selects clones A, B and C, and writes the final comparison to `results/bc-distill/final/`. Every step skips work whose output already exists, so it resumes after an interruption. It needs several GB of free memory; avoid running PPO training at the same time.

Individual steps, if you want them separately:

```powershell
# Label stored positions with a policy's full move distribution
& $py -m scripts.distill_data label --policy ../models/ukeire-teacher-ppo-seed43-update10300.npz --output data/distill-u10300-teacher-states.npz data/ukeire-teacher-6800.npz
# Fit a clone to the soft labels, saving every epoch
& $py -m scripts.train_bc --config configs/discard_bc.yaml --set ukeire=true --save-epochs --data data/distill-u10300-teacher-states.npz --output models/distillA.npz
# Record positions a student reaches against hard bots (DAgger)
& $py -m scripts.distill_data collect --student models/distillA.epoch12.npz --games 12800 --seed 50000000 --output data/student-states-distillA.npz
```

## 4. Compare clones or bots on one matched panel

```powershell
& $py -u -m scripts.evaluate_bc_variants --deals 1024 --seed <unused opening seed> --output results/<name> `
    team_clone=models/ukeire-teacher-bc-from-u460.npz `
    distilled=models/distillA.epoch12.npz `
    distilled_greedy=models/distillA.epoch12.npz:greedy `
    teacher=hard_ukeire
```

The first arm is the reference for paired differences. `:greedy` plays the top move instead of sampling. Results are saved in 64-opening blocks and reused on rerun.

## 5. Other experiments here

```bash
# 4x scripted-teacher data, width 128 + cosine LR, and greedy play (bash, from DECREASING_KL_EXP)
bash scripts/run_bc_experiment.sh
```

```powershell
# Resume the paused large-batch PPO comparison (stopped at update 69 of 115)
& $py -u -m scripts.train_ppo --resume models/ukeire-large-batch-seed43/latest.npz --updates 115
```

## Choosing opening seeds

Every comparison needs openings no earlier test used. Ranges used so far: team 18,000,000–33,004,095; this folder 34,000,000–40,101,023 and 60,000,000+ (progress checks). Training data used game seeds 57–6,856 and 50,000,000–50,012,799.

## What gets pushed

`DECREASING_KL_EXP/.gitignore` keeps the push small:

- **Pushed:** code, configs, docs, the distilled clone `models/distillA.epoch12.npz`, the team clone copy `models/ukeire-teacher-bc-from-u460.npz`, frozen seed-6527 milestones `models/distill-ppo-seed6527-update*.npz` (about 6 MB each), the run's `training.csv`/`evaluation.csv`/`config.json`, and every `summary.csv`/`paired.csv`.
- **Not pushed:** `data/` (regenerate with step 3), other epoch checkpoints, the rolling `latest.npz`, per-hand `games.csv` files and evaluation caches.
