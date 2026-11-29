# Mahjong RL Agent

Four-player Japanese Riichi Mahjong reinforcement learning for CMPSC 291K at UC Santa Barbara. Train a masked actor-critic with PPO against random players, scripted opponents, current-policy copies and a bounded pool of historical policies. Behavior cloning is optional. Training, checkpointing and evaluation run headlessly on Windows CPU or on one Linux NVIDIA GPU.

## Windows quick start

The [ukeire experiment](docs/TRAINING_GUIDE.md#train-the-ukeire-experiment) tests whether counting improving draws helps the policy beat three hard bots. The guide includes the Windows training, resume and matched evaluation commands.

Both teacher-penalty runs reached update 460. The scheduled policy gained an estimated 32 points per hand over the fixed-penalty control on 512 reserved deals, with a paired 95% interval of −102 to +163. [Experiment record](docs/EXPERIMENTS.md#teacher-penalty-comparison-at-update-460) · [Reproduction commands](docs/TRAINING_GUIDE.md#continue-the-teacher-penalty-experiment)

The discard-focused league reached 10,000 PPO updates. See the [experiment record](docs/EXPERIMENTS.md), [CPU training guide](docs/TRAINING_GUIDE.md), and [GPU guide](docs/CLUSTER.md). To start a separate 20-update session on this machine using the saved clone:

```powershell
.\.venv\Scripts\python.exe -m scripts.train_ppo --config configs/discard_league.yaml --bc models/discard-bc.npz --updates 20 --run models/guide-cpu-league
```

Use a fresh run directory. For a new checkout, the training guide includes the demonstration, cloning, PPO and evaluation commands. [Discard-focused experiment](docs/TRAINING_GUIDE.md#discard-focused-experiment)

From the repository root, activate the existing Python 3.14 environment. For a fresh checkout, create it first with `py -3.14 -m venv .venv`.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/test_environment.py
python -m scripts.train_ppo --config configs/ppo.yaml --run models/scratch
```

The reference run uses MahJax 0.3.3, `no_red_4p`, single hands, 64-wide hidden layers and two concurrent CPU games. It rotates the learning seat, saves after every update and evaluates periodically. First use compiles JAX kernels. For a two-update check, use `--config configs/smoke.yaml --run models/first-smoke` instead.

To train specifically against scripted opponents, run `python -m scripts.train_ppo --config configs/heuristic_curriculum.yaml --run models/bot-curriculum`. This preset evaluates easy, medium and hard bots separately. Hard uses the original MahJax rule-based opponent. [Bot strategies and evaluation commands](docs/TRAINING_GUIDE.md#train-to-beat-scripted-opponents)

```powershell
python -m scripts.train_ppo --resume models/scratch/latest.npz --updates 200
python -m scripts.evaluate_agents models/scratch/latest.npz --against random rule --deals 8 --output results/evaluation
python -m scripts.plot_results models/scratch --output results/progress.png
python -m unittest discover -s tests -v
```

- [Training guide](docs/TRAINING_GUIDE.md) covers installation, BC, PPO, checkpoints, telemetry, exports and browser play.
- [Laptop and UCSB GPU guide](docs/CLUSTER.md) covers the verified WSL2 setup, transferring a Windows checkpoint, submitting a Slurm job and measuring throughput on the assigned node.
- [Architecture](docs/ARCHITECTURE.md) describes visible features, decision-time GAE, reward units, opponent selection and reproducibility.
- [Research experiments](docs/EXPERIMENTS.md) defines baselines, fair comparisons and the proposed final-paper evaluation.

Project code lives in `mahjong_rl/`, command-line entry points in `scripts/` and presets in `configs/`. Local datasets, checkpoints and charts belong in `data/`, `models/` and `results/`. The paper draft and existing experiment notes live in `report/` and `experiments/`.
