# Mahjong RL Agent

Four-player Japanese Riichi Mahjong reinforcement learning for CMPSC 291K at UC Santa Barbara. Train a masked actor-critic with PPO against random players, scripted opponents, current-policy copies and a bounded pool of historical policies. Behavior cloning is optional. Training, checkpointing and evaluation run headlessly on Windows CPU or on one Linux NVIDIA GPU.

**Preparing the presentation?** Start with the [team presentation brief](docs/PRESENTATION_BRIEF.md). It includes the experimental question, model diagram instructions, measured results, a figure with editable data, and speaking notes for each part of the talk.

The same five frozen PPO policies outscored their starting clone by an average of +36.96 points/hand against the original hard bots and +30.40 against the ukeire-aware hard bots. On the stronger table the clone averaged −44.98 and PPO averaged −14.58. The primary 95% interval for the gain on that table was −6.16 to +67.51. [Original benchmark](docs/EXPERIMENTS.md#five-seed-results) · [Transfer results](docs/EXPERIMENTS.md#ukeire-opponent-transfer-results)

Continuing seed 43 from 460 to 10,300 PPO updates raised mean score from **+304.41 to +368.28 points per hand** on 4,096 fresh openings against the original hard bots. The paired gain was **+63.87** (95% interval **+12.47 to +115.58**). Update 10,300 is the group’s current checkpoint. [Continuation results](docs/EXPERIMENTS.md#seed-43-after-10300-ppo-updates)

## Windows quick start

To contribute laptop time to the group's current run, use the [downtime training guide](docs/DOWNTIME_TRAINING.md). It identifies the selected checkpoint and gives the PowerShell commands for setup, resume and handoff.

The strongest clone learned from a scripted teacher that uses ukeire to choose among equally fast discards. Two frozen PPO policies then gained an average of 37.55 points per hand over that clone against three hard bots on 4,096 fresh deals (paired 95% interval +0.28 to +74.51). Adding hand-quality inputs to the critic changed PPO's score by −5.7 points per hand on another matched panel (−38.1 to +29.3). The original seed-43 policy remains the downtime starting point. [Research findings](docs/EXPERIMENTS.md#findings-through-december-2-2026) · [Research roadmap](docs/RESEARCH_ROADMAP.md)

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

To train specifically against scripted opponents, run `python -m scripts.train_ppo --config configs/heuristic_curriculum.yaml --run models/bot-curriculum`. The curriculum mixes opponent difficulties during training. Scheduled evaluations use three hard bots, each running the original MahJax rule-based policy. [Bot strategies and evaluation commands](docs/TRAINING_GUIDE.md#train-to-beat-scripted-opponents)

```powershell
python -m scripts.train_ppo --resume models/scratch/latest.npz --updates 200
python -m scripts.evaluate_agents models/scratch/latest.npz --against random rule --deals 8 --output results/evaluation
python -m scripts.plot_results models/scratch --output results/progress.png
python -m unittest discover -s tests -v
```

- [Training guide](docs/TRAINING_GUIDE.md) covers installation, BC, PPO, checkpoints, telemetry, exports and browser play.
- [UCSB instructional A100 setup](docs/CLUSTER.md#csil-instructional-a100-cluster) covers transfer from Windows, the course environment, a two-update GPU and resume check, and the commands for training through Slurm.
- [Architecture](docs/ARCHITECTURE.md) describes visible features, decision-time GAE, reward units, opponent selection and reproducibility.
- [Research findings](docs/EXPERIMENTS.md) records the clone, PPO, return-estimator and critic results with their comparison panels and uncertainty intervals.
- [Research roadmap](docs/RESEARCH_ROADMAP.md) tracks which ideas have been tested, which experiment to run next, and where full-match placement fits in the paper.

Project code lives in `mahjong_rl/`, command-line entry points in `scripts/` and presets in `configs/`. Local datasets, checkpoints and charts belong in `data/`, `models/` and `results/`. The paper draft and existing experiment notes live in `report/` and `experiments/`.
