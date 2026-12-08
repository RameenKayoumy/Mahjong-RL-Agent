# Training a four-player Riichi Mahjong agent

Run the PowerShell commands from the repository root. For an existing, activated environment with the requirements installed, this starts a persistent CPU self-play run.

```powershell
python -m scripts.train_ppo --config configs/ppo.yaml --run models/scratch
```

The trainer first writes the initialization and evaluates it on fixed deals. The first update follows JAX compilation and game collection. The rolling checkpoint is `models/scratch/latest.npz`. A new run needs a fresh directory name.

## Train the ukeire experiment

The commands in this section reproduce the original actor-input experiment. Later experiments also changed the demonstration teacher and tested PPO from the stronger clone. See the [current findings](EXPERIMENTS.md#findings-through-december-2-2026), [presentation brief](PRESENTATION_BRIEF.md) and [research roadmap](RESEARCH_ROADMAP.md).

This experiment adds one number to each discard candidate: the number of unseen tile copies that would lower shanten on the next draw, before tenpai. It keeps the single-hand score objective and fixed 0.05 clone penalty. The seed-42 control already exists on this laptop at `models/discard-league-kl-control/update-0460.npz`. Start a **fresh** PPO run from the same behavior clone. The trainer copies the clone and initializes the new input weights to zero.

**Laptop GPU.** From PowerShell, run the following to train on the RTX 3050 through WSL2. The launcher verifies CUDA, then runs batched game simulation and PPO on the GPU. Look for `JAX GPU ready` before the training output. The first run compiles the ukeire kernels. Keep the four-game batch and fixed teacher penalty for the control comparison.

```powershell
Set-Location 'C:\Projects\Mahjong RL'
wsl -d Ubuntu --exec env XLA_PYTHON_CLIENT_PREALLOCATE=false bash cluster/gpu.sbatch scripts.train_ppo --config configs/discard_league.yaml --set ukeire=true --bc models/discard-bc.npz --updates 460 --run models/ukeire-seed42
```

If this experiment already has a checkpoint, stop any active trainer in that directory and resume from PowerShell with the GPU launcher. Windows and WSL2 share the run directory. Floating-point and sampling differences across CPU and GPU can change the trajectory. Record the backend when reporting the comparison.

```powershell
wsl -d Ubuntu --exec env XLA_PYTHON_CLIENT_PREALLOCATE=false bash cluster/gpu.sbatch scripts.train_ppo --resume models/ukeire-seed42/latest.npz --updates 460
```

**Native Windows CPU.** For a CPU run, use the following from PowerShell.

```powershell
Set-Location 'C:\Projects\Mahjong RL'
$py = '.\.venv\Scripts\python.exe'
$env:JAX_COMPILATION_CACHE_DIR = Join-Path $PWD 'models/.jax-test-cache'
& $py -m scripts.train_ppo --config configs/discard_league.yaml --set ukeire=true --bc models/discard-bc.npz --updates 460 --run models/ukeire-seed42
```

If interrupted, use the following command. The update target is cumulative.

```powershell
& $py -m scripts.train_ppo --resume models/ukeire-seed42/latest.npz --updates 460
```

At update 460, compare the final policies on the same 1,024 fresh deals (four seat rotations per deal). Use the fixed control as the primary comparison. The clone and hard bot provide context. Read the paired score difference and its deal-level 95% interval in `paired.csv`. Training also logs `ukeire_weight_norm` in `training.csv`. A positive norm shows that PPO has updated the new weights; playing strength is measured separately.

```powershell
& $py -m scripts.evaluate_agents models/ukeire-seed42/latest.npz --compare models/discard-league-kl-control/update-0460.npz models/discard-bc.npz hard --against hard --deals 1024 --seed 14800000 --workers 4 --output results/ukeire-seed42-0460
```

To see whether the feature changed discard decisions, run the held-out audit on the original clone's validation games. It reconstructs ukeire from the saved public features. `mass_on_widest_min_shanten` is the average probability of choosing a widest minimum-shanten discard on turns where ukeire distinguishes at least two equally fast discards before tenpai. A safer or higher-value discard can justify passing up improving tiles.

```powershell
& $py -m scripts.evaluate_discards models/ukeire-seed42/latest.npz models/discard-league-kl-control/update-0460.npz --bc models/discard-bc.npz --ukeire --output results/ukeire-seed42-0460/discards.csv
```

If this produces a promising gain, replicate **both** arms with a second training seed and a separate deal block. Run these from the project root after assigning `$py` as above.

```powershell
& $py -m scripts.train_ppo --config configs/discard_league.yaml --set seed=43 --bc models/discard-bc.npz --updates 460 --run models/control-seed43
& $py -m scripts.train_ppo --config configs/discard_league.yaml --set seed=43 --set ukeire=true --bc models/discard-bc.npz --updates 460 --run models/ukeire-seed43
& $py -m scripts.evaluate_agents models/ukeire-seed43/latest.npz --compare models/control-seed43/latest.npz models/discard-bc.npz hard --against hard --deals 1024 --seed 14900000 --workers 4 --output results/ukeire-seed43-0460
```

## Continue the teacher-penalty experiment

Both runs on this laptop have completed update 460. The scheduled run lives in `models/discard-league-kl-decay`. Its teacher coefficient stays at 0.05 through update 20, reaches 0.035 at update 80 and 0.005 at update 200, then stays there. The command below is how to extend an earlier scheduled checkpoint to the same endpoint. [Completed comparison and next experiment](EXPERIMENTS.md#teacher-penalty-comparison-at-update-460)

```powershell
Set-Location 'C:\Projects\Mahjong RL'
.\.venv\Scripts\python.exe -m scripts.train_ppo --resume models/discard-league-kl-decay/latest.npz --updates 460
```

The target is cumulative. Update 460 is the first planned comparison at about one million table actions. Check the actual `env_steps` in each log. Each update prints the measured `teacher KL` and its current weight. The trainer saves after every completed update. The checkpoint contains the frozen clone, schedule, optimizer, league and random state.

The constant-0.05 control started from the archived original update-20 checkpoint. The first command below extends an earlier control checkpoint to 460. The following two commands evaluate the archived final policies. Each candidate plays four seats on each of the same 512 deals against three hard bots, beginning at seed 12,875,000.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m scripts.train_ppo --resume models/discard-league-kl-control/latest.npz --updates 460
& $py -m scripts.evaluate_agents models/discard-league-kl-decay/update-0460.npz --compare models/discard-league-kl-control/update-0460.npz models/discard-bc.npz hard --against hard --deals 512 --seed 12875000 --workers 4 --output results/discard-league-kl-0460
& $py -m scripts.evaluate_discards models/discard-league-kl-decay/update-0460.npz models/discard-league-kl-control/update-0460.npz --bc models/discard-bc.npz --output results/discard-league-kl-0460/discards.csv
```

Open `paired.csv` for the scheduled policy's score difference and its 95% deal-bootstrap interval. In `discards.csv`, `clone_top_agreement` measures how often each policy's most likely discard matches the clone's. `mass_on_clone_top` measures the probability of actually sampling the clone's favorite move. `kl_to_clone` measures divergence over the entire legal distribution in nats. The audit reuses the original BC game split and keeps decisions with at least two discards and no other legal action. Read score and behavior together when deciding whether to extend the run. [Pilot results and experiment rationale](EXPERIMENTS.md#teacher-penalty-comparison-at-update-460)

To reproduce the scheduled run in a fresh directory with the same BC file, use the following command. For the constant control, use `configs/discard_league.yaml` with the same `--updates 460` and a separate run directory. The fixed-0.005 pilot uses `configs/discard_league_low_kl.yaml`.

```powershell
.\.venv\Scripts\python.exe -m scripts.train_ppo --config configs/discard_league_kl_decay.yaml --bc models/discard-bc.npz --updates 460 --run models/decay-replication
```

## Part A — Installation and verification

Use 64-bit CPython 3.14 on Windows to reproduce the tested configuration. The pinned JAX library requires Python 3.12 or newer. Other interpreter/OS combinations need compatible wheels for every pin. The existing project environment already has working JAX CPU support.

```powershell
Set-Location 'C:\Projects\Mahjong RL'
.\.venv\Scripts\Activate.ps1
python -VV
python -m pip install -r requirements.txt
python -m pip check
python -c "import sys,jax,mahjax; print(sys.executable); print(jax.__version__, mahjax.__version__, jax.devices())"
python scripts/test_environment.py --seed 42
```

For a new checkout, run `py -3.14 -m venv .venv` before activation. If activation is unavailable, substitute `.\.venv\Scripts\python.exe` for `python` in every command. Verify the interpreter path points into the project. The smoke test prints the public dictionary shapes, finishes a full hand and reports both simulator rewards and net points. A zero-transfer hand is a normal outcome.

Native Windows uses the CPU. On this Inspiron, a separate WSL2 Ubuntu environment runs the same trainer on its RTX 3050. The accelerator preset uses four concurrent games, a larger rollout and the same 64-wide network as the laptop presets. The GPU launcher checks the device with a compiled calculation before starting training. For PowerShell commands that invoke WSL, Linux dependencies and cluster submission examples, see the [laptop and UCSB GPU guide](CLUSTER.md).

## Part B — Understanding the agent

A Mahjong player sees their tiles and public actions while opponents' hands and future draws are hidden. Two deals can look identical from one seat yet have different outcomes. This is a partially observable Markov decision process. The encoder represents visible tile counts, shanten, public discards, melds, recent events, scores, winds, dora and legal choices. A compact two-layer network shares those features between an actor and a critic.

The actor predicts one logit for each of 87 actions. The simulator's mask sets the probability of an illegal action to zero. Training and benchmark games sample from this distribution. The browser adapter takes the highest-probability legal move. The critic estimates the learner's future normalized score or placement reward from the same seat-visible information.

PPO compares the probability of a **recorded learner action** under the updated model with its probability when sampled. A positive advantage encourages that action. A negative advantage discourages it. Clipping limits the incentive to change its probability too far in one update. The critic learns from terminal outcomes and estimates at successive decisions. The learner can lose points while another player acts. The driver waits through settlement and assigns the outcome once to the learner's decision sequence.

One seat learns per game. The other three seats can play random moves, the bundled heuristic, the current weights frozen at rollout start, or older snapshots. Seats rotate after each game. Historical opponents continue to play the strategy that generated their snapshot even after the learner changes. The implementation details and shapes are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Part C — First small CPU run

```powershell
python -m scripts.train_ppo --config configs/smoke.yaml --run models/first-smoke
Import-Csv models/first-smoke/training.csv | Format-Table update,env_steps,decisions,loss,parameter_delta,opponents
python -m scripts.inspect_checkpoint models/first-smoke/latest.npz
python -m scripts.plot_results models/first-smoke --output results/first-smoke.png
```

Expect two update lines with cumulative table actions and games, fresh learner decisions, terminal reward, loss, parameter change and collection throughput. The preset freezes a snapshot every update and samples rule and historical opponents. `parameter_delta` is the L2 distance between all parameter leaves before and after the update. Look for a positive finite distance and finite losses. The first call compiles simulation and optimizer kernels and can take minutes. The smoke preset skips periodic evaluation, so evaluation panels will be empty.

For the automated simulator, policy, GAE, resume, clone, evaluation, rendering and registration checks, run the following command. Several simulator configurations compile on first use.

```powershell
python -m unittest discover -s tests -v
```

A parameter change demonstrates a working optimizer. Four games provide very little evidence about playing strength. Compare against fixed opponents over many independent deals before interpreting a difference.

## Part D — Training from scratch

```powershell
python -m scripts.benchmark --config configs/ppo.yaml --games 8
python -m scripts.train_ppo --config configs/ppo.yaml --run models/scratch
```

The benchmark times a warmup separately, then reports complete-game table actions per second with one neural seat and three heuristic opponents. For a first budget estimate, multiply warm throughput by available seconds and subtract time for evaluation, optimization and saving. Use measured `update_seconds` and the elapsed time of a periodic evaluation to refine that estimate.

| Setting | CPU reference | How to choose it |
|---|---:|---|
| `num_envs` | 2 | Concurrent games. Benchmark 1, 2, then 4. More lanes increase memory and may compete for CPU threads |
| `rollout_length` | 128 | Minimum learner decisions per PPO update. Complete the final wave even if it overshoots. Larger batches include more independent outcomes |
| `width` | 64 | Width of both hidden layers. Requires a fresh model when changed |
| `minibatch`, `epochs` | 64, 3 | Number of learner rows per optimizer batch and passes through one fresh rollout |
| `learning_rate`, `clip` | 0.0003, 0.2 | Adam step size and PPO probability-ratio clip range |
| `gamma`, `gae_lambda` | 1, 0.95 | Discount and trace decay per learner decision. Lambda 1 uses the complete sampled outcome at gamma 1 |
| `entropy_coef`, `value_coef`, `max_grad_norm` | 0.01, 0.5, 0.5 | Exploration, critic weight and pre-Adam gradient limit |
| `snapshot_every`, `pool_size` | 5, 4 | Snapshot interval in updates and maximum historical snapshots retained |
| `checkpoint_every` | 1 | Updates between durable checkpoints |
| `eval_every`, `eval_deals` | 10, 2 | Development evaluation interval and independent deals per opponent, each played four times |
| `updates` | 100 | Total PPO updates. Turn-order and complete-game collection make the total number of table actions variable |

Override individual values or copy the YAML to define a research configuration. The `curriculum` is an ordered list beginning at update 1. Weights are normalized within each stage. Available names are `random`, `easy`, `medium`, `hard` (also called `rule`), `current`, `recent` and `older`. Zero or omitted weights disable that category. A purely random opposition can yield many zero-score hands. Including rule players increases the opportunity to observe meaningful settlements.

```powershell
python -m scripts.train_ppo --config configs/ppo.yaml --run models/long --updates 500 --set rollout_length=256 --set eval_every=25
python -m scripts.train_ppo --config configs/ppo.yaml --run models/fixed --set 'curriculum=[{start: 1, weights: {rule: 1}}]'
python -m scripts.train_ppo --config configs/ppo.yaml --run models/history-start --init models/scratch/latest.npz --set 'curriculum=[{start: 1, weights: {recent: 1}}]'
python -m scripts.train_ppo --config configs/ppo.yaml --run models/east --set 'game={env_id: no_red_4p, round_mode: east}' --set reward=placement
python -m scripts.train_ppo --config configs/ppo.yaml --run models/red-half --set 'game={env_id: red_4p, round_mode: half}' --set reward=placement
```

Single-hand training uses terminal net points divided by 10,000 by default. A loss of 3,900 points gives a reward of −0.39. Change `score_scale` to alter that normalization. Match training can optimize either net points or centered placement. Match games are longer, so a single complete wave can exceed the rollout target substantially. Train and compare within the same game configuration.

From PowerShell in this repository, run the Linux environment inside WSL for a GPU experiment. The environment setup is in the [GPU guide](CLUSTER.md). Benchmark small batches first. The number of games fitting on device depends on the simulator's tables as well as the network.

```powershell
wsl -d Ubuntu --exec env XLA_PYTHON_CLIENT_PREALLOCATE=false bash cluster/gpu.sbatch scripts.benchmark --config configs/accelerator.yaml --games 8
wsl -d Ubuntu --exec env XLA_PYTHON_CLIENT_PREALLOCATE=false bash cluster/gpu.sbatch scripts.train_ppo --config configs/accelerator.yaml --run models/accelerator
```

### Train to beat scripted opponents

#### Discard-focused experiment

The new model learns to score each discard from its effect on hand progress, its waits and public defensive information. To reproduce the experiment in a clean checkout, run these commands from the repository root. If these artifacts already exist, resume the run or choose fresh output paths.

```powershell
python -m scripts.collect_data --config configs/discard_bc.yaml --games 1700 --output data/discard-hard-1700.npz
python -m scripts.train_bc --config configs/discard_bc.yaml --data data/discard-hard-1700.npz --output models/discard-bc.npz
python -m scripts.train_ppo --config configs/discard_league.yaml --bc models/discard-bc.npz --run models/discard-league
python -m scripts.train_ppo --config configs/discard_league.yaml --bc models/discard-bc.npz --set 'curriculum=[{start: 1, weights: {hard: 1}}]' --run models/discard-hard-only
```

Both arms stop at update 20 by default. The league draws each opponent independently from 50% hard, 25% recent and 25% older snapshots. Before a second snapshot exists, both historical categories use the starting clone. Easy and medium are fixed evaluation tables in these presets. Both arms collect at least 512 learner decisions per update and finish their last wave of games. Actual action counts can therefore differ slightly. The clone stays frozen as the KL reference.

The BC metrics file gives held-out cross-entropy for each epoch. The candidate-head clone saves the epoch with the lowest validation loss. On held-out turns with at least two legal discards and no other legal action, `validation_discard_accuracy` measures exact agreement with the teacher's action. `validation_min_shanten_mass` measures the probability assigned to discards tied for minimum applicable shanten. `validation_teacher_min_shanten` is the teacher's rate on those same decisions. Lower-shanten moves can still be dangerous or leave a poor wait. Evaluate actual games before selecting a checkpoint.

For a seat-matched comparison, supply additional candidate policies with `--compare`. Every candidate plays the same three fixed opponents. The evaluator saves game records, a summary and the primary candidate's paired score difference against each reference, including a 95% bootstrap interval over deals when at least eight deals are available.

```powershell
python -m scripts.evaluate_agents models/discard-league/latest.npz --compare models/discard-hard-only/latest.npz models/discard-bc.npz --against hard --deals 128 --seed 8410000 --workers 4 --output results/discard-selection
python -m scripts.train_ppo --resume models/discard-league/latest.npz --updates 100
```

Resume takes a cumulative update target and saves after every completed update. Both pilot directories already contain a frozen `update-0020.npz` alongside the rolling `latest.npz`. Use the frozen copies as references after resuming. Use new deal blocks for later confirmation exams. [Research results](EXPERIMENTS.md)

#### Scripted bot tiers

| Selector | How it plays |
|---|---|
| `easy` | Plays a closed hand, declares riichi when legal and takes wins. Discards singleton honors first, otherwise samples a legal discard |
| `medium` | Also plays closed and takes riichi and wins. On 75% of discard decisions it minimizes post-discard shanten across normal hands, seven pairs and thirteen orphans. It breaks ties randomly and samples a legal discard on the other 25% |
| `hard` or `rule` | MahJax’s bundled heuristic. It considers hand progress, wait width, calls and defense against riichi. Both names resolve to the same controller and consume the same RNG stream |

The easy and medium bots receive only the acting seat’s observation and mask. They pass optional calls. Red-five discards and tsumogiri use the base tile of the actual discard for scoring. The independent `random` baseline samples from all legal actions, including passing up a win.

```powershell
python -m scripts.train_ppo --config configs/heuristic_curriculum.yaml --run models/bot-curriculum
python -m scripts.evaluate_agents models/bot-curriculum/latest.npz --against easy medium hard --deals 64 --seed 4200000 --output results/bot-exam
python -m scripts.plot_results models/bot-curriculum --opponent hard --output results/progress-vs-hard.png
```

The preset begins with 50% easy, 30% medium and 20% hard opponent seats. It introduces historical opponents at update 21. From update 51, hard takes 60% of the opposing seats. For a hard-only training control, use a fresh run directory and append `--set 'curriculum=[{start: 1, weights: {hard: 1}}]'`.

All shipped PPO presets with evaluation enabled benchmark against **three hard bots** at initialization and at each evaluation interval. The curriculum preset plays eight fixed deals in all four seats per evaluation. The hard score selects the development-best checkpoint. Resuming a checkpoint that used either former default panel (easy/medium/hard or random/rule) switches future evaluations to hard. Earlier evaluation rows stay in the run history. Use the standalone `evaluate_agents` command above for an optional comparison across difficulties.

If you already have a rule-cloned policy, add `--bc models/bc.npz` to the training command with a fresh run name. A clone can start with useful discard and call preferences. Difficulty levels let you measure partial progress and control the opponent mix. To test whether the curriculum helps PPO, compare it to the reference or hard-only configuration at comparable training action budgets and across training seeds.

For evidence that a policy **beats hard on single hands**, look for sustained positive mean net points against three hard bots on fresh deals, with the lower deal-bootstrap confidence bound above zero. Check win and deal-in rates alongside score. For full matches, add mean placement below 2.5 as a target and assess uncertainty across deals. Development-best selection uses a small recurring panel; use different seeds for the final exam.

## Part E — Behavior cloning followed by PPO

```powershell
python -m scripts.collect_data --config configs/bc.yaml --games 100 --output data/rule.npz
python -m scripts.train_bc --config configs/bc.yaml --data data/rule.npz --output models/bc.npz
python -m scripts.evaluate_agents models/bc.npz --against random rule --deals 8 --output results/bc-baseline
python -m scripts.train_ppo --config configs/ppo.yaml --run models/from-bc --bc models/bc.npz --set kl_coef=0.05
```

The collector plays complete heuristic games and stores actor-visible encoder inputs, action masks, demonstrated labels and game IDs in a numeric NPZ. Start with a small dataset and measure RAM. Collection and fitting currently hold the dataset in memory. The minimum is two games. BC holds out complete games to reduce leakage of adjacent observations. It reports masked cross-entropy and top-one action accuracy, saves the actor-critic, then evaluates its sampled policy against the heuristic. The value head receives its first supervised return targets during PPO.

The BC checkpoint, held-out loss/accuracy CSV, evaluation summary and per-game CSV share a filename stem. A pretraining run can teach discard and call preferences before sparse RL outcomes become frequent. Supervised accuracy measures agreement with the teacher. Compare actual seat-rotated game outcomes as well. PPO initializes from the saved weights with fresh Adam state. `kl_coef=0` allows unrestricted fine-tuning; a positive value penalizes divergence from the frozen BC distribution on learner states. The regularizer applies to the full legal distribution. Both checkpoints must use matching rules and network width.

## Part F — Monitoring progress

```powershell
Get-Content models/scratch/training.csv -Tail 4
Import-Csv models/scratch/evaluation.csv | Format-Table update,opponent,net_points,win_rate,deal_in_rate
python -m scripts.plot_results models/scratch models/from-bc --output results/scratch-vs-bc.png
```

Each run stores `config.json`, `training.csv`, an `evaluation.csv` when benchmarks have run, and `latest.npz`. All eight plot panels use cumulative training table actions. Fixed-rule net points include a shaded 95% interval when enough independent deals were evaluated. The placement panel has measurements only for full matches. Small evaluation sets give noisy curves. Use a separate output directory per standalone benchmark.

| CSV field | Interpretation |
|---|---|
| `update`, `env_steps`, `games`, `batch_games`, `decisions` | Update index, cumulative real table actions, cumulative episodes, episodes completed this update and learner rows optimized. Evaluation games are excluded |
| `reward`, `net_points` | Mean unshaped learner objective and raw Mahjong point change over the training games in the update |
| `opponents`, `checkpoint` | Actual opponent-seat counts by controller/snapshot and the rolling checkpoint filename on a saved update |
| `env_steps_per_second`, `update_seconds` | Real actions divided by collection time, and collection plus optimization time before evaluation/saving. The first update includes compilation |
| `adv_mean`, `adv_std`, `return_mean` | Raw advantage mean/spread and mean GAE value target before advantage normalization. Low spread can reflect homogeneous outcomes |
| `policy_loss`, `value_loss`, `loss` | Negative clipped surrogate, half mean squared value error and weighted total. Near-zero signed policy loss can occur with normalized advantages |
| `entropy` | Mean masked uncertainty in nats. Zero for a forced action, at most log of the legal count elsewhere. Compare similar game mixtures |
| `approx_kl`, `clip_fraction` | Sample estimate of old-to-updated policy divergence and proportion outside the PPO ratio interval. Large sustained values suggest reducing LR or epochs |
| `bc_kl` | Current-to-reference categorical divergence when regularization is enabled; zero when disabled |
| `grad_norm`, `parameter_delta` | Global norm before clipping and net L2 weight change per update. Persistent large gradients and rising value loss warrant checking score scale and LR |

Falling entropy together with a falling win rate can indicate early collapse. Rising critic error calls for inspecting return magnitudes and the opponents used. Improving training reward alongside flat or declining held-out score suggests opponent specialization. A claim of improvement needs a comparison on fixed external opponents, matched deals and multiple training seeds. Numerical failures stop PPO and are recorded in `warnings.log`.

## Part G — Checkpoints, recovery and export

```powershell
python -m scripts.inspect_checkpoint models/scratch/latest.npz
python -m scripts.train_ppo --resume models/scratch/latest.npz --updates 200
python -m scripts.export_policy 'models/scratch/latest.npz#best' models/best-policy.npz
python -m scripts.export_policy models/scratch/latest.npz models/current-policy.npz
```

`--updates 200` means train through update 200, including the restored updates. Resume restores parameters, Adam moments and step, committed logs, game counters, PRNG state, curriculum, frozen references, pool and best selection. The initial state is saved before compilation. After interruption, resume from the last committed update. `--init` starts a separate experiment from weights and resets optimizer, counters and pool.

The default member is `current`. Other selectors include `#initial` (random initialization), `#bc` if used, `#history-N` for a retained update, and `#best` after development evaluation. Quote selectors containing `#` in PowerShell. The best slot uses the highest mean net points against the fixed rule table or the lowest mean placement for a placement objective. It can select initialization. Copy an archive or export a member under a new name to preserve it beyond pool eviction. A small development panel can select a lucky checkpoint. Confirm it on fresh deals.

## Part H — Evaluation

```powershell
python -m scripts.evaluate_agents models/best-policy.npz --against random rule --deals 32 --seed 2000000 --output results/held-out
python -m scripts.evaluate_agents 'models/scratch/latest.npz#initial' --against random rule --deals 32 --seed 2000000 --output results/held-out-initial
python -m scripts.evaluate_agents models/current-policy.npz --against 'models/scratch/latest.npz#initial' models/bc.npz 'models/scratch/latest.npz#best' --deals 16 --seed 3000000 --output results/learned-opponents
python -m scripts.evaluate_agents rule --against random --deals 8 --output results/heuristic-calibration
```

Pass any exported policy or an existing `#history-N` selector to `--against`. Each benchmark fills the three opposing seats with that fixed controller. Each deal is played four times with the candidate in each seat. Repeating the seed when evaluating another candidate matches its opening walls and seat assignments. Subsequent trajectories, including later walls in a multi-hand match, can diverge. The evaluator has no optimizer and writes only its CSV outputs.

`games.csv` records seed, seat, rules, hands, wins, deal-ins, terminal objective, simulator reward sum, raw points and rank. `summary.csv` reports mean final and net points, total wins and deal-ins as fractions of hands, and match placement frequencies. Mean placement ranges from 1 to 4; lower is better. First-place rate is `place_1_rate`. Single-hand tables report point change and hand win rate; their summary placement fields are empty because a single draw can tie all seats. Deal-level SD appears with at least two independent deals. At eight deals the summary also gives a 95% percentile bootstrap interval for mean net points, resampling deal clusters with all four seats together. Eight deals still give a coarse interval. Use paired per-deal candidate differences and fresh training seeds for final comparisons.

### Direct checkpoint-versus-checkpoint play

To compare two policies at the same four-player table, seat two independently acting copies of each in the six possible assignments per opening. The two policies should use the same single-hand rules and observation encoder. This example compares the newest-only seed-43 checkpoints.

```powershell
Set-Location 'C:\Projects\Mahjong RL'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_COMPILATION_CACHE_DIR = Join-Path $PWD 'models/.jax-test-cache'
$run = 'models/ukeire-recent-only-seed43'
.\.venv\Scripts\python.exe -u -m scripts.evaluate_head_to_head "$run/update-50000.npz" "$run/update-10300.npz" --deals 4096 --seed 35000000 --workers 4 --output results/newest-head-to-head-50000-vs-10300
```

Rerun the same command to reuse complete 64-opening blocks. In `summary.csv`, `paired_net_points` is the first checkpoint's average net points per seat per hand minus the second's. The 95% interval resamples whole openings after averaging the six assignments. `games.csv` lists the two candidate seats (numbered 0–3) and the four individual scores for every hand.

## Part I — Play in the browser

```powershell
python -m scripts.export_policy models/first-smoke/latest.npz models/browser-agent.npz
$env:MAHJONG_POLICY = (Resolve-Path models/browser-agent.npz).Path
python -m uvicorn mahjong_rl.ui:create_app --factory --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`, select the exported agent's four-player rule set, choose its training round mode and select **Trained Mahjong agent**. Stop the server with Ctrl+C. The project factory calls MahJax's normal app factory, then registers the inference callable on `app.state.registry` for the checkpoint's environment ID. The built-in factory alone has no project checkpoint argument. Its registry filters by environment ID; choose the matching round mode in the menu. The adapter reads only the active seat's observation and mask. Training and evaluation are headless.

## Part J — Troubleshooting

| Symptom | Checks and actions |
|---|---|
| Missing package, incompatible wheel or wrong interpreter | Print `sys.executable` and `python -VV`. Install the pinned requirements inside this project's 3.14 environment. Run `python -m pip check`. Launch scripts as modules from the repository root |
| Windows Python lists only the CPU | Use the native Windows environment for CPU training. To activate the laptop GPU, run the verified WSL2 launcher from PowerShell as shown in the [GPU guide](CLUSTER.md) |
| First update appears stalled | JAX compiles simulator branches, policy and optimizer on first use. Baseline evaluation also precedes update 1 in the reference config. Run the smoke preset, then the warm benchmark. New shapes, rules and widths can trigger new compilations |
| Too slow or out of memory | Reduce `num_envs` to 1 and use single hands. Reduce width, minibatch, rollout size or demo count. Increase evaluation interval, or set `eval_every=0` for a mechanical test. A whole match can exceed the target batch length |
| Non-finite loss | Inspect `warnings.log` and the previous update's targets, gradient norm, KL and value loss. Verify positive score normalization. Start a new run from exported weights with a smaller LR if changing optimization settings |
| Empty mask or illegal action | Check the recorded game rules, action dimension, live/terminal status and exact MahJax version. Run the environment tests. A controller must use the acting seat's current mask; using a preceding turn's mask invalidates a trajectory |
| Zero or nearly constant reward | Inspect raw net points, hand wins, deal-ins and simulator reward together. Uniform random players frequently reach a draw with no transfer. Compare a seeded rule-vs-rule table and include some rule opponents in training |
| No measurable improvement | Increase independent evaluation deals, verify positive parameter deltas and sufficient nonzero game outcomes, compare the initial policy, then vary history mixture, rollout size or BC initialization one at a time |
| Checkpoint load or resume fails | Inspect the manifest, rule ID, width, versions and member list. Use the complete training archive for resume. Exports and BC files initialize fresh runs. A missing historical member may have been evicted. Keep an archived copy for later comparisons |
| Output path is occupied or trainer already owns it | Use a new run name or resume its `latest.npz`. Close the other trainer before resuming. Keep CSV viewers that exclusively lock files closed during training. Restore a copied archive in a separate directory when branching |
| Progress missing after interruption | The latest atomic checkpoint is authoritative. Unsaved work since its update is repeated. Keep interval 1 for frequent recovery, and preserve the full archive when moving a run |

## Part K — Research experiments

Begin with matched scratch and BC-initialized PPO runs at the same RL action budget. Record demonstration-generation cost separately. Repeat with a fixed rule-only curriculum and a mixed historical pool. Compare 32- and 64-wide networks after measuring throughput. For outcome design, compare score and placement on the **same full-match rules** and report both metrics. For a feature ablation, version the encoder and train separate models after removing recent event tokens. Use the written experimental plan for budgets, seed handling, uncertainty and reporting. [EXPERIMENTS.md](EXPERIMENTS.md)
