# Experimental design for CMPSC 291K

<a id="findings-through-december-1-2026"></a>
<a id="findings-through-december-2-2026"></a>

<a id="findings-through-december-3-2026"></a>

<a id="findings-through-december-4-2026"></a>

<a id="findings-through-december-5-2026"></a>

## Findings through December 7, 2026

Extending newest-only self-play from update 10,300 to 50,000 changed its score against hard bots by **−38.90 points per hand** (paired 95% interval **−93.53 to +15.70**). It won more hands, but its wins earned fewer points on average. The additional training showed no clear gain on the score objective. [Newest-only continuation](#newest-only-continuation-to-update-50000)

For the paper section comparing all three training methods, see the [training opponent comparison](TRAINING_OPPONENT_COMPARISON.md). It includes the common test panel, all six paired score differences and the figure data.

Training only against the original hard bots gained **108.49 points per hand** over the starting clone at update 10,300 (paired 95% interval **+55.20 to +158.31**). All three seed-43 PPO policies outscored the same clone on this fresh panel. Hard-only and mixed training finished **0.09 points per hand apart**. The comparison leaves the ordering of the three training recipes unresolved. [Hard-only comparison](#hard-only-training-at-update-10300)

With only its newest snapshot in all three opposing seats, seed 43 gained **120.17 net points per hand** from update 460 to 10,300 (paired 95% interval **+65.67 to +174.00**). At update 10,300 it scored **26.57** above the mixed league on the same openings (**−25.58 to +79.63**). This run demonstrates further PPO learning with entirely learned opponents after cloning. The better opponent mixture remains unresolved. [Long self-play comparison](#newest-snapshot-self-play-at-update-10300)

Continuing seed 43 from update 460 to 10,300 gained **63.87 net points per hand** against the original hard bots (paired 95% interval **+12.47 to +115.58**). The later checkpoint averaged **+368.28** points per hand and outscored a hard bot substituted into its seat by **424.68** points per hand. This measures the payoff from further PPO training for one seed with the same behavior clone. [Continuation results](#seed-43-after-10300-ppo-updates)

A further 1,000 updates, to update 11,300, gained **+33.10 points per hand** over update 10,300 on 4,096 new openings (paired 95% interval **−16.55 to +81.47**). On the separate seed-33,000,000 panel used for the training-opponent comparison, update 11,300 scored **+123.08** above the mixed update-10,300 policy (**+72.71 to +169.70**). Combining the two panels gives roughly **+79** (about **+44 to +113**), so the extension most likely did help. Continuing to update 26,000 then changed score by **−22.04** relative to update 11,300 (**−69.09 to +26.60**), and update 35,000 changed it by **+48.18** relative to update 26,000 (**−3.03 to +98.08**). Neither interval excludes zero. Seed 43 improved through about update 11,300 and then levelled off through update 35,000. Update 11,300 is the reference mixed-league checkpoint. [Extension results](#seed-43-after-11300-ppo-updates) · [26,000-update results](#seed-43-after-26000-ppo-updates) · [35,000-update results](#seed-43-after-35000-ppo-updates)

A separate line of work in [`DECREASING_KL_EXP/`](../DECREASING_KL_EXP/EXPERIMENTS.md) distilled update 10,300 into a fresh clone and ran PPO from it with a clone penalty decaying from 0.05 to 0.005. The distilled clone scored **+145.4** over the team clone (+51.5 to +248.2). Its PPO update 2,827 scored **+229.6** over seed-43 update 10,300 (+46.9 to +408.1) and **+152.0** over update 11,300 (−17.8 to +312.5) on 512 fresh openings. The comparison with update 11,300 is not yet resolved; a 4,096-opening milestone is planned. In the same folder, a clone fitted to 4× as many scripted-teacher games scored −109.1 against the team clone (−209.2 to −6.4).

For slides, use the [team presentation brief](PRESENTATION_BRIEF.md) and its repository-backed figure. The sections below preserve the questions and decisions at the time of each experiment. Detailed paths under `results/` refer to locally generated run outputs.

The clearest gain came from changing how the agent learns discards. A shared discard scorer and a larger demonstration set first brought the agent close to hard-bot strength. On fresh deals, a scripted teacher that used pre-tenpai ukeire (the number of unseen tile copies that improve the hand) gained **219 points per hand** over the original hard bot. Its clone with the explicit feature gained **216** over the original clone. A four-clone comparison found that exposing ukeire helped most when the teacher used it to choose actions. [Teacher and clone transfer](#teacher-result-and-the-clone-transfer-test) · [Four-clone comparison](#stronger-teacher-clone-without-explicit-ukeire)

PPO subsequently added a **smaller gain** over the strong clone. On a prespecified panel of 4,096 deals against three hard bots, the mean of two frozen update-460 policies gained **37.55 points per hand** (paired 95% interval +0.28 to +74.51). On a second panel of 4,096 deals the same two policies gained **68.17** (+30.64 to +105.39). Those panels add precision over deals for two trained policies. They do not estimate the distribution of gains across future training runs. [Frozen confirmation](#frozen-ppo-confirmation-on-4096-new-deals) · [Second evaluation and critic probe](#run-the-return-estimator-and-critic-experiments)

Five independently trained PPO policies then all outscored the same starting clone on 4,096 new hard-bot deals. Their mean gain was **+36.96 points per hand**. The primary 95% interval over training seeds and deals was **−1.09 to +75.44**. For the five frozen policies, the deal-only interval was **+3.16 to +71.25**. The observed gain repeated across fits. The prespecified test leaves the average gain across future fits unresolved. [Five-seed results](#five-seed-results)

Keep GAE lambda at **0.95**. Full-hand returns at lambda 1.0 gave an average change of **−28.5** points per hand versus 0.95 (−62.2 to +5.2). Giving the PPO critic six public hand features raised explained variance on both seeds. The corresponding actors averaged **−5.7 points per hand** versus the original PPO controls (−38.1 to +29.3). The original seed-43 policy remains the downtime starting point. [Online critic results](#online-critic-results) · [Research roadmap](RESEARCH_ROADMAP.md)

The completed discard experiment tested a different use of terminal scores. A public scorer trained on simulated alternatives had an uncertain effect on individual held-out choices and lost **544.4 points per complete hand** against the frozen seed-43 control (paired 95% interval −643.9 to −446.9). Both faced the same three hard bots. Keep the existing PPO policy and close this version of the discard intervention. [Discard rollout results](#discard-rollout-results)

Against three ukeire-aware hard bots, the same five PPO policies each scored above their clone. The clone averaged **−44.98** and PPO averaged **−14.58** net points per hand. The paired gain was **+30.40** (primary 95% interval over seeds and deals **−6.16 to +67.51**). Transfer remains unresolved under the prespecified rule. [Transfer results](#ukeire-opponent-transfer-results)

## Questions and hypotheses

1. Does four-player PPO from random initialization improve mean hand score against a fixed rule-based table? Compare the starting network and later checkpoints on identical opening deals.
2. How much does imitation change sample efficiency? Compare scratch PPO, the BC-only policy and BC-initialized PPO. Report both RL table actions and the demonstration/compute cost of pretraining.
3. Does a bounded historical pool improve generalization? Compare fixed opposition with historical self-play while holding the fraction of rule opponents constant in a controlled comparison.
4. In full matches, does training for placement improve mean placement at a cost in raw points? Make this a follow-up once the hand-level study has a measurable signal.

## Feasible sequence

The initial Windows CPU verification used Python 3.14, MahJax 0.3.3 and JAX 0.12.0.1. A two-update scratch run collected 331 table actions, 82 learner decisions and four complete hands. The parameter L2 changes were 0.14174 and 0.10904. On two independent held-out deals with four seat rotations each, this checkpoint averaged 0 net points against random and −2,250 against rule players. It won zero hands in either panel. These are pipeline checks with substantial sampling uncertainty. A separate eight-game benchmark measured 564 table actions in 1.98 seconds after an 89.13-second warmup, with one neural seat, three heuristic opponents and two CPU lanes. Other verification processes were active; rerun the benchmark on an idle machine for budgeting.

**Calibration.** Run the environment tests, two-update smoke preset and warm throughput benchmark. Record the CPU, device backend, dependency versions, run configuration, commit and start time. Play heuristic versus heuristic and random versus heuristic on the same initial deals. Inspect score distributions, hand length, wins and deal-ins. The all-seats average of a symmetric benchmark gives a useful scoring check; unclaimed riichi deposits can affect the single-hand total.

**Pilot.** Start with the CPU reference configuration. Plot progress at fixed table-action intervals or use the last checkpoint before a common budget. A wall-clock pilot of about 30 minutes can establish the practical number of completed games and evaluations for a machine. Choose the budget before running the comparisons. Sparse outcomes make a handful of updates insufficient for estimating strength.

**Primary comparison.** Use independent training seeds, for example 41, 42 and 43, for each condition. Use one fixed BC demonstration dataset and report its size, game split and seed. To measure variability due to demonstration generation, repeat BC with a second dataset in a separate experiment. Keep rules, model width, reward scale, number of optimization epochs, evaluation panel and PPO action budget comparable.

| Condition | Initialization | Three opposing seats sampled independently | Role |
|---|---|---|---|
| Uniform random | Simulator baseline | Fixed evaluation table | Lower reference and mask check |
| Rule heuristic | Bundled policy | Fixed evaluation table | Teacher/reference |
| Random network | Original initialization | Fixed evaluation table | Initialization control |
| BC only | Supervised heuristic labels | Fixed evaluation table | Imitation baseline |
| Scratch PPO | Random | Reference curriculum | Learning without demonstrations |
| BC → PPO | Cloned | Same curriculum | Sample efficiency |
| BC → PPO + KL | Same clone | Same curriculum | Effect of anchoring to the teacher |

**Opponent-pool ablation.** Fix the rule fraction at 0.5. Compare the other 0.5 assigned to current-policy copies versus recent/older snapshots. Add a rule-only arm as a simpler baseline. Log actual sampled opponent counts and retained update indices. Change only the ablated setting. A small snapshot pool can reduce forgetting without guaranteeing diverse strategies.

**Extensions.** Try 32 versus 64 hidden units at equal environment-action budget and report wall time as a second resource. Remove recent-event inputs with an explicitly versioned encoder. Compare score and placement across east-only matches before paying the greater cost of East–South matches. Keep the same rules inside each comparison.

## Evaluation protocol

Reserve separate ranges for training seeds, selection deals (default starts at 1,000,000) and final reporting (for example 2,000,000 onward). Freeze learned comparison policies by exporting them before testing. Evaluate each independent deal in all four seats. Fixed opponents should include the heuristic, uniform legal random and at least one archived policy absent from the candidate's training pool. Keep the candidate's stochastic action rule consistent. The UI's greedy behavior constitutes a different evaluation condition.

Choose best checkpoints using **development** results only. Decide in advance whether to report the selected checkpoint, the last checkpoint at a fixed budget, or both. Report the effect of BC initialization at zero RL steps. Save `games.csv` as well as summaries, so paired comparisons can be recomputed.

For hands, make mean net Mahjong points per game against the heuristic the primary outcome. Report hand-win and deal-in rates and score spread. For matches, use average placement with first/fourth-place rates, the complete placement distribution and net points. Report the number of deals, games, hands, learner decisions, training table actions and wall time. PPO loss, entropy and training reward explain optimization behavior and opponent mix; external match outcomes measure playing strength.

For each fixed opponent and deal, average across seats, then subtract candidate B's average from candidate A's. Resample those paired differences by deal for a confidence interval. Preserve their pairing across candidates. Describe training-seed variation separately or use a hierarchical bootstrap over training runs and deals. The built-in summary gives a **single-candidate** deal-cluster interval for net points. Comparing its endpoints with another interval is insufficient for a paired effect estimate. Report uncertain or mixed effects directly.

## Completed CPU reference experiment

The unmodified `configs/ppo.yaml` preset completed 100 updates from scratch with training seed 42. It played 772 hands, taking 63,068 table actions and optimizing 15,260 learner decisions. The latest archive retains four history members (updates 85, 90, 95 and 100). The fixed development rule panel selected update 90. The following comparison uses the **final** update, specified before viewing held-out results.

| Policy vs three rule players | Independent deals | Hands across four seats | Mean net points | Ron/tsumo wins | Deal-in rate |
|---|---:|---:|---:|---:|---:|
| Initial network | 32 | 128 | −1,828.91 | 0 | 22.66% |
| Update 100 | 32 | 128 | −1,739.06 | 0 | 23.44% |

The paired difference was +89.84 Mahjong points per hand. A 95% percentile interval from 2,000 bootstrap resamples of the 32 seat-averaged deal differences was [−343.77, +521.21] (bootstrap seed 123). These data are compatible with a gain or a loss. A longer study with more independent training seeds is needed to establish playing-strength improvement.

The local run is under `models/verified-reference/`. Per-game results for deals 2,100,000 through 2,100,031, the paired summary and the progress figure are under `results/verified-reference/`. These generated files are Git-ignored. A later 32-game benchmark on the CPU, with the persistent compilation cache available, measured 2,144 table actions in 0.70 seconds after a separate 3.98-second warmup. The large difference from the earlier busy-machine measurement illustrates the importance of recording runtime conditions.

## Scripted opponent calibration

On no-red single hands, each candidate played against three copies of one opponent on the same 64 independent opening deals (seeds 4,100,000 through 4,100,063), once from every seat. Each row covers 256 hands. The 95% intervals resample deals with all four seats kept together. Reported points are the candidate’s final score minus its starting score.

| Candidate | Opponents | Mean net points per hand | 95% interval | Win rate |
|---|---|---:|---:|---:|
| Medium | Easy | +749 | +432 to +1,072 | 11.7% |
| Hard | Medium | +1,496 | +1,036 to +1,941 | 29.3% |
| Hard | Easy | +2,215 | +1,764 to +2,665 | 33.6% |

These matchups support the difficulty ordering for this rule set. They provide three fixed targets for measuring learner progress. A distinct research question is whether scheduling those opponents accelerates learning. Compare the tiered preset to a constant mixture and to hard-only training, with matched seeds, action budgets and hard-opponent evaluation deals. [Curriculum Learning, Bengio et al.](https://icml.cc/2009/papers/119.pdf)

The tiered preset also completed 100 PPO updates from scratch with seed 42 (812 hands, 63,242 training actions). On 32 held-out deals rotated through four seats, its final policy averaged −179, −659 and −1,763 net points per hand against easy, medium and hard respectively. It won one hand each against easy and medium, and zero against hard. On the identical hard-table deals the earlier reference run averaged −1,739. The paired difference for the tiered preset was −24 points, with a 95% deal-bootstrap interval from −530 to +466. This single-training-seed pilot supports reporting each difficulty separately; a hard-table training advantage remains unestablished.

## Laptop pilot and transfer to a GPU

On the Inspiron, the bundled hard bot generated 16,654 visible decisions over 256 single hands. The 64-wide clone trained for five epochs with 231 demonstration games for fitting and 25 for validation. Held-out action accuracy was 64.3%. PPO then initialized from that clone, used the scripted-opponent curriculum with seed 42 and a frozen-reference KL coefficient of 0.05, and completed 100 updates on the native Windows CPU. The run collected 59,948 table actions, 14,821 learner decisions and 794 hands. About six minutes elapsed from writing the run configuration to the final checkpoint, with a compilation cache and other verification processes active. This time includes periodic development evaluations and excludes demonstration collection, cloning and the independent exam.

All three final policies faced three hard opponents on the same 32 held-out opening deals, with four seats per deal. Uncertainty intervals use 2,000 bootstrap resamples of the seat-averaged deals. These are results from one training seed.

| Policy | Mean net points per hand | 95% interval | Hands won out of 128 | Deal-in rate |
|---|---:|---:|---:|---:|
| Scratch PPO, 100 updates | −1,763 | −2,167 to −1,380 | 0 | 28.9% |
| Hard-bot clone | −1,324 | −1,795 to −899 | 5 | 21.9% |
| Clone followed by 100 PPO updates | −1,544 | −1,970 to −1,129 | 3 | 18.8% |

The paired effect of fine-tuning relative to the clone was −220 points per hand (95% interval −660 to +223). The fine-tuned policy's difference relative to scratch was +220 (−246 to +698). The target of a positive expected score against hard remains open. For the next experiment, keep the clone as a fixed baseline, increase demonstration or PPO budgets separately, and repeat conditions with independent training seeds. Reserve a fresh block of deals for final testing after using this panel for development.

The BC checkpoint is `models/laptop-hard-bc.npz`, the resumable training run is `models/laptop-hard-pilot/`, and per-game scores and paired differences are in `results/laptop-hard-pilot/`. The comparison plot is `results/laptop-hard-progress.png`. These generated artifacts are local to the working copy. The same code also completed GPU PPO from scratch, PPO from the Windows clone, and continuation of a full Windows training checkpoint on the laptop's RTX 3050 under WSL2. Cluster-specific verification awaits an assignment. [GPU setup and Slurm commands](CLUSTER.md)

## Discard-focused pilot at PPO update 20

We collected 111,194 hard-bot decisions in 1,700 single hands and fit the shared discard scorer from 1,530 games with 170 held out. Epoch 9 of 12 had the lowest validation cross-entropy. On 7,875 held-out turns with multiple legal discards and no alternative action, its highest-probability move matched the teacher 94.9% of the time. Its probability mass on minimum-shanten moves averaged 98.3%, compared with the teacher choosing one 98.6% of the time.

From that exact clone, the mixed league and hard-only control each completed 20 PPO updates with training seed 42. The league collected 10,988 learner decisions in 664 hands (43,729 table actions). The control collected 10,913 in 672 hands (43,581 actions). Both used terminal net points, learning rate 0.0001, three epochs, and frozen-clone KL coefficient 0.05. In the league, opposing seats were independently 50% hard and 50% historical policies. The control always faced three hard bots.

On the separate selection panel (128 opening deals starting at seed 8,410,000), the mixed run's advantage over hard-only was +96 points per hand, with a paired 95% interval of −76 to +278. We retained the mixed league for opponent diversity. The following confirmation panel used 256 new opening deals starting at seed 8,470,000, rotating the candidate through all four seats against three hard bots. Each row covers 1,024 hands. Reported policies sample legal actions.

| Policy | Net points per hand | 95% deal-bootstrap interval | Hand win rate | Deal-in rate |
|---|---:|---:|---:|---:|
| Previous agent at 9,500 updates | −1,225 | −1,418 to −1,038 | 3.0% | 16.0% |
| New behavior clone | −88 | −248 to +68 | 18.8% | 14.3% |
| New hard-only control at 20 updates | −154 | −316 to +9 | 18.4% | 14.0% |
| New mixed league at 20 updates | −112.5 | −283 to +73 | 19.5% | 14.1% |

Relative to the previous agent, the mixed policy gained +1,113 points per hand (paired 95% interval +890 to +1,354). The clone already captured most of this gain. The mixed policy's paired differences relative to the clone and the hard-only control were −24 (−184 to +151) and +41 (−106 to +200), respectively. This single training seed establishes a stronger checkpoint against hard. A positive advantage over hard and an incremental gain from PPO remain open questions. Both the demonstration budget and architecture changed, so this comparison cannot identify their individual contributions.

Per-game records, summaries and paired intervals are in `results/discard-selection/` and `results/discard-exam/`. The fixed pilot policies are saved as `update-0020.npz` in each run directory. `results/discard-progress.png` shows the development curves. Use new deals and multiple training seeds for subsequent paper claims. [Commands and metric definitions](TRAINING_GUIDE.md#discard-focused-experiment)

### What happened after 10,000 updates?

The earlier flat policy accepted all 12 legal wins it saw in a 512-hand hard-table exam after 9,500 updates. It rarely reached a winning opportunity. On 1,201 held-out multi-discard turns, the teacher chose a minimum-shanten discard 98.4% of the time. The flat clone and flat PPO policy assigned those discards 64.3% and 64.0% probability. This motivated scoring the alternatives explicitly. The structured clone's later 98.3% probability mass came from a larger, different held-out set. [Structured-clone measurements](#discard-focused-pilot-at-ppo-update-20)

The structured league reached 333,024 training hands and 21.74 million table actions at seed 42. On 512 fresh openings, update 10,000 gained +28.0 points per hand over update 20 (paired 95% interval −90.6 to +149.6). On the earlier common 256-deal panel, the final agent gained +65.7 over its own clone (−81.9 to +203.4) and +1,202.5 over the flat agent trained for 9,500 updates (+984.8 to +1,416.1). This localized the large system improvement to the change in starting policy and representation. The incremental benefit of extending that particular PPO run remained uncertain. [Fresh paired panel](../results/discard-10000-audit/fresh-pair.csv) · [Common panel](../results/discard-10000-audit/matched-pairs.csv)

## Teacher penalty comparison at update 460

Both policies started from the same behavior clone with training seed 42. Weakening the penalty immediately from 0.05 to 0.005 cost 232.8 points per hand at update 20 (paired 95% interval −422.5 to −66.9). A gradual schedule gained 142.6 over the fixed 0.05 control at update 80 (+2.7 to +287.5). At the planned 460-update comparison on 512 matched deals its advantage was +32.0 (−102.0 to +162.9). The scheduled policy gained +149.9 over its own update 80 on that panel (+18.3 to +272.0). The final comparison left the benefit attributable to the schedule unresolved. [Immediate reduction](../results/discard-league-kl-0020/paired.csv) · [Update 80](../results/discard-league-kl-0080/paired.csv) · [Matched control](../results/discard-league-kl-0460/control/paired.csv) · [Within-run progress](../results/discard-league-kl-0460/progress/paired.csv)

### Discard-only turns and other decisions

Two observations motivated this exam. First, on 2,048 hands per candidate the scheduled PPO policy won less often than the original hard bot (18.6% versus 20.2%), dealt in less often (13.5% versus 14.8%) and gained more points in the hands it won (6,434 versus 5,695). Second, on held-out demonstration positions with a legal choice, the teacher called pon on 14.4% of 716 opportunities while PPO assigned pon a mean probability of 9.8%. For chi the figures were 2.5% and 5.3% over 1,209 opportunities. Both essentially always declared riichi when offered among 229 opportunities. These frequencies describe behavior. The swap below tested its combined effect on points. [Game records](../results/discard-league-kl-0460/progress/games.csv) · [Demonstration data](../data/discard-hard-1700.npz)

We swapped the scheduled update-460 PPO policy and its original clone between decision families. A discard-only turn permits only tile discards, including tsumogiri. The other controller handles every turn that permits a call, declaration, win or other action. Four candidates played the same 512 deals in four seats against hard (8,192 hands total). Relative to full PPO, using PPO for discard-only turns and the clone elsewhere changed net points by +6.5 per hand (paired 95% interval −41.9 to +56.2). The reverse hybrid changed them by +2.1 (−105.5 to +107.7). We retained the full actor. These aggregate comparisons leave the value of changing an individual decision such as pon or riichi open. [Hybrid paired results](../results/hybrid-0460/paired.csv) · [Routing code](../scripts/evaluate_hybrids.py)

## Pre-tenpai ukeire comparison

In a warmed Windows CPU simulation benchmark, four concurrent games with one neural seat and three hard opponents processed the same 4,487 table actions in 64 hands. The existing encoder took 7.28 seconds (617 actions/s) and the ukeire encoder took 8.64 seconds (519 actions/s). This single timing sample excludes compilation and PPO optimization. Training includes a different opponent mix and periodic evaluations.

In a separate four-table timing test, both devices resumed copies of the same ukeire checkpoint at update 460. Excluding the first update on each device, the median over updates 462–464 was 4.97 seconds per PPO update (465 rollout table actions/s) on Windows CPU and 6.52 seconds (343 actions/s) on the RTX 3050 under WSL2. Update timings exclude periodic evaluation and checkpoint writes. This supports using the laptop CPU at this batch size. Larger batches and the UCSB hardware require their own timings. [CPU training log](../models/ukeire-seed42-cpu/training.csv) · [Laptop GPU training log](../models/verified-ukeire-gpu-timing/training.csv)

The original clone's validation set contains 7,875 discard-only decisions with multiple legal choices. Of these, 5,845 have at least two minimum-shanten options before tenpai with different improving-draw counts. On these states, the seed-42 fixed-penalty control at update 460 assigned 58.7% probability on average to the widest minimum-shanten choices. Use this as a behavioral reference alongside the paired score test.

On 1,024 matched deals beginning at 14,800,000, the seed-42 ukeire agent at update 460 gained +16.8 points per hand over the fixed-0.05 control without ukeire (paired 95% interval −48.4 to +80.2). Continuing the ukeire run to update 800 gained +14.9 over its own update 460 (−50.2 to +80.9). Update 800 beat its original clone by +84.8 (+18.1 to +155.5) and differed from the original hard bot by +42.5 (−38.5 to +129.6). PPO improved on that clone on this panel. The matched input ablation and the extra 340 updates each had an uncertain effect. The next experiment tested the width preference directly in the scripted teacher. [Matched comparisons](../results/ukeire-seed42-0800-audit/comparisons.csv) · [Discard probabilities](../results/ukeire-seed42-0800-audit/discards.csv)

## Does a ukeire tie-break improve the hard bot?

At PPO update 800 the learned policy gave the widest minimum-shanten discards 59.1% probability on 5,845 held-out pre-tenpai ties, compared with 58.9% at update 460 and 58.4% for the original clone. The next experiment intervenes directly on the scripted teacher before collecting new demonstrations.

`hard_ukeire` starts with the exact MahJax 0.3.3 hard-bot move, using the same random key. On a discard turn with no declared riichi, if that move is already a minimum-shanten discard and the minimum is above zero, it checks the visible count of unseen improving tile copies for each equally fast legal discard. It keeps the original action unless a strictly wider option exists. Among widest alternatives it uses the hard bot's outside-tile priority. Tsumogiri uses the actual drawn tile. On open hands only regular-hand shanten applies. Calls, wins, riichi, tenpai choices and reactions to a declared riichi follow the original bot at the same state. Later decisions can differ because a changed discard changes the game.

Run this command once from PowerShell. The primary comparison uses 1,024 deals starting at seed 18,000,000 in four-player no-red single-hand Mahjong. Each candidate faces three original hard bots from every seat on each deal (4,096 hands per candidate). The separate smoke-test deal block starts at 18,330,000.

```powershell
Set-Location 'C:\Projects\Mahjong RL'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_COMPILATION_CACHE_DIR = Join-Path $PWD 'models/.jax-test-cache'
.\.venv\Scripts\python.exe -u -m scripts.evaluate_agents hard_ukeire --compare hard --against hard --deals 1024 --seed 18000000 --workers 4 --output results/hard-ukeire-teacher
```

The evaluator prints one summary after each candidate finishes. In `paired.csv`, the primary endpoint is `paired_net_points` (variant minus original, Mahjong points per hand). The 95% interval resamples whole deals, grouping their four seat rotations. In `summary.csv`, check hand-win rate, deal-in rate and `ukeire_overrides_per_hand` for the variant to see how often it actually changed its discard. The individual outcomes are in `games.csv`.

If the paired interval lies entirely above zero, generate new demonstrations from the variant and compare the resulting clone against the original clone on separate deals before PPO. If it spans zero, report the range of plausible effects and retain update 800 as the learned benchmark. If it lies below zero, examine the hand scores and deal-ins where the wider discard cost points. A wider draw alone cannot establish a stronger teacher.

### Teacher result and the clone transfer test

On the planned 1,024 deals, the ukeire teacher averaged +152.3 net points per hand and the original hard bot averaged −66.4. The paired gain was +218.7 (95% deal-bootstrap interval +109.8 to +327.5). The variant changed 2.73 discards per hand, won 24.80% of hands versus 19.97%, and dealt in on 13.53% versus 14.18%. These results concern the scripted teacher against three hard bots in single-hand no-red games.

The follow-up trains a clone from 1,700 games of teacher self-play with the same demonstration budget, game seeds, training seed, network width and epoch budget as the original clone. Enable the ukeire input for both collection and fitting. The primary comparison tests the combined change in teacher and input feature. A separate hard-teacher clone with the same ukeire input would isolate the teacher effect. Reserve deals 18,200,000 through 18,201,023 for the clone comparison. Run each line after the previous one succeeds.

```powershell
Set-Location 'C:\Projects\Mahjong RL'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_COMPILATION_CACHE_DIR = Join-Path $PWD 'models/.jax-test-cache'
$py = '.\.venv\Scripts\python.exe'
& $py -m scripts.collect_data --config configs/discard_bc.yaml --set ukeire=true --teacher hard_ukeire --games 1700 --output data/ukeire-teacher-1700.npz
& $py -m scripts.train_bc --config configs/discard_bc.yaml --set ukeire=true --data data/ukeire-teacher-1700.npz --output models/ukeire-teacher-bc.npz
& $py -m scripts.evaluate_agents models/ukeire-teacher-bc.npz --compare models/discard-bc.npz hard_ukeire --against hard --deals 1024 --seed 18200000 --workers 4 --output results/ukeire-teacher-clone
```

Use the paired difference relative to the original clone to judge transfer and the difference relative to the scripted teacher to measure the remaining imitation gap.

The completed transfer test covered all 1,024 planned deals from all four seats. The new clone averaged +173.1 net points per hand against three hard bots (95% deal-bootstrap interval +58.7 to +290.5), won 24.61% of hands and dealt in on 13.35%. Its paired gain over the original clone was +215.5 points per hand (+84.7 to +341.9). Its paired difference from the scripted ukeire teacher was −69.7 (−191.1 to +52.8). The comparison supports transfer of playing strength for this fitted clone and ruleset. Teacher parity and the separate contributions of demonstration policy and input features remain open.

The next comparison uses the frozen new clone as the control for 460 PPO updates with training seed 42, the existing mixed league, and fixed teacher KL weight 0.05. Evaluate the final checkpoint and the frozen clone against three hard bots on 1,024 new deals beginning at 18,500,000. The primary endpoint is the paired difference in net points per hand.

The seed-42 run completed 460 updates, 15,760 training hands and 1,000,632 table actions. On all 1,024 planned deals, rotated across four seats against three hard bots, PPO averaged +264.2 net points per hand and its frozen starting clone averaged +270.8. The paired difference was −6.6 points per hand (95% deal-bootstrap interval −95.6 to +79.7). PPO won 25.32% of hands and dealt in on 13.21%, compared with 25.07% and 12.57% for the clone. Both checkpoints scored positively on this panel. The extra training produced no measurable gain over the starting clone for this seed and budget.

### Control for the teacher and the ukeire input

Run the control from the repository root in Windows PowerShell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_ukeire_bc_control.ps1
```

The launcher trains one new clone from the 111,194 original hard-bot decisions in `data/discard-hard-1700.npz`. It computes ukeire from the archived public discard features and discard-turn flag with the same function used during play. All original labels and game IDs are reused. As with the stronger teacher's clone, seed 57 assigns 1,530 games to training and 170 to validation. Both students use width 64, minibatches of 128, Adam at 0.001 and the epoch with the lowest validation loss over 12 epochs. The two teachers played the same opening seeds, but generated different trajectories and numbers of decisions.

The new checkpoint is `models/hard-teacher-ukeire-input-bc.npz`. All three clones face three original hard bots on 1,024 deals beginning at seed 19,000,000, rotated through four seats. The output directory is `results/ukeire-bc-control`. To repeat or resume the evaluation after the checkpoint exists, append `-EvaluateOnly` to the command.

In `paired.csv` both differences are **new control minus reference**, in net points per hand. The primary reference is `models/ukeire-teacher-bc.npz`: a wholly negative 95% deal-bootstrap interval supports an advantage for the stronger teacher with identical student features. The secondary reference is `models/discard-bc.npz`: a wholly positive interval supports a benefit from supplying ukeire with original hard-bot labels. An interval spanning zero leaves that comparison inconclusive. These comparisons concern one training seed and single-hand play.

The completed control used the archived hard-bot decisions, with epoch 9 selected on the 170 validation games. All three clones played all 1,024 planned deals from each seat. With ukeire available to both students, the stronger-teacher clone gained 233.5 points per hand over the hard-teacher control (paired 95% deal-bootstrap interval +111.6 to +362.0). Their win rates were 25.29% and 19.95%, and their deal-in rates were 13.53% and 13.50%. On the original hard-bot demonstrations, adding the ukeire input changed mean score by −4.8 points per hand (−57.4 to +47.3). These intervals measure deal variability for the fitted policies. A clone trained on the stronger teacher's demonstrations without the explicit feature would complete the two-by-two comparison.

### Stronger-teacher clone without explicit ukeire

The fourth clone uses the same 105,850 decisions, legal masks, demonstration actions and game IDs from `data/ukeire-teacher-1700.npz` as the stronger-teacher clone. The student receives the original structured discard inputs, including shanten and public tile counts. Its encoder omits the explicit pre-tenpai improving-copy counts during both fitting and play. Training seed 57, the 1,530/170 game split, width 64, optimizer, 12-epoch budget and best-validation-loss selection rule match the stronger-teacher clone. Each student selects its own epoch under that rule.

Run from a fresh Windows PowerShell window:

```powershell
Set-Location 'C:\Projects\Mahjong RL'
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_ukeire_bc_control.ps1 -StrongerTeacherWithoutUkeire
```

The launcher fits one checkpoint (`models/ukeire-teacher-no-ukeire-input-bc.npz`) and evaluates all four frozen clones against three original hard bots on the same 1,024 new single-hand no-red deals beginning at seed 20,000,000. Each clone plays from all four seats. If the checkpoint already exists, append `-EvaluateOnly` to repeat evaluation without refitting.

The primary row in `results/ukeire-bc-fourth-cell/paired.csv` compares the new clone against `models/ukeire-teacher-bc.npz`. The sign is **without explicit ukeire minus with explicit ukeire**, in points per hand. A 95% deal-bootstrap interval entirely below zero favors supplying the count; one entirely above zero favors withholding it. An interval crossing zero leaves the direction unresolved. The secondary comparison against `models/discard-bc.npz` isolates the teacher change among students without the explicit count. The comparison to `models/hard-teacher-ukeire-input-bc.npz` changes both factors and is descriptive. These intervals describe variability over deals for a single set of fitted checkpoints.

The fourth clone selected epoch 8 on the same 170 validation games with the explicit count disabled. On the complete 1,024-deal panel, the original-teacher clones averaged −87.2 points per hand without the input and −96.7 with it. The stronger-teacher clones averaged −129.0 without the input and +108.5 with it. The prespecified difference (without minus with) under the stronger teacher was −237.5 points per hand (paired 95% interval −366.3 to −111.2). Changing teachers among students without the input gave −41.8 (−158.8 to +80.5).

As an exploratory interaction estimate, the feature benefit was 247.0 points per hand larger under the stronger teacher (95% interval +113.3 to +386.3). This subtracts the two within-teacher feature gains on each opening deal after averaging its four seats, then bootstraps 1,024 deals with replacement (2,000 samples, seed 123). The intervals quantify deal variability for the fitted models. Replication with independent training seeds would test whether this interaction generalizes across fits.

### Does PPO improve the stronger clone across training seeds?

Run this CPU experiment from a fresh PowerShell window. It trains seeds 43 and 44 sequentially from the same frozen ukeire teacher clone. The runner reads the settings of the completed seed-42 run, changes only the training seed and uses its exact 460-update budget, learning rate, opponent mixture, snapshot schedule and fixed 0.05 clone penalty. The additional probability measurements have no optimizer or random state. Seed 42 is rescored as a historical reference. The starting clone is scored once as the shared control.

```powershell
Set-Location 'C:\Projects\Mahjong RL'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_COMPILATION_CACHE_DIR = Join-Path $PWD 'models/.jax-test-cache'
.\.venv\Scripts\python.exe -u -m scripts.run_ppo_replication
```

Run the same command after interruption. Each new run saves under `models/ukeire-teacher-ppo-seed43` or `models/ukeire-teacher-ppo-seed44`. The runner verifies the configuration and frozen reference, resumes incomplete runs, skips completed training and reruns the final evaluation. Compare final checkpoints at update 460, regardless of the development scores.

All four policies play three original hard bots on the same 1,024 deals beginning at 21,000,000, rotating through all four seats. In `results/ukeire-ppo-replication/paired.csv`, the primary row `new_seed_mean` gives the average of seeds 43 and 44 minus the frozen clone in points per hand. The interval bootstraps whole deals with both seeds and all seat rotations kept together. Review both individual paired differences for consistency. An interval above zero supports a score gain for the average of these two fitted policies; an interval spanning zero leaves the gain unresolved. Seed 42 is excluded from that primary estimate. Two new fits give limited evidence about training-seed variability. The individual game records and win/deal-in summaries are in `games.csv` and `summary.csv`.

Each new run's `training.csv` logs `choice_count`, mean total variation distance (`update_choice_tv`), and the fraction of turns whose highest-probability action changes (`update_choice_top_changed`). These compare distributions before and after each entire PPO update on identical collected learner observations with two or more legal actions. Total variation runs from zero (identical distributions) to one (disjoint distributions).

The first 64 held-out deals supply the endpoint probe in `diagnostics.csv`. On each candidate's own multi-action turns, it compares the final policy and frozen clone on the same observation. It also compares that candidate's pre-action critic prediction against its eventual hand return, in units of 10,000 Mahjong points. Read RMSE alongside the zero-prediction RMSE, signed bias (prediction minus outcome) and explained variance. A negative explained variance means residuals vary more than outcomes. The clone's critic had no supervised return target during imitation. Probe averages weight decisions, so longer hands can contribute more; critic scores describe play against hard bots. Small policy movement or low explained variance can guide the next experiment, but neither establishes why playing strength changed.

Both new seeds reached update 460. On the 1,024 matched deals, seed 43 gained 46.1 points per hand over the frozen clone (95% deal-bootstrap interval −44.4 to +131.2), and seed 44 gained 54.9 (−32.0 to +142.5). Their prespecified mean gain was +50.5 (−21.5 to +119.5). The historical seed-42 checkpoint gained 56.8 on this panel and was excluded from that mean. The positive estimates warrant further evaluation; the primary interval still includes zero.

On genuine learner choices, an update changed the top action on 1.03% of turns for seed 43 and 0.96% for seed 44, weighted by each update's choice count. At the final held-out probe, those policies disagreed with the frozen clone's top action on 6.86% and 6.09% of choice turns. The critics explained 4.91% and 3.94% of realized return variance on their own choice turns, with RMSE slightly below predicting zero. These diagnostics establish policy movement and some predictive value; they do not identify a cause for the score results.

### Frozen PPO confirmation on 4,096 new deals

The primary question is whether the mean of the **two fixed update-460 policies** (training seeds 43 and 44) gains net Mahjong points per hand over their frozen starting clone. Evaluate exactly deals 22,000,000 through 22,004,095. All three candidates face three original hard bots on identical deals and play from each seat under single-hand no-red rules. This gives 16,384 hands per policy and 49,152 hands total. Seed 42 and the earlier 1,024-deal panel are excluded from the confirmation estimate.

```powershell
Set-Location 'C:\Projects\Mahjong RL'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_COMPILATION_CACHE_DIR = Join-Path $PWD 'models/.jax-test-cache'
.\.venv\Scripts\python.exe -u -m scripts.evaluate_ppo_confirmation
```

The runner checks each PPO checkpoint's training seed, update number, rules and frozen BC parameters before playing. It saves progress every 64 opening deals after all three policies finish the block. Rerun the same command after an interruption to reuse completed blocks. Checkpoint hashes bind saved blocks to the same policy files. Progress messages report completed deal counts. The runner writes final scores after the full panel finishes.

Read the `new_seed_mean` row of `results/ukeire-ppo-confirmation/paired.csv`. It uses equal policy weights within each deal and seat, subtracts the clone's score, and reports a 95% percentile interval from 2,000 whole-deal bootstrap samples. Both PPO arms and all four seat rotations stay together. An interval above zero supports a gain for this pair of policies on the fixed hard-bot benchmark; one below zero favors the clone. An interval spanning zero leaves the direction unresolved. The individual seed rows, `summary.csv` and `games.csv` provide secondary outcomes. This design improves precision over deals; generalization across training seeds remains a separate question.

All 49,152 planned hands were present. The frozen clone averaged +219.35 points per hand against three hard bots. Seed 43 averaged +272.20 (paired gain +52.85, 95% interval +8.37 to +97.83), and seed 44 averaged +241.60 (gain +22.25, −22.07 to +66.61). The prespecified equal-weight gain was +37.55 points per hand, with a 95% deal-bootstrap interval of +0.28 to +74.51. The lower endpoint is close to zero. This supports a modest incremental gain for the two fixed PPO policies on this benchmark, with substantial uncertainty about the magnitude and limited evidence across training seeds. Retain the existing PPO recipe as the control for the proposed return-estimation experiment.

### Research priorities after the frozen confirmation

This was the plan when the confirmation panel finished. The lambda test and the offline critic comparison have since finished. The [research roadmap](RESEARCH_ROADMAP.md) tracks their outcomes and lists the next online experiment.

These are proposed development experiments. Reserve the running confirmation panel for its original comparison. Use a separate development panel, then lock one candidate for a fresh seat-paired comparison. Report the gain over both the frozen starting clone and the existing PPO recipe. A gain over the clone alone cannot identify the contribution of a new PPO change.

1. **Test reliance on the critic.** Starting from the same ukeire clone, change only `gae_lambda` from 0.95 to 1.0. With complete learner-seat hands, terminal net points and gamma 1, the latter produces realized hand return minus the old state value as the advantage. At lambda 0.95 the direct coefficient of a terminal reward 15 learner transitions later is about 0.46; intermediate value predictions also contribute. Lambda 1 removes that bootstrapping bias and can increase variance. Compare at the same existing 460-update budget, recording actual hands, table actions and learner choices. Use the same training seeds and league schedule in both arms. The $\lambda=1$ variant also fits the critic to realized terminal returns, a coupled effect of the current trainer. [Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)

2. **Test a critic that sees the structured hand features.** Currently the actor uses a learned discard-candidate scorer with ukeire, while the value prediction is a linear head on the shared latent before candidate scoring. BC fits action labels only. Collect complete frozen-clone hands against the same training mixture; hold out whole opening deals. Fit two critic-only probes on the same outcomes and training rows: one using the shared latent, the other adding public summaries such as best legal post-discard shanten, widest ukeire among equally fast discards, wall remaining and opponent riichi. Include indicators for when a discard summary applies. Freeze the actor and its encoder in both probes. Compare RMSE and bias to zero and to a simple hand-phase baseline, stratifying the held-out analysis by early/late turn and threat. If the richer critic wins, test its warm start inside PPO with the current lambda; log any pretraining hands and give the control the same simulation budget. An offline prediction gain is only an intermediate endpoint. [Project actor and critic](../mahjong_rl/agents/neural_agent.py) · [Phasic Policy Gradient](https://proceedings.mlr.press/v139/cobbe21a.html)

3. **Test rollout size or training opposition, separately.** At roughly 34 completed hands per update there are far fewer independent outcomes than decision rows. Compare rollout lengths 512 and 2,048 with approximately one quarter as many updates for the larger rollout, fixed epochs and minibatch size, and actual hand/action counts reported. Match snapshot cadence and history age by experience, since the current pool rotates by update. Separately, if the target is exploitable weaknesses in the original hard bot, compare the current mixed league with three fixed hard seats from the same strong clone. Keep the hard table primary and the ukeire teacher or archived policies as secondary generalization checks. MahJax's published PPO experiment used 100M environment steps and evaluated rank against BC opponents; the upstream example samples actions from the shared policy across seats. Its batch sizes and hyperparameters belong to a different experiment. [MahJax paper, section IV-B](https://arxiv.org/html/2605.20577v1) · [Official training example](https://github.com/nissymori/mahjax/blob/main/examples/ppo_with_reg.py)

If the confirmation supports a positive gain, retain the current PPO recipe as the incumbent. If it is inconclusive, retain the clone and run the credit-assignment test. If it favors the clone, inspect early training and compare a discard-only PPO arm with the clone controlling all other decisions before considering more compute. After a return-estimator test and a targeted critic or batch intervention fail to give a repeatable gain, a distinct RL fallback is rollout-based policy improvement on difficult discard ties. Compare legal actions under common sampled hidden situations and continuation randomness consistent with the public history, then fit the policy to estimated action values or advantages. Account for rollout cost, reserve unseen deals and never expose hidden state to the deployable actor. As a secondary imitation experiment, compare more hard-ukeire teacher self-play labels with an equal label budget spent on states visited by the student and labeled by that teacher. [Meowjong](https://arxiv.org/abs/2202.12847) · [Rollout policy iteration](https://aaai.org/papers/icml03-057-reinforcement-learning-as-classification-leveraging-modern-classifiers/) · [DAgger](https://proceedings.mlr.press/v15/ross11a.html)

### Run the return-estimator and critic experiments

From a fresh PowerShell window run:

```powershell
Set-Location 'C:\Projects\Mahjong RL'
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_ppo_next_experiments.ps1
```

The launcher runs two CPU experiments sequentially. Append `-Stage Lambda` or `-Stage Critic` to run a stage alone. Repeating the command resumes checkpointed training and reuses completed evaluation or probe blocks.

1. **PPO with full-hand returns.** Fit seeds 43 and 44 from the frozen stronger clone, retaining their update-460 control configurations except for GAE lambda (1.0 instead of 0.95). The new checkpoints live under `models/ukeire-ppo-lambda1-seed43` and `models/ukeire-ppo-lambda1-seed44`. Compare both pairs of final policies and the clone against three hard bots on deals 23,000,000 through 23,004,095, with four seat rotations. Evaluation saves every 64 completed deals. In `results/ukeire-ppo-lambda/paired.csv`, the primary row is `lambda1_mean` versus `control_mean`. Its sign gives the change in points per hand due to the estimator recipe, averaging the two seed-matched effects. A wholly positive 95% deal-bootstrap interval favors lambda 1; a wholly negative interval favors the incumbent. An interval spanning zero warrants retaining 0.95 as the incumbent. Per-seed results and comparisons to the starting clone are secondary. The estimator change affects actor advantages and critic targets. Record actual hands and learner decisions even though the update budgets are matched.
2. **Public-information critic probe.** Freeze the starting clone and generate 1,280 no-red single-hand deals from seed 24,000,000, rotating seats. At each opposing seat use the original hard bot or the frozen clone with equal probability, matching the league's opening mixture. Fit on the first 1,024 deals and score on the last 256. Use only learner turns with multiple legal moves and predict final net points divided by 10,000. Compare zero, a wall-remaining linear baseline, ridge regression on the frozen 64-dimensional shared latent, and the same latent augmented with wall remaining, opposing riichi count, a legal-discard indicator, best shanten, widest improving-copy count and best live winning-tile count at minimum shanten. Both learned probes use the same rows, training-only standardization, intercept and fixed ridge penalty. In `results/ukeire-public-critic/paired.csv` positive `latent_minus_enriched_mse` means the enriched predictor reduced mean squared error. The interval resamples whole held-out deals. Bias, RMSE and explained variance overall and by phase/threat appear in `scores.csv`. Predictions and losses weight decisions equally. Probe blocks save every 32 deals. A credible reduction supports a subsequent matched PPO critic test; it cannot itself establish improved play.

Both lambda-1 arms reached update 460. On the full 81,920-hand panel, the seed-matched changes from lambda 0.95 to 1.0 were −71.2 and +14.1 points per hand for seeds 43 and 44, respectively. The prespecified equal-weight change was −28.5 (95% whole-deal bootstrap interval −62.2 to +5.2). Retain lambda 0.95. As a secondary comparison, those same two 0.95 checkpoints gained an average of +68.2 over the frozen clone on this fresh panel (+30.6 to +105.4). This adds evidence over deals for these fitted policies.

On 15,019 multi-action turns from 256 held-out deals, the enriched public critic reduced RMSE from 3,915 to 3,864 Mahjong points. Explained variance rose from 2.28% to 4.78%. The paired reduction in MSE was 0.00393 (95% interval 0.00229 to 0.00551, in squared units of 10,000 points). This motivated the online PPO comparison at lambda 0.95 reported below. Predicting absolute hand outcomes and ranking alternative discards remain separate questions.

An exploratory follow-up asked how much of that prediction gain came from hand quality beyond the stage of play. We refit the same ridge regression on progressively more columns of the saved probe inputs, with the same 1,024 fitting deals and 256 held-out deals. Using the 64 shared features alone gave RMSE of 3,915 points. Adding wall remaining, opposing riichi count and the legal-discard flag gave 3,899. Adding best legal shanten gave 3,875. Finally, adding widest ukeire and the best live wait count among minimum-shanten discards gave 3,864. To reproduce, use the first 64, 67, 68 and 70 columns of the archived feature matrix with `ridge_prediction`. These are incremental contributions in this ordering, measured on the original probe panel. The online comparison below tested all six inputs together. [Feature-group results and paired MSE intervals](../results/ukeire-public-critic/feature_groups.csv) · [Probe implementation](../scripts/run_public_critic_probe.py)

The four 460-update runs were close in experience.

| Training seed | GAE lambda | Hands | Table actions | Learner decisions |
|---|---:|---:|---:|---:|
| 43 | 0.95 | 15,780 | 997,584 | 250,228 |
| 43 | 1.0 | 15,772 | 996,131 | 249,755 |
| 44 | 0.95 | 15,644 | 997,950 | 250,210 |
| 44 | 1.0 | 15,648 | 998,508 | 250,348 |

To reproduce the secondary +68.17 comparison, average `control_43` and `control_44` net points within each deal and seat, subtract the corresponding `clone` score, average across seats and bootstrap the 4,096 deal differences using the project estimator. The primary estimator comparison is saved directly. [Per-game records](../results/ukeire-ppo-lambda/games.csv) · [Primary comparison](../results/ukeire-ppo-lambda/paired.csv) · [Critic scores](../results/ukeire-public-critic/scores.csv) · [Paired error reduction](../results/ukeire-public-critic/paired.csv)

## Online PPO with a richer public critic

**Question.** Does giving the value head direct access to public hand quality improve the final actor's points per hand against three original hard bots? The offline probe motivated this experiment. It reduced held-out RMSE by 51 points, but it never trained or played an actor.

| Setting | Matched design |
|---|---|
| Initialization | Same frozen `models/ukeire-teacher-bc.npz` in every run. The runner checks the frozen references in the actual checkpoints and checks for identical initial values and masked action distributions on two opening deals. |
| Change | Six zero-initialized weights add a linear term to the existing value prediction. The inputs are remaining wall / 70, count of opposing riichis, legal-discard indicator, minimum legal post-discard shanten, widest ukeire at that minimum, and best live wait count at that minimum. The respective scale divisors are 1, 3, 1, 8, 64 and 16. The four discard-dependent inputs are zero outside legal discard nodes. |
| Training | Start both new runs from the clone. Train seeds 43 and 44 for 460 PPO updates each. Reuse the original update-460 checkpoint at each matching seed as its control. Both arms use the same actor, net hand score / 10,000, gamma 1, GAE lambda 0.95, constant teacher KL coefficient 0.05, and a 50% hard / 25% recent / 25% older opponent mixture. No offline value fitting. |
| Development | Monitor the hard panel every 10 updates. The final comparison always uses update 460. Fixed-budget runs can collect different amounts of experience as their policies diverge. |
| Final panel | Evaluate the two new actors, both controls and the frozen clone against three hard bots on deals 25,000,000 through 25,004,095 inclusive, rotating each candidate through all four seats. This totals 16,384 hands per policy and 81,920 across the five. |

Run this from PowerShell on the machine with the original checkpoints. The same command resumes interrupted training and reuses finished evaluation blocks. Each new training run has a separate model directory. The experiment reads the existing controls.

```powershell
Set-Location 'C:\Projects\Mahjong RL'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_COMPILATION_CACHE_DIR = Join-Path $PWD 'models/.jax-test-cache'
.\.venv\Scripts\python.exe -u -m scripts.run_critic_comparison
```

Add `--check-only` to verify the inputs and exit before training. During training look for `public_value_weight_norm` in each new run's `training.csv`. A positive norm shows that the new critic weights moved. The runner retains its latest checkpoint under `models/ukeire-ppo-public-critic-seed43/` and the corresponding seed-44 directory. During final evaluation it saves one block after every 64 complete deals across all five policies.

**Primary endpoint.** In `results/ukeire-ppo-public-critic/paired.csv`, read the row with policy `public_critic_mean` and reference `control_mean`. Within each deal and seat, compute enriched minus original PPO at the same training seed and average the two differences. Average across the four seats. Bootstrap whole deals for the 95% interval. Positive points favor the new critic. If the interval lies above zero, pursue a replication with new training seeds. If it lies below zero, retain the original. If it includes zero, keep the original as the benchmark and report the uncertainty. This interval measures variation across deals for these two fitted pairs. It cannot quantify training-seed variability.

**Secondary outcomes.** Use the per-seed rows in `paired.csv` to see whether both fits moved in the same direction. Compare each new actor with the clone there too. `summary.csv` reports net points, win rate and deal-in rate. `critic.csv` compares each frozen policy's value to its own realized hand score on learner turns with two or more legal actions, reporting choice count, RMSE in points, signed prediction bias, explained variance and the RMSE of predicting zero. A positive bias means the critic overestimated the learner's score. These diagnostics are decision-weighted, and different actors may visit different states. `training_budget.csv` reports actual hands, table actions, learner decisions and multi-action choices. `games.csv` contains the individual seat results and value-error totals. A reduction in prediction error alone is insufficient grounds to adopt the new actor.

### Online critic results

Both new runs reached update 460. Each of the five frozen policies played 16,384 hands against three hard bots on the same 4,096 deals in all four seats. All 64 evaluation blocks identify the expected checkpoints. Training exposure was close across the four PPO fits, ranging from 250,181 to 250,418 learner decisions. The new input weights moved from zero in both runs. [Training budgets](../results/ukeire-ppo-public-critic/training_budget.csv)

| Training seed | Original PPO, net points/hand | Enriched PPO, net points/hand | Enriched minus original, paired 95% interval |
|---|---:|---:|---:|
| 43 | +332.0 | +311.8 | −20.3 [−62.4, +23.6] |
| 44 | +284.0 | +292.9 | +8.9 [−41.5, +59.3] |
| Equal-weight mean (primary) | +308.0 | +302.3 | **−5.7 [−38.1, +29.3]** |

**Decision.** Retain the original critic. The observed effects differed in direction, and the interval for their mean includes both a gain and a loss. For context, the clone scored +266.6 points per hand. A secondary calculation from the same hand records puts original PPO at +41.4 over the clone (+3.5 to +79.4) and enriched PPO at +35.7 (−2.8 to +73.2). All intervals resample opening deals and describe these fitted policies. [Paired results](../results/ukeire-ppo-public-critic/paired.csv) · [Game records](../results/ukeire-ppo-public-critic/games.csv)

**Value predictions.** On seed 43, choice-turn explained variance rose from 3.19% to 4.10% and RMSE fell from 3,989 to 3,965 points. On seed 44, explained variance rose from 2.82% to 3.79% and RMSE fell from 4,054 to 4,005. Both enriched critics underestimated realized returns on average, by 550 and 508 points respectively. Each critic saw the states reached by its own actor. Even a constant zero prediction had a lower RMSE on both enriched actors' trajectories, so the raw RMSE reductions alone cannot isolate the contribution of the features. [Critic diagnostics](../results/ukeire-ppo-public-critic/critic.csv)

**Exploratory observation.** Both enriched actors dealt in less often and won slightly more often. Their mean net points on hands they won also fell, from 5,448 to 5,346 for seed 43 and from 5,550 to 5,424 for seed 44. Different policies won different hands. This motivates testing the point trade-off between individual discard choices, without attributing the pattern to a particular discard or call. [Policy summaries](../results/ukeire-ppo-public-critic/summary.csv) · [Game records](../results/ukeire-ppo-public-critic/games.csv)

## Paired discard rollouts with frozen seed-43 PPO

**Question.** At a discard decision, can public information identify a higher-scoring alternative to the move sampled by our update-460 agent when both tiles leave it equally close to tenpai? Use the bundled seed-43 checkpoint, three original hard bots, `no_red_4p` single hands and net Mahjong points at settlement. The only model fitted here is a small linear discard scorer. The PPO parameters stay frozen throughout.

| Stage | Fresh opening deals | What happens |
|---|---|---|
| Fit the scorer | 26,000,000–26,000,767 (768) | One rotating learner seat per deal. From one eligible position, play every distinct minimum-shanten discard to settlement four times. |
| Test individual choices | 26,000,768–26,001,279 (512) | Freeze the scorer. On new positions, evaluate every candidate with eight continuations and score the public choice against the original sampled move. |
| Test complete hands | 26,001,280–26,003,327 (2,048) | Play both policies from each opening in all four seats, for 16,384 hands total. The variant may apply the tie-break at every eligible turn. |

**Choosing a position.** Before play, randomly select a minimum prefix length of 0, 16, 32 or 48 table actions. Stop at the first eligible decision after that threshold. Eligibility requires a discard-only learner turn, an original sampled move at minimum legal shanten, and a second tile type tied at that minimum. This includes tenpai and positions under riichi pressure. Calls, riichi declarations, optional wins and choices to increase shanten follow the frozen policy. If the hand ends first, record the attempted deal and skip it in the position analysis. When an in-hand discard and tsumogiri represent the same tile type, preserve the incumbent's exact action for its own tile. For another tile with both encodings, use the in-hand discard. This pilot compares tile types.

**What is paired.** Fork the exact pre-action MahJax state, including concealed hands and the wall. Within each repetition all branches receive the same random keys by table-action index. After the forced move, the original agent plays all its subsequent turns against hard. Different repetitions vary the continuation randomness while keeping this deal's wall fixed. Independent opening deals provide variation in hidden hands and walls. A position's action estimates are conditional on its realized hidden state. Only seat-visible features enter the fitted scorer.

**What is fitted.** Center the candidate features and mean final scores within each fitting position. Fit a linear ridge regression with equal weight per position and fixed penalty 0.001. Candidate inputs describe ukeire, live waits, visible dora lost, safety against declared riichi, held and visible tile counts, tile rank, honors and the frozen policy's probability. Three interactions use remaining wall length. At decision time switch only if a legal tied discard has a strictly higher predicted score than the sampled move. The test deals determine neither weights nor thresholds.

**Decision rule.** The primary result is `public_gain` in `branch_effect.csv`, in points per eligible held-out position, including zero for unchanged choices. The independent playing-strength check is `match_effect.csv`, in points per complete hand, including hands with no intervention. Report paired 95% bootstrap intervals over whole opening deals. Require a positive lower bound on both comparisons before pursuing these labels as an auxiliary PPO target. An interval spanning zero leaves that comparison unresolved. Keep the original checkpoint as the benchmark in that case. A positive position result with an inconclusive or negative complete-game result warrants checking how frequently the rule intervenes and which positions it visits after its first switch.

The exploratory `same_wall_repeat_gain` chooses a discard using half the continuations, scores it on the other half and swaps halves. It measures repeatability on the **same hidden deal**. A positive result here alone can arise from information about this particular wall that a player cannot observe.

### Run the discard experiment

From a fresh Windows PowerShell window on the project laptop:

```powershell
Set-Location 'C:\Projects\Mahjong RL'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_COMPILATION_CACHE_DIR = Join-Path $PWD 'models/.jax-test-cache'
.\.venv\Scripts\python.exe -u -m scripts.run_discard_rollouts
```

The command runs all three stages. It saves completed 16-deal blocks under `results/discard-rollouts/blocks/`. Rerun the same command after an interruption. Use `--workers 2` to reduce concurrency on a busy laptop (default 4). `--smoke` uses separate deals and `results/discard-rollouts-smoke/` for a small end-to-end check.

Read `branch_effect.csv` and `match_effect.csv` together. `coverage.csv` counts attempted deals, eligible positions, distinct discards and simulated continuations. `test_choices.csv` has the original and selected move and their paired difference on each held-out position. `weights.csv` records the fitted coefficients. `match_summary.csv` reports wins, deal-ins and how often the tie-break intervened, and `games.csv` gives the seat-level results. The saved fit/test blocks contain each candidate's public feature vector and individual continuation scores. [Experiment runner](../scripts/run_discard_rollouts.py) · [Fork and scoring logic](../mahjong_rl/evaluation/discard_rollouts.py)

### Discard rollout results

The research run finished on December 2. The fitting set contained 639 eligible positions from 768 deals and 15,284 simulated continuations. The position test had 432 eligible positions from 512 different deals and 20,888 continuations. The complete-hand panel covered the remaining 2,048 openings in all four seats for both policies (16,384 hands). Each policy faced three original hard bots. Every saved block identified the same frozen seed-43 update-460 checkpoint.

| Comparison | Unit and population | Mean difference | Paired 95% interval |
|---|---|---:|---:|
| Public scorer’s choice minus original sampled discard | Points per eligible held-out position, including unchanged choices | −96.9 | −332.3 to +131.2 |
| Public scorer used throughout play minus original PPO | Points per complete hand, including hands with no switches | −544.4 | −643.9 to −446.9 |
| Choice informed by sampled outcomes on the same hidden wall, exploratory | Points per eligible held-out position | +975.5 | +740.3 to +1,243.8 |

| Policy on the complete-hand panel | Hands | Mean net points | Won hand | Dealt the winning discard |
|---|---:|---:|---:|---:|
| Frozen seed-43 PPO | 8,192 | +363.11 | 26.12% | 12.44% |
| Same PPO with the public discard scorer | 8,192 | −181.25 | 18.81% | 14.61% |

The scorer switched 68,126 of 93,480 eligible choices (72.9%). The single-position test held all subsequent decisions to the frozen policy. In complete games the scorer could switch repeatedly, changing which positions it later reached. These endpoints measure different interventions. The exploratory selector used sampled future outcomes from each particular hidden wall, information unavailable to a seated agent. Its positive result measures repeatability on that wall.

**Decision.** The two prespecified intervals both needed positive lower bounds. The position estimate was inconclusive and the complete-hand estimate showed a substantial loss. Keep the original PPO agent. This experiment supplies no support for feeding the current scorer’s labels into PPO. The mechanism of the loss remains open. The verified aggregate tables above are included in Git; detailed records are generated locally by the [runner](../scripts/run_discard_rollouts.py).

## Five fresh PPO training seeds

**Question.** If we start again from the same strong ukeire behavior clone, how often does a 460-update PPO run earn more points against hard bots, and how large is the average gain? The earlier +37.55 points/hand result came from seeds 43 and 44. Playing those policies on additional openings tightened our estimate of those two policies’ strength. This December 3 study trains five additional policies. The settings and endpoints below were chosen before running them.

| Design choice | Fixed setting |
|---|---|
| Starting weights | The frozen `bc` member of the bundled seed-43 update-460 archive. Each new run starts at update zero with those same weights, a fresh Adam optimizer and its own opponent history. A fresh checkout includes the source archive. |
| Independent runs | Training seeds **46, 47, 48, 49 and 50**. Each gets exactly **460 updates**. Keep every final policy, including any that score poorly during training. The original seeds 42–44 are historical context. |
| Training recipe | Original structured ukeire actor and original critic, four-player no-red single hands, terminal net points / 10,000. Per opposing seat: 50% hard, 25% recent snapshot, 25% older snapshot. γ = 1, GAE λ = 0.95, clone KL coefficient 0.05, learning rate 0.0001, at least 512 learner decisions per update. Development evaluation uses hard bots every 10 updates. |
| Fixed benchmark | The five endpoints and the frozen clone each face three original hard bots on opening seeds **27,000,000–27,004,095**, all four seats per deal. Each policy plays 16,384 hands, totaling **98,304 evaluation hands**. Policies sample legal moves using the standard evaluator. |

**Run from a fresh Windows PowerShell window.** This single invocation trains the five seeds sequentially and then evaluates them. Use the same command after an interruption. Each seed checkpoints every update. The evaluation saves a block once all six policies finish the same 64 openings.

```powershell
Set-Location 'C:\Projects\Mahjong RL'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_COMPILATION_CACHE_DIR = Join-Path $PWD 'models/.jax-test-cache'
.\.venv\Scripts\python.exe -u -m scripts.run_seed_reliability
```

**Primary estimate.** Subtract the clone’s points from PPO’s on the same deal and seat, average the four rotations, then average across openings and weight each of the five training seeds equally. The primary 95% interval independently resamples five training seeds and 4,096 opening deals with replacement, keeping the same sampled openings for all sampled policies (5,000 replicates, RNG seed 20261203). The report also gives the deal-only 95% interval conditional on these five fitted policies. With five fits the seed-and-deal interval is approximate. [Crossed bootstrap method](https://arxiv.org/abs/0712.1111)

**Interpretation.** A primary interval entirely above zero supports an average improvement for the recipe on this benchmark. An interval spanning zero leaves the average gain unresolved; an interval entirely below zero favors the clone. Always show all five per-seed estimates, their deal-only intervals and the count with positive point estimates (ties count separately from gains). For example, a positive mean with several losing seeds would support an average gain while warning that an individual run can lose strength. Five observed signs give only a coarse picture of repeatability. This study conditions on one clone, one opponent benchmark and single-hand scoring.

**Where to look.** The final line starts with `Study complete`. In `results/ukeire-ppo-seed-reliability/`, `reliability.csv` holds the primary mean, both intervals, the positive count and the standard deviation of seed-level gains. `per_seed.csv` gives the five paired comparisons. `summary.csv` and `games.csv` supply absolute points, wins, deal-ins and hand records. The checkpoints and training logs are in `models/ukeire-ppo-seed-reliability/seed-46/` through `seed-50/`. During training, check the active seed’s `training.csv` for actual games, table actions and learner decisions. The fixed count of updates can produce slightly different amounts of experience. [Experiment runner](../scripts/run_seed_reliability.py)

### Five-seed results

All five seeds reached update 460 from the same frozen clone. Each fit collected 250,160–250,554 learner decisions in 15,664–15,832 training hands. All 64 evaluation blocks matched the archived checkpoint hashes. The clone and each endpoint played all 4,096 openings in all four seats against three original hard bots, yielding 98,304 evaluation hands. The per-seed and aggregate estimates below were reproduced from the hand records.

| Training seed | Net points/hand against hard | Gain over clone | Paired 95% interval over deals |
|---|---:|---:|---:|
| Frozen clone | +273.25 | Reference | |
| 46 | +297.13 | +23.87 | −22.02 to +70.19 |
| 47 | +315.77 | +42.51 | −5.64 to +89.76 |
| 48 | +329.15 | +55.90 | +9.92 to +100.78 |
| 49 | +305.21 | +31.96 | −8.64 to +73.77 |
| 50 | +303.84 | +30.58 | −13.04 to +74.82 |
| Equal-weight PPO mean | +310.22 | **+36.96** | +3.16 to +71.25 |

**Primary result.** The prespecified 95% interval resampling both training seeds and opening deals was **−1.09 to +75.44 points per hand**. All five point estimates were positive, with a sample standard deviation of 12.51 points/hand. The observed mean closely matches the earlier +37.55 from seeds 43–44 on a separate panel. For these five frozen policies, resampling only deals supports a positive mean. For the training recipe across future fits, the primary interval still admits a small loss. Five fits do not establish a probability that the next fit will improve. [Earlier confirmation](#frozen-ppo-confirmation-on-4096-new-deals)

**Playing behavior.** PPO won 26.23% of hands on average versus 25.45% for the clone and dealt in on 13.11% versus 13.32%. These are descriptive rates. The prespecified endpoint is net points per hand. The study compared each policy to the clone and did not test whether seed 48, the largest observed gain, should replace the seed-43 benchmark.

**Decision.** Retain the PPO recipe as the control. The next evaluation can use all five frozen endpoints and the clone against three ukeire-aware hard bots on a fresh matched panel. That changes the opposing policy and tests whether the incremental gain carries over without spending another PPO update.

## Frozen PPO transfer to ukeire-aware opponents

**Question.** Does the PPO gain over the starting behavior clone carry over when all three opposing seats use `hard_ukeire`? This scripted teacher changes the original hard bot’s discard only when the hand is before tenpai, nobody has declared riichi and a strictly wider minimum-shanten discard exists. It generated the clone’s demonstrations. The five PPO runs subsequently trained in a league of original hard bots and historical learned policies.

**Fixed design.** Use the same clone and all five frozen update-460 policies from training seeds 46–50. The runner verifies their SHA-256 hashes from the completed hard-bot study before play. The new panel uses opening seeds **28,000,000–28,004,095**, `no_red_4p` single hands, stochastic legal actions and all four seat rotations. Each policy plays 16,384 hands against three ukeire-aware bots. All six policies together play **98,304 hands**. The model weights stay frozen throughout.

**Run or resume on the project laptop** from a fresh PowerShell window:

```powershell
Set-Location 'C:\Projects\Mahjong RL'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_COMPILATION_CACHE_DIR = Join-Path $PWD 'models/.jax-test-cache'
.\.venv\Scripts\python.exe -u -m scripts.evaluate_ukeire_transfer
```

The five-seed run already produced the six inputs on this laptop. On a different machine, copy `models/ukeire-ppo-seed-reliability/starting-clone.npz` and `seed-46/latest.npz` through `seed-50/latest.npz` under that same parent. Add `--check-only` to the command to verify the archives and exit. The full run saves progress after all six policies complete each block of 64 opening deals. After an interruption, the same command reuses completed blocks.

**Primary endpoint and decision.** Compute PPO minus clone in net Mahjong points per hand on the same deal and seat. Average the four rotations, then weight each opening and each training seed equally. As in the previous study, the primary 95% interval resamples both training seeds and opening deals (5,000 replicates). An interval above zero supports transfer of the average PPO gain to this table. One below zero favors the clone. One spanning zero leaves transfer across fits unresolved. With five training seeds, the interval is approximate. The deal-only interval separately describes these five saved policies. All five individual gains are reported. A positive relative gain can occur even if both agents lose points against these opponents; read the absolute scores alongside the paired result.

**Outputs.** After `Transfer evaluation complete`, read `results/ukeire-ppo-opponent-transfer/transfer.csv` for the mean, both intervals and the number of positive seeds. `per_seed.csv` contains individual gains and deal-only intervals. `summary.csv` reports absolute scores, wins, deal-ins and the number of discards the three opponents actually changed per hand (`opponent_ukeire_overrides_per_hand`). `games.csv` has the seat-level records. The previous **+36.96** against original hard bots is context from different openings. The current paired estimate measures PPO versus clone **within the ukeire-aware table**. [Previous results](#five-seed-results) · [Evaluation runner](../scripts/evaluate_ukeire_transfer.py)

### Ukeire opponent transfer results

All six frozen policies played the full 4,096 opening deals in each of four seats, totaling **98,304 hands**. All 64 saved blocks matched the checkpoint hashes and opponent specified in the protocol. The three scripted opponents changed 747,824 discards with their ukeire rule, or 7.61 per hand across the table. The PPO and clone seats made zero scripted overrides. The hand records reproduced every paired estimate and interval below.

| Focal policy | Net points/hand | Paired gain over clone | 95% interval over deals |
|---|---:|---:|---:|
| Frozen starting clone | −44.98 | Reference | |
| PPO seed 46 | −19.62 | +25.36 | −18.53 to +65.43 |
| PPO seed 47 | −33.96 | +11.02 | −35.27 to +55.40 |
| PPO seed 48 | +11.94 | +56.92 | +12.51 to +102.61 |
| PPO seed 49 | −18.89 | +26.09 | −15.15 to +67.20 |
| PPO seed 50 | −12.37 | +32.60 | −9.80 to +71.99 |
| Equal-weight PPO mean | **−14.58** | **+30.40** | **−2.27 to +62.05** |

**Primary result.** The 95% interval resampling training seeds and deals was **−6.16 to +67.51** points per hand. All five fitted policies had a positive paired estimate. They shared the same openings and clone, so these signs are correlated. Both the primary and the deal-only intervals include zero. The direction agrees with the +36.96 observed against the original hard bots on a different panel. The two panels did not pair openings across opponent lineups.

**Playing strength.** The five PPO policies won 22.59% of hands on average and dealt in on 15.38%. The clone won 21.99% and dealt in on 15.45%. Seed 48 was the only policy with a positive absolute point estimate. Its absolute score interval was −39.73 to +65.18. The study leaves open whether any PPO policy can reliably earn positive net points against this table.

**Optional future training comparison.** Keep the current PPO recipe as the control. Test changing the scripted half of the league to equal parts original hard and ukeire-aware hard. Each opposing seat would then independently draw 25% original hard, 25% ukeire-aware hard and 50% historical policies. Start from the same clone and match training seeds and the 460-update budget so the opponent mixture is the intervention. Evaluate both arms on the same fresh openings within each lineup. Use the ukeire-aware table for the primary comparison and the original hard table to check whether improved play comes at a cost there. The team’s immediate priority is [continuing seed 43 against the original hard-bot benchmark](DOWNTIME_TRAINING.md).

## Seed 43 after 10,300 PPO updates

The team continued the original seed-43 run from update 460 to update 10,300 with the same clone, reward, opponent mixture and PPO settings. The saved training history through update 460 matches the archived checkpoint. The continuation added 339,820 completed training hands and 5,350,618 learner decisions. Both endpoints therefore share the same pretraining and the same first 460 PPO updates.

The final scheduled check gave **+700** net points per hand. Each scheduled check reused the same 32 openings in four seats. The average of the first 100 scheduled scores after resuming was +344. The last 100 averaged +520. These observations can describe the training monitor. The test of improved play uses fresh deals.

The selected endpoint is where training stopped. The primary comparison is **update 10,300 minus update 460** in net points per single hand. A second comparison replaces the focal learner with the original MahJax hard bot. All three candidates face three original hard bots on the 4,096 openings previously reserved for the continuation, seeds 29,000,000 through 29,004,095, with each candidate in all four seats. The analysis averages the four paired differences per opening and bootstraps those 4,096 means (2,000 replicates). The uncertainty describes new openings for this training seed.

**Completed December 4.** All three policies covered all 4,096 openings in four seats, yielding 16,384 seat outcomes per policy. The 49,152 saved records reproduce the scores, win rates, deal-in rates and both paired score intervals.

| Focal policy against three original hard bots | Net points per hand | Hand win rate | Deal-in rate |
|---|---:|---:|---:|
| Original hard bot | −56.40 | 20.20% | 14.16% |
| PPO update 460 | +304.41 | 26.36% | 13.19% |
| PPO update 10,300 | **+368.28** | **26.71%** | **13.06%** |

Update 10,300 gained **+63.87 points per hand over update 460** (paired 95% interval **+12.47 to +115.58**) and **+424.68 over the original hard bot** (**+367.21 to +481.42**). The all-hard table can average below zero because unclaimed riichi deposits can remain on the table at single-hand termination. Against the original hard benchmark, update 10,300 is the team's new reference. This comparison establishes a gain over the full 9,840 additional updates for seed 43. It leaves the timing of that gain and reproducibility across long training runs open.

To reproduce the comparison, run `python -u -m scripts.evaluate_seed43_continuation` from the repository root in the project environment. The runner verifies the frozen checkpoint hashes and reuses complete blocks. The results are in `results/seed43-u10300-hard/paired.csv`, `summary.csv` and `games.csv`. [Team checkpoint and continuation instructions](DOWNTIME_TRAINING.md)

## Newest-snapshot self-play at update 460

Starting from the same ukeire teacher clone and training seed 43, the new PPO run assigned the newest frozen snapshot to all three opponent seats. The training log confirms that every opposing seat used the expected snapshot in all 460 updates (16,080 hands). The control used the existing 50% hard, 25% recent and 25% older mixture. Both policies retained the same teacher KL penalty.

Each candidate played three original hard bots on the same 4,096 fresh openings beginning at seed 31,000,000, from all four seats. Newest-only PPO averaged **+336.42** net points per hand, mixed PPO **+332.17**, and the starting clone **+275.18**. Newest-only minus mixed was **+4.25** points per hand (paired 95% interval **−45.69 to +56.02**). Newest-only minus clone was **+61.24** (**+13.40 to +109.91**). PPO improved on the clone with entirely learned opponents during this run. The comparison leaves the better opponent mixture unresolved at update 460. The update-10,300 mixed checkpoint remains the team's reference. [Paired results](../results/ukeire-recent-only-seed43-u0460/paired.csv)

## Newest-snapshot self-play at update 10,300

The December 4 continuation reached 10,300 PPO updates with seed 43. Across 364,264 training hands and 5,598,110 learner decisions, the opponent log records three copies of the newest frozen snapshot in every game. The starting policy and frozen KL reference came from the same ukeire teacher clone as the mixed league.

On fresh opening seeds 32,000,000 through 32,004,095, all three candidates played all four seats against three original MahJax hard bots. We verified all 49,152 seat outcomes and reproduced both paired 95% intervals by resampling whole opening deals.

| Focal policy | Net points per hand | Hand win rate | Deal-in rate |
|---|---:|---:|---:|
| Newest-only PPO at 10,300 | +415.23 | 26.52% | 12.35% |
| Mixed-league PPO at 10,300 | +388.65 | 27.33% | 12.87% |
| Newest-only PPO at 460 | +295.06 | 25.67% | 13.06% |

**Training recipe.** Newest-only minus mixed at 10,300 was **+26.57 points per hand** (paired 95% interval **−25.58 to +79.63**). This single-seed comparison leaves room for an advantage in either direction. Keep the mixed update-10,300 checkpoint as the team reference.

**Learning within self-play.** Newest-only at 10,300 minus its own update 460 was **+120.17 points per hand** (**+65.67 to +174.00**). The mixed league’s previously reported +63.87 improvement came from a different set of openings. The direct comparison of the two update-10,300 endpoints above answers which scored higher at equal training updates.

The frozen local endpoint is `models/ukeire-recent-only-seed43/update-10300.npz` (SHA-256 `92a2c35ad62df1288d74ede9b0dbd3770744545f40bffeffc8fd51001c70fc45`). [Paired differences](../results/ukeire-recent-only-seed43-u10300/paired.csv) · [Absolute scores](../results/ukeire-recent-only-seed43-u10300/summary.csv)

## Hard-only training at update 10,300

Starting from the same ukeire behavior clone with training seed 43, the learner faced three original MahJax hard bots in every training hand. The opponent log confirmed this for all 10,300 updates, totaling 346,092 hands, 5,601,649 learner decisions and 22,218,894 table actions. The mixed and newest-only endpoints had the same update budget and frozen teacher.

All four policies faced three original hard bots on fresh opening seeds 33,000,000 through 33,004,095. Each policy played all four seats per opening. The 65,536 seat outcomes reproduce the absolute scores and the three planned paired comparisons. Each interval below resamples 4,096 whole openings with 2,000 bootstrap replicates.

| Focal policy | Net points per hand | Hand win rate | Deal-in rate |
|---|---:|---:|---:|
| Hard-only PPO | +349.69 | 27.62% | 13.03% |
| Mixed-league PPO | +349.77 | 26.89% | 13.04% |
| Newest-only self-play PPO | +370.43 | 26.23% | 12.55% |
| Starting behavior clone | +241.20 | 25.05% | 13.28% |

| Comparison in points per hand | Paired difference | 95% interval over openings |
|---|---:|---:|
| Hard-only minus mixed (primary) | −0.09 | −50.81 to +46.36 |
| Hard-only minus newest-only | −20.74 | −75.72 to +29.07 |
| Hard-only minus clone | +108.49 | +55.20 to +158.31 |

Hard-only PPO won the most hands, while newest-only self-play earned the most points per hand. The paired score intervals leave the strongest recipe unresolved. Additional comparisons computed from the same saved hands give mixed minus clone **+108.58** (+60.74 to +158.12), newest-only minus clone **+129.23** (+77.14 to +179.91), and newest-only minus mixed **+20.65** (−30.14 to +71.12). These are individual deal intervals for the fixed seed-43 policies. Replication with independent training seeds would address how reliably these gains recur. Keep the mixed update-10,300 checkpoint as the team reference.

The frozen local hard-only endpoint is `models/ukeire-hard-only-seed43/update-10300.npz` (SHA-256 `f2511fe97ac9381b5a82e09f3ce2c9c9e69c71c4375f1fc51b7d1f7883094237`). [Planned paired differences](../results/ukeire-hard-only-seed43-u10300/paired.csv) · [Absolute scores](../results/ukeire-hard-only-seed43-u10300/summary.csv)

## Seed 43 after 11,300 PPO updates

The team resumed seed 43 from the update-10,300 checkpoint for another 1,000 updates, to update 11,300. The clone, reward, opponent mixture and PPO settings were unchanged. The saved training history through update 10,300 matches the archived checkpoint. The extension added 34,752 completed training hands and 542,583 learner decisions on a laptop CPU in about 41 minutes. The checkpoint is `models/ukeire-teacher-ppo-seed43-update11300.npz` (SHA-256 `cf9d7538…9023d4`).

On the development panel, the first 50 scheduled checks after resuming averaged +413 net points per hand and the last 50 averaged +518. These checks reuse 32 openings, so they describe the training monitor only.

The test compares update 11,300 with update 10,300 against three original hard bots on 4,096 new openings (evaluation seed 30,000,000), with each policy in all four seats. These openings differ from the panel used for the 10,300 section, so absolute scores in the two sections are not directly comparable. The paired difference uses the same openings for both policies.

**Completed December 5.** Both policies covered all 4,096 openings in four seats, yielding 16,384 seat outcomes per policy.

| Focal policy against three original hard bots | Net points per hand (95% interval) | Hand win rate | Deal-in rate |
|---|---:|---:|---:|
| PPO update 10,300 | +388.43 (+330.47 to +442.04) | 26.85% | 12.68% |
| PPO update 11,300 | **+421.53** (+365.43 to +478.35) | **28.28%** | **12.61%** |

Update 11,300 gained **+33.10 points per hand over update 10,300** (paired 95% interval **−16.55 to +81.47**). The interval includes zero, so the extra 1,000 updates did not produce a resolved improvement. Together with the smaller per-update gain from 460 to 10,300, this indicates that seed 43 has largely plateaued against the hard benchmark. Update 10,300 remains the reference for claims that need a significant result. Update 11,300 is the strongest checkpoint by point estimate. [Learning-curve figure](../report/figures/learning-curve.png)

To reproduce the comparison, run from the repository root in the project environment:

```
python -u -m scripts.evaluate_agents models/ukeire-teacher-ppo-seed43-update11300.npz --compare models/ukeire-teacher-ppo-seed43-update10300.npz --against hard --deals 4096 --seed 30000000 --workers 4 --output results/seed43-u11300-hard
```

The results are written to `results/seed43-u11300-hard/paired.csv`, `summary.csv` and `games.csv`. To regenerate the figure, run `python report/figures/plot_learning_curve.py`.

**Update, December 6.** The training-opponent comparison later evaluated the mixed update-10,300 policy on opening seeds 33,000,000–33,004,095, and the 26,000-update test below evaluated update 11,300 on the same openings. The per-opening scores agree with each other as closely as two policies from one run (correlation about 0.6), which confirms that both runs played the same deals. On that panel update 11,300 minus mixed update 10,300 was **+123.08** points per hand (paired 95% interval **+72.71 to +169.70**, 2,000 bootstrap resamples over openings). An inverse-variance average of the two panels gives about **+78.6** (**+44.1 to +113.0**), treating the panels as independent. This assumes the mixed policy in the comparison is the same file as `models/ukeire-teacher-ppo-seed43-update10300.npz`. The conclusion above is revised accordingly: the extension to 11,300 most likely improved the policy, and update 11,300 replaces 10,300 as the reference. [Per-opening scores](../report/figures/opponent-comparison-deals.csv)

## Seed 43 after 26,000 PPO updates

The team resumed seed 43 from update 11,300 and stopped the run after update 26,000. The clone, reward, opponent mixture and PPO settings were unchanged. The extension added 511,760 completed training hands and 7,995,271 learner decisions, about 10 hours of laptop wall-clock time including the scheduled development checks. The checkpoint is `models/ukeire-teacher-ppo-seed43-update26000.npz` (SHA-256 `48bc3d18c8d0491c7fda95b28b77fc6ab6a312f04d5c687846f9999a7a3fe2cf`).

On the development panel, the 1,470 scheduled checks after update 11,300 averaged +470 net points per hand. These checks reuse 32 openings and are noisy, so they describe the training monitor only. Over the same stretch, policy entropy fell from about 0.236 to 0.222 nats, and the KL divergence to the clone stayed near 0.085 nats.

The test compares update 26,000 with update 11,300 against three original hard bots on opening seeds 33,000,000–33,004,095, with each policy in all four seats. These are the same openings as the [training-opponent comparison](TRAINING_OPPONENT_COMPARISON.md), so absolute scores in the two can be read together.

**Completed December 6.** Both policies covered all 4,096 openings in four seats, yielding 16,384 seat outcomes per policy.

| Focal policy against three original hard bots | Net points per hand (95% interval) | Hand win rate | Deal-in rate |
|---|---:|---:|---:|
| PPO update 11,300 | **+472.86** (+418.36 to +530.66) | 28.61% | 12.76% |
| PPO update 26,000 | +450.82 (+397.79 to +503.79) | **28.64%** | **12.22%** |

Update 26,000 changed score by **−22.04 points per hand relative to update 11,300** (paired 95% interval **−69.09 to +26.60**). The interval includes zero. Another 14,700 updates produced no measurable gain, so seed 43 has levelled off against the hard benchmark. Update 11,300 remains the reference checkpoint.

To reproduce the comparison, run from the repository root in the project environment:

```
python -u -m scripts.evaluate_agents models/ukeire-teacher-ppo-seed43-update26000.npz --compare models/ukeire-teacher-ppo-seed43-update11300.npz --against hard --deals 4096 --seed 33000000 --workers 4 --output results/seed43-u26000-hard
```

The original run evaluated the training folder's `latest.npz` at update 26,000, which is byte-identical to the archived checkpoint. The results are written to `results/seed43-u26000-hard/paired.csv`, `summary.csv` and `games.csv`.

## Seed 43 after 35,000 PPO updates

The team resumed seed 43 from update 26,000 and trained to update 35,000 with the same clone, reward, opponent mixture and PPO settings. The extension added 314,280 completed training hands and 4,893,238 learner decisions on a laptop CPU. The checkpoint is `models/ukeire-teacher-ppo-seed43-update35000.npz` (SHA-256 `6d590a770cd79ce458f7c74753a9c96babe3a7b23fb1df0a5bcedaeb4629c87e`).

On the development panel, the 900 scheduled checks after update 26,000 averaged +514 net points per hand. These checks reuse 32 openings, so they describe the training monitor only. Policy entropy fell from about 0.222 to 0.209 nats, and the KL divergence to the clone stayed near 0.08 nats.

The test compares update 35,000 with update 26,000 against three original hard bots on 4,096 new openings (opening seeds 34,000,000–34,004,095), with each policy in all four seats. These openings differ from the 26,000-update panel, so absolute scores in the two sections are not directly comparable.

**Completed December 7.** Both policies covered all 4,096 openings in four seats, yielding 16,384 seat outcomes per policy.

| Focal policy against three original hard bots | Net points per hand (95% interval) | Hand win rate | Deal-in rate |
|---|---:|---:|---:|
| PPO update 26,000 | +420.53 (+364.51 to +475.48) | 27.97% | 12.87% |
| PPO update 35,000 | **+468.71** (+409.46 to +525.28) | **28.44%** | **12.66%** |

Update 35,000 gained **+48.18 points per hand over update 26,000** (paired 95% interval **−3.03 to +98.08**). The interval includes zero, so the extra 9,000 updates did not produce a resolved improvement. Chaining the two long extensions (−22.04 from 11,300 to 26,000, then +48.18) leaves update 35,000 roughly level with update 11,300. Seed 43 has levelled off since about update 11,300. A direct 35,000-versus-11,300 comparison on new openings has not been run.

To reproduce the comparison, run from the repository root in the project environment:

```
python -u -m scripts.evaluate_agents models/ukeire-teacher-ppo-seed43-update35000.npz --compare models/ukeire-teacher-ppo-seed43-update26000.npz --against hard --deals 4096 --seed 34000000 --workers 4 --output results/seed43-u35000-hard
```

The results are written to `results/seed43-u35000-hard/paired.csv`, `summary.csv` and `games.csv`. The archived checkpoint is byte-identical to the training folder's `latest.npz` at update 35,000.

## Newest-only continuation to update 50,000

After the three training methods had been compared at update 10,300, the seed-43 newest-only run continued for another 39,700 PPO updates. On December 7, the frozen update-50,000 policy and its own frozen update-10,300 reference each faced three original hard bots on the same 4,096 fresh openings (seeds 34,000,000 through 34,004,095). Each policy played all four seats per opening. The 32,768 saved seat outcomes reproduce both mean scores and the paired interval.

| Newest-only checkpoint | Net points per hand | Hand win rate | Deal-in rate | Mean net points on hands won |
|---|---:|---:|---:|---:|
| Update 10,300 | +381.43 | 25.59% | 12.72% | +5,928 |
| Update 50,000 | +342.52 | 26.73% | 12.92% | +5,559 |

The paired difference (50,000 minus 10,300) was **−38.90 points per hand**. Its 95% percentile bootstrap interval over whole openings was **−93.53 to +15.70** (2,000 resamples). Update 50,000 won 188 more hands across its 16,384 seat outcomes. Its wins paid less on average, and its remaining hands averaged −1,561 points versus −1,526 at update 10,300. These outcomes explain how win frequency rose while mean score fell on this panel. The interval leaves both a decline and a small gain plausible for these fixed policies. Retain update 10,300 for the equal-budget comparison of training opponents. [Paired score](../results/ukeire-recent-only-seed43-u50000/paired.csv) · [Absolute scores and rates](../results/ukeire-recent-only-seed43-u50000/summary.csv)

### Direct play between updates 50,000 and 10,300

Two independently acting copies of each frozen newest-only policy shared a four-player table. Each of the 4,096 fresh openings (seeds 35,000,000–35,004,095) was played with all six ways of assigning two seats to update 50,000. Each checkpoint occupied each seat three times per opening. Across the resulting 24,576 hands, update 50,000 averaged **−33.90** and update 10,300 averaged **−51.33** net points per seat per hand. Both can average below zero because single-hand settlement can leave riichi deposits on the table.

The direct margin (50,000 minus 10,300) was **+17.43 net points per seat per hand** (95% interval **−32.43 to +65.51**). We reproduced it from the four seat scores in each hand, averaging the six assignments per opening and resampling the 4,096 opening means. Against three original hard bots, the same checkpoints differed by **−38.90** (−93.53 to +15.70) on a separate panel. Neither comparison established a strength difference for these two policies. [Direct-play summary](../results/newest-head-to-head-50000-vs-10300/summary.csv) · [Seat-level scores](../results/newest-head-to-head-50000-vs-10300/games.csv)

## Suggested paper layout

- **Problem and methods.** Define the information boundary, full legal action space, terminal objective, decision-time discount and historical opponent sampler. Explain differences from Suphx, Meowjong, MahJax examples and AlphaHoldem. [Architecture and references](ARCHITECTURE.md)
- **Experimental setup.** Publish configuration files, software versions, hardware, seeds, fixed opponents, BC costs, the budget rule and checkpoint selection procedure.
- **Results.** Plot external score and hand-win rate against training table actions. Compare scratch and BC trajectories with seed variability. Give a table of matched-deal score differences, deal-ins and placement where applicable. Show throughput separately from playing strength.
- **Limitations.** Discuss policy-dependent trajectories under matched initial deals, limited independent seeds, nonstationary opponents, heuristic teacher bias and differences between single-hand and match incentives. Keep long-run competitive-strength claims conditional on measured evidence.
