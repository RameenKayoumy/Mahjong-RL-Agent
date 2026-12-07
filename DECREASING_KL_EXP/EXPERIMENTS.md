# Decreasing-KL experiment record

This folder holds a separate line of experiments. 

## Findings through December 7, 2026

1. **More demonstrations of the scripted teacher did not make a stronger clone.** A clone fitted to 4× the `hard_ukeire` games copied the teacher more closely (94.5% vs 90.8% top-move agreement on unseen games) but scored −109.1 points per hand against the team clone (95% interval −209.2 to −6.4). Near-perfect imitation converges on the teacher's own strength.
2. **Distilling PPO update 10,300 into a fresh clone works.** On 1,024 untouched openings, the distilled clone scored +145.4 over the team clone (+51.5 to +248.2) and +21.1 over update 10,300 itself (−32.6 to +79.7). One 12-epoch fit reached the strength of 10,300 PPO updates. A second fitting seed reproduced it.
3. **PPO from the distilled clone with a decaying clone penalty keeps improving.** Seed 6527 at update 2,827 scored +518.6 points per hand on 512 fresh openings: **+229.6 over the team's seed-43 update 10,300 (+46.9 to +408.1)**, +152.0 over seed-43 update 11,300 (−17.8 to +312.5) and +244.5 over its own update 460 (+65.3 to +423.4). Update 2,506 gave a consistent result on separate openings. Training continues to the 11,300 milestone.

## Behavior cloning: more data, width and greedy play

All clones use the team recipe unless stated: seed 57, width 64, Adam 0.001, 12 epochs, best validation loss. Each arm played three original hard bots on openings 35,000,000–35,001,023 in all four seats (4,096 hands).

| Arm | Net points/hand | Win rate | Deal-in rate | Paired vs team clone (95% interval) |
|---|---:|---:|---:|---:|
| Team clone (1,700 games), sampled | +348.3 | 27.05% | 12.79% | reference |
| Team clone, greedy play | +315.6 | 26.98% | 13.16% | −32.7 (−134.4 to +70.9) |
| 4× data (6,800 games) | +239.3 | 26.25% | 13.40% | **−109.1 (−209.2 to −6.4)** |
| 4× data, width 128, cosine LR | +281.5 | 26.54% | 13.13% | −66.8 (−166.7 to +39.6) |
| Scripted teacher `hard_ukeire` (same openings) | +271.0 | 26.20% | 12.99% | team clone minus teacher +77.3 (−39.1 to +184.4) |

On 31,268 decisions from games no clone trained on, top-move agreement with the teacher was 90.8% (team clone), 94.5% (4× data) and 94.7% (4× data, width 128, cosine). [Results](results/bc-experiment/paired.csv) · [Teacher](results/bc-experiment-teacher/summary.csv)

## Distilling PPO update 10,300 (stages A–C)

- **Stage A:** update 10,300 labeled all 423,053 positions from the 6,800 teacher games with its full move distribution (its top move matched the teacher's on 90.1%). A fresh clone was fitted to those soft labels and reached 97.9% top-move agreement on held-out games. Epoch 12 was chosen on openings 37,000,000–37,000,255.
- **Stage B (DAgger):** the Stage A clone played 12,800 games against hard bots, update 10,300 labeled the 207,101 positions it reached, and a new clone was fitted on all positions. Epoch 8 was chosen on 37,100,000–37,100,255. Head-to-head on 37,300,000–37,300,511: B minus A −66.8 (−147.5 to +6.2), so recipe A went to Stage C.
- **Stage C:** recipe A refitted with seed 58. Epoch 12 was chosen on 37,200,000–37,200,255.

Final comparison on untouched openings 36,000,000–36,001,023, all four seats, three hard bots (4,096 hands each):

| Policy | Net points/hand | Win rate | Deal-in rate | Paired vs team clone (95% interval) |
|---|---:|---:|---:|---:|
| Team clone | +230.5 | 24.93% | 14.18% | reference |
| Scripted teacher | +262.8 | 25.39% | 13.50% | +32.3 (−83.8 to +149.1) |
| PPO update 10,300 | +354.8 | 26.59% | 13.13% | +124.3 (+30.3 to +226.1) |
| **A: distilled, seed 57** (`models/distillA.epoch12.npz`) | +376.0 | 26.76% | 13.21% | **+145.4 (+51.5 to +248.2)** |
| B: A + DAgger positions | +387.6 | 26.54% | 13.16% | +157.1 (+61.9 to +256.2) |
| C: distilled, seed 58 | +352.2 | 26.46% | 13.45% | +121.7 (+23.3 to +220.7) |

Against update 10,300 on the same openings: A +21.1 (−32.6 to +79.7), B +32.8 (−23.3 to +87.5), C −2.6 (−62.3 to +61.6). B minus A +11.7 (−50.7 to +71.2). Clone A was chosen as the PPO starting point because it needs no extra game collection. [Results](results/bc-distill/final/paired.csv) · [Epoch choices](results/bc-distill/)

## PPO from a distilled clone, seed 6527

**Question.** Seed 43 levelled off after update 11,300. If PPO starts from a clone of the strongest PPO policy instead of a clone of the scripted teacher, and the clone penalty decays, does a new run reach a higher score? The settings below were chosen before training.

| Design choice | Fixed setting |
|---|---|
| Starting weights | `models/distillA.epoch12.npz` (SHA-256 `a29392cbf82077d728635d5a0ead37aa42cbd5bd585767d64392d7bdf45e986a`), Stage A above. The clone is also the frozen KL reference. |
| Training recipe | Training seed **6527**. Same league, reward, network and PPO settings as seed 43: per opposing seat 50% hard, 25% recent and 25% older snapshots, terminal net points / 10,000, γ = 1, GAE λ = 0.95, learning rate 0.0001, at least 512 learner decisions per update. Clone penalty 0.05 through update 20, linear to 0.005 at update 200, then held (the schedule from `../configs/discard_league_kl_decay.yaml`). [Preset](configs/distill_ppo_kl_decay_seed6527.yaml) |
| Milestones | Update **460**: compare with its starting clone and seed-43 update 460 on openings **38,000,000–38,004,095**. Update **11,300**: compare with seed-43 update 11,300 and its own update 460 on openings **39,000,000–39,004,095**. Every policy plays all four seats against three original hard bots. A hard bot substituted into the focal seat on the same openings gives the gain over the benchmark bot itself. The primary endpoint at 11,300 is the paired difference from seed-43 update 11,300. |

The run directory is `models/distill-ppo-seed6527`. Frozen endpoints are `models/distill-ppo-seed6527-update0460.npz` and `-update11300.npz`. Results are written to `results/distill-ppo-seed6527-u0460-hard/` and `results/distill-ppo-seed6527-u11300-hard/` (`paired.csv`, `summary.csv`, `games.csv`).

### Seed 6527 at update 460

**Completed December 7.** The frozen endpoint is `models/distill-ppo-seed6527-update0460.npz` (SHA-256 `f51ae4eea579fa93c323362fa75ebdea2f9e8cd3e51c1b1652234ec5e81cc19f`). All policies covered openings 38,000,000–38,004,095 in four seats, 16,384 hands each.

| Focal policy against three original hard bots | Net points per hand (95% interval) | Hand win rate | Deal-in rate |
|---|---:|---:|---:|
| Seed 6527, update 460 | **+403.68** (+349.3 to +457.9) | 26.26% | **11.49%** |
| Distilled clone (starting point) | +402.48 (+348.1 to +458.9) | **26.98%** | 13.02% |
| Seed 43, update 460 | +307.36 (+252.9 to +364.2) | 25.97% | 13.28% |
| Original hard bot | −57.5 | 19.87% | 13.98% |

| Paired comparison (points per hand) | Difference | 95% interval |
|---|---:|---:|
| Seed 6527 minus its distilled clone | +1.20 | −48.27 to +50.05 |
| Seed 6527 minus seed 43 at update 460 | **+96.32** | **+38.36 to +150.41** |
| Seed 6527 minus the hard bot | +461.18 | +406.2 to +516.7 |
| Distilled clone minus seed 43 at update 460 | +95.12 | +45.3 to +146.4 |

At update 460 the whole advantage over seed 43 was already present in the distilled clone. The 460 PPO updates changed how the policy plays (deal-ins 13.02% → 11.49%, wins 26.98% → 26.26%) with the same net result. [Paired results](results/distill-ppo-seed6527-u0460-hard/paired.csv) · [Absolute scores](results/distill-ppo-seed6527-u0460-hard/summary.csv)

### Interim checks (not prespecified)

| Checkpoint | Openings | Hands per policy | Result |
|---|---|---:|---|
| Update 1,205 | 40,000,000–40,001,023 | 4,096 | +473.7 points/hand. Minus clone +70.8 (−40.7 to +184.0); minus update 460 −22.9 (−130.7 to +88.6). Rising teacher KL did not cost points. [Results](results/distill-ppo-seed6527-u1205-check/paired.csv) |
| Update 1,909 | 40,100,000–40,101,023 | 4,096 | +491.2. **Minus clone +155.3 (+49.5 to +261.2)**; minus update 1,205 +11.5 (−92.5 to +122.2). [Results](results/distill-ppo-seed6527-u1909-check/paired.csv) |
| Update 2,506 | 62,503,000–62,503,511 | 2,048 | +578.3 (28.86% wins, 11.33% deal-ins). Minus update 460 **+153.1 (+3.7 to +295.4)**; **minus seed-43 update 10,300 +209.9 (+60.6 to +354.2)**. [Results](results/distill-ppo-seed6527-progress-u2506/paired.csv) |
| Update 2,827 (shared checkpoint) | 62,827,000–62,827,511 | 2,048 | **+518.6 points/hand (95% interval +349.5 to +682.1), 27.93% wins, 11.43% deal-ins.** Minus update 460 **+244.5 (+65.3 to +423.4)**; **minus seed-43 update 10,300 +229.6 (+46.9 to +408.1)**; minus seed-43 update 11,300 +152.0 (−17.8 to +312.5); minus a hard bot in the same seat +588.4 (+417.1 to +757.4). References on the same openings: update 460 +274.0 (+110.1 to +436.0; 25.29% wins, 12.45% deal-ins); seed-43 update 10,300 +288.9 (+127.2 to +459.8; 26.42%, 12.65%); seed-43 update 11,300 +366.6 (+211.2 to +524.6; 27.15%, 12.11%); hard bot −69.8 (−84.5 to −55.7; 19.73%, 13.04%). [Results](results/u2827-eval/paired.csv) |
| Update 3,308 | 63,308,000–63,308,511 | 2,048 | +528.1 (+364.3 to +702.1; 27.29% wins, **10.06%** deal-ins). Update 2,827 on these openings: +459.9 (+308.2 to +619.2; 27.34% wins, 11.62% deal-ins). Distilled clone: +521.9 (+365.1 to +684.0; 28.12%, 12.26%). Minus update 2,827 +68.3 (−89.5 to +220.6); minus the distilled clone +6.2 (−153.9 to +167.3). Checked after two development stretches averaged +99 and −165; the dip did not reflect playing strength. [Results](results/distill-ppo-seed6527-progress-u3308/paired.csv) |

Across the four fresh-opening comparisons with the clone (updates 460, 1,205, 1,909 and 3,308: +1.2, +70.8, +155.3 and +6.2), PPO's gain over its distilled starting point is positive on average but modest and panel-dependent; most of the advantage over seed 43 comes from the distilled clone. The 4,096-opening milestone at 11,300 is designed to measure it precisely.

The built-in development check reuses 32 openings (128 hands) and swung between +162 and +723 points per hand during this run. A stretch averaging +162 preceded the update-1,909 checkpoint that beat the clone, so use `scripts/evaluate_progress.py` for decisions.

#### Development checks after the shared checkpoint

Averages of the ten 32-opening checks against three hard bots in each 100-update stretch (1,280 hands), plus the training diagnostics at the end of the stretch. These openings are reused at every check, so treat the scores as a noisy trend, not a measurement. The −165 stretch at 3,300 was followed by a fresh 512-opening check showing update 3,308 at least as strong as update 2,827 (above). Values come from `models/distill-ppo-seed6527/evaluation.csv` and `training.csv`.

| Through update | Net points/hand | Win rate | Deal-in rate | Teacher KL | Entropy |
|---:|---:|---:|---:|---:|---:|
| 2,900 | +405 | 28.7% | 11.6% | 0.260 | 0.249 |
| 3,000 | +445 | 29.2% | 10.7% | 0.210 | 0.252 |
| 3,100 | +354 | 27.0% | 10.5% | 0.301 | 0.273 |
| 3,200 | +99 | 27.1% | 12.3% | 0.304 | 0.304 |
| 3,300 | −165 | 27.7% | 14.5% | 0.313 | 0.315 |
| 3,400 | −90 | 26.8% | 14.2% | 0.222 | 0.276 |
| 3,500 | +317 | 26.6% | 12.0% | 0.133 | 0.199 |
| 3,600 | +608 | 29.5% | 9.6% | 0.222 | 0.280 |
| 3,700 | +712 | 29.8% | 9.6% | 0.183 | 0.223 |

Score swings track the deal-in rate more than the win rate: win rate stayed between 26.6% and 29.8%, while deal-ins ranged from 9.6% to 14.5%.

## Paused: large-batch PPO

`configs/ukeire_large_batch.yaml` (2,048 decisions per update, 115 updates, matched experience to seed 43's 460) is paused at update 69 in `models/ukeire-large-batch-seed43/`. At update 43 it scored −13.8 against the team clone on openings 34,000,000–34,001,023 (−103.4 to +74.9). [Results](results/bc-vs-ppo-u43-progress/paired.csv)

## Experiment log

| Date | Result | Details |
|---|---|---|
| Dec 5 | 4× scripted-teacher data: −109.1 points/hand vs the team clone (−209.2 to −6.4) despite closer imitation. | [BC results](#behavior-cloning-more-data-width-and-greedy-play) |
| Dec 7 | Clone distilled from update 10,300: +145.4 vs the team clone (+51.5 to +248.2), +21.1 vs update 10,300 (−32.6 to +79.7). | [Distillation](#distilling-ppo-update-10300-stages-ac) |
| Dec 7 | Started PPO seed 6527 from the distilled clone, clone penalty decaying 0.05 → 0.005 over updates 20–200. | [Design](#ppo-from-a-distilled-clone-seed-6527) |
| Dec 7 | Seed 6527 at update 460: +403.68 points/hand. +96.32 over seed-43 update 460 (+38.36 to +150.41); +1.20 over its clone. | [Update 460](#seed-6527-at-update-460) |
| Dec 7 | Update 1,909: +155.3 over the distilled clone (+49.5 to +261.2). | [Interim checks](#interim-checks-not-prespecified) |
| Dec 7 | Update 2,506: +209.9 over seed-43 update 10,300 (+60.6 to +354.2), +153.1 over its update 460 (+3.7 to +295.4). | [Interim checks](#interim-checks-not-prespecified) |
| Dec 7 | Update 2,827 (pushed checkpoint): +518.6 points/hand. +229.6 over seed-43 update 10,300 (+46.9 to +408.1); +152.0 over seed-43 update 11,300 (−17.8 to +312.5). | [Interim checks](#interim-checks-not-prespecified) |
| Dec 7 | Update 3,308: +68.3 over update 2,827 (−89.5 to +220.6) and +6.2 over the distilled clone (−153.9 to +167.3). Negative development checks were noise. | [Interim checks](#interim-checks-not-prespecified) |
| Dec 7 | Development checks recovered to +608 (update 3,600) and +712 (update 3,700) with 9.6% deal-ins, after the −165 stretch at 3,300. 32-opening checks; not a fresh-deal measurement. | [Development checks](#development-checks-after-the-shared-checkpoint) |
