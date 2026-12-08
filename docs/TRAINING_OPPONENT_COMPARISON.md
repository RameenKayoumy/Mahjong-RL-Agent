# How the choice of training opponent affected PPO performance in Riichi Mahjong

**Newest-only self-play earned the highest observed score.** Against three original MahJax hard bots, it averaged **+370.43 net points per hand**, followed by the mixed league at **+349.77** and hard-only training at **+349.69**. All three PPO policies improved on the same behavior clone. The roughly 21-point lead for newest-only was small relative to its uncertainty. These results support learning under all three opponent choices and leave their ordering unresolved for future runs.

## Experimental design

We asked whether an agent learns to exploit the original MahJax hard bot more effectively by facing it throughout training, by playing against recent versions of itself, or by combining scripted and learned opponents. All three runs began at PPO update zero from the **same behavior-cloned policy**. Its teacher was our ukeire-aware variant of the hard bot, which uses the number of improving tile copies to break certain discard ties. The original hard bot remained the benchmark. The unmodified clone served as the baseline for measuring the additional contribution of reinforcement learning. [Teacher and clone experiment](EXPERIMENTS.md#teacher-result-and-the-clone-transfer-test)

| PPO training method | Who occupied the three opposing seats during training? | Training hands | Learner decisions |
|---|---|---:|---:|
| Hard-only | Three original MahJax hard bots in every hand. | 346,092 | 5,601,649 |
| Mixed league | Each seat independently drew 50% original hard bot, 25% newest frozen policy, or 25% older frozen policy. | 355,600 | 5,600,846 |
| Newest-only self-play | Three copies of the single newest frozen policy. Each copy sampled its own actions. | 364,264 | 5,598,110 |

We held the training seed (43), actor and critic, reward, PPO settings and endpoint (10,300 updates) fixed. One rotating seat learned from its own decisions. The learner received its net hand score divided by 10,000 at settlement. All runs retained the same penalty for departing from the clone (KL coefficient 0.05). The trainer took a snapshot at initialization and every five updates, keeping up to 12. Thus the first newest-only opponents were copies of the clone. Matching update budgets yielded nearly identical learner-decision counts, while the number of hands varied with play. [PPO architecture](ARCHITECTURE.md) · [Opponent sampler](../mahjong_rl/training/opponents.py)

## Matched evaluation

We froze all three endpoints and evaluated them and the starting clone in four-player, no-red, single-hand Riichi Mahjong. Every candidate faced three original hard bots on the **same 4,096 fresh openings** (seeds 33,000,000–33,004,095). Each candidate played each opening once from each seat, yielding 16,384 hands per candidate and 65,536 seat outcomes overall. The primary performance measure was the focal player's mean net Mahjong points per hand. A hand win and a deal-in were recorded separately. A deal-in occurs when an opponent wins on the focal player's discard.

For each policy comparison, we subtracted scores on the same opening and seat, averaged the four differences for each opening, and bootstrapped those 4,096 opening means (2,000 resamples, RNG seed 123). The intervals below are individual 95% percentile intervals over deals for these fitted policies. They share data and do not provide simultaneous 95% coverage of every comparison. [Evaluation metrics](../mahjong_rl/evaluation/metrics.py) · [Seat-averaged scores for every opening](../report/figures/opponent-comparison-deals.csv)

## Results at 10,300 updates

| Evaluated policy | Mean net points per hand | Gain over clone [95% interval] | Hand win rate | Deal-in rate |
|---|---:|---:|---:|---:|
| Newest-only PPO | **+370.43** | +129.23 [+77.14, +179.91] | 26.23% | 12.55% |
| Mixed-league PPO | +349.77 | +108.58 [+60.74, +158.12] | 26.89% | 13.04% |
| Hard-only PPO | +349.69 | +108.49 [+55.20, +158.31] | **27.62%** | 13.03% |
| Starting behavior clone | +241.20 | Reference | 25.05% | 13.28% |

The primary comparison tested whether training exclusively against the benchmark bot improved on mixed training. **Hard-only minus mixed was −0.09 points per hand** (−50.81 to +46.36). Newest-only led hard-only by **20.74** (−29.07 to +75.72) and mixed by **20.65** (−30.14 to +71.13). Every between-method interval included zero. In particular, the newest-only versus mixed interval is compatible with a roughly 30-point disadvantage or a 71-point advantage for newest-only.

![Paired score differences and 95% intervals. All three comparisons between PPO methods cross zero. Each PPO policy's gain over the clone is above zero.](../report/figures/opponent-comparison.png)

*Figure 1. Each point is a difference in net points per hand on the common test panel. The policy named first scored higher when the estimate lies to the right of zero. Hard-only versus mixed was the primary contrast. Hard-only versus newest-only and versus the clone were also specified before the evaluation. The remaining contrasts were calculated from the same saved hands.*

### Why score and win rate gave different rankings

Hard-only won **4,526** of its 16,384 hands. Newest-only won **4,297**, yet earned more net points. Its wins averaged **+5,718** net points, compared with **+5,310** for hard-only. On hands it did not win, newest-only averaged **−1,531**, compared with **−1,544** for hard-only. Larger gains on winning hands and slightly smaller losses across the remaining hands offset its lower win frequency on this panel. These are descriptive outcomes. Establishing whether a particular discard, riichi or calling decision produced them would require a decision-level analysis.

## What the comparison establishes

For seed 43, the evidence of **improvement beyond imitation** is clearer than the evidence for choosing a particular opponent. All three gains over the clone exceeded 100 points per hand, and each paired interval lay above zero. Newest-only achieved this after behavior cloning while playing exclusively against learned opponents during PPO. Hard-only achieved it with exclusively scripted opponents. Hard-only had the highest observed win frequency and almost the same mean score as mixed training.

An earlier, separate 4,096-opening panel also placed newest-only ahead of mixed at update 10,300, by **26.57** points per hand (−25.58 to +79.63). At update 460, its lead was **4.25** (−45.69 to +56.02) on another panel. These comparisons tested different openings for the **same training seed**. Neither the size of the change across panels nor agreement in the sign of the estimates establishes that newest-only learns faster across seeds. [Update-460 comparison](EXPERIMENTS.md#newest-snapshot-self-play-at-update-460) · [Earlier update-10,300 comparison](EXPERIMENTS.md#newest-snapshot-self-play-at-update-10300)

The conclusion applies to single-hand points against this fixed opponent. To determine whether the ranking recurs, repeat all three arms with additional matched training seeds, keep the common clone and update budget, and evaluate their frozen endpoints on common openings. A separate test against other learned policies would address generalization to different opponents.

## Underlying records and figure

A later newest-only continuation to update 50,000 averaged 38.90 fewer points per hand than its own update-10,300 checkpoint on a separate matched panel (95% interval −93.53 to +15.70). The three-method comparison above uses the common 10,300-update budget. [Continuation results](EXPERIMENTS.md#newest-only-continuation-to-update-50000)

The main tables use the December 5 hand records in `results/ukeire-hard-only-seed43-u10300/games.csv`. The same run's `summary.csv` contains absolute scores and rates. Its `paired.csv` contains the three planned hard-only contrasts. The accompanying repository CSV contains the four-seat mean net score for each candidate on each opening, sufficient to reproduce all six paired score estimates and intervals without simulating games. To regenerate Figure 1 from the repository root, run `.\.venv\Scripts\python.exe -m report.figures.plot_opponent_comparison`. [Figure data](../report/figures/opponent-comparison-deals.csv) · [Plotting code](../report/figures/plot_opponent_comparison.py)
