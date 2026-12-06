# Preparing the CMPSC 291K presentation

**Research question.** Can reinforcement learning improve a four-player Riichi Mahjong agent after it has learned to imitate a strong scripted player? Our largest measured gains came from teaching the agent how to choose discards. PPO then earned a smaller, measurable gain over that stronger starting policy against three fixed hard bots. Two follow-ups tested whether more information about a hand or its alternative discards could improve that result.

## A six-slide talk

### 1. What makes a discard difficult?

Show one player choosing which tile to discard. They can see their hand, the discards, open melds, scores and declarations. They cannot see opponents’ hands or the wall. A discard usually scores zero immediately. Many turns later the hand may end in a win, a payment to another player, or a draw. Our experiments optimize the learner’s **net Mahjong points per single hand**. “Hard” means MahJax’s original rule-based four-player bot. [Simulator and reward](ARCHITECTURE.md#rewards-and-game-boundaries)

### 2. What does the model learn?

Draw a box for **public board and action history → shared network → policy and value**. The board has 521 numbers, supplemented by eight recent public events, melds and the legal-action mask. The shared network uses two 64-unit layers. The policy scores all 87 actions, including calls and wins. A shared 24-unit scorer also evaluates each candidate discard in the context of this hand. Illegal moves get zero probability. The value head estimates the learner’s eventual point change in units of 10,000 points.

Behavior cloning (BC) learns to predict the teacher’s legal action. PPO starts from the fitted clone, samples its own actions, and updates from the final net score. One rotating seat learns. Each other seat independently draws an original hard bot (50%), a recent snapshot (25%) or an older snapshot (25%). Only the learner’s decisions contribute gradients. The reference recipe uses GAE with λ = 0.95 and a fixed 0.05 penalty for departing from the clone. Hand efficiency is an input; the training reward comes entirely from settlement. [Network and masking](ARCHITECTURE.md#shared-discard-scorer) · [PPO and self-play](ARCHITECTURE.md#ppo-and-the-opponent-pool)

For a concrete PPO example, a hand ending 3,900 points up gives the learner a terminal reward of +0.39. PPO compares its observed return with its critic’s prediction. Actions with positive estimated advantage become more likely, and clipping limits the change per update. The learner can improve through actions its teacher would rarely choose.

### 3. Why did we change the discards and the teacher?

On the same 256 fresh opening deals, the early flat agent after 9,500 PPO updates averaged **−1,225 points/hand** and won **3.0%** of hands. The first structured clone averaged **−88** and won **18.8%**. Both the architecture and the demonstration budget changed. Later, extending the structured league from update 20 to 10,000 gained **28.0** points/hand on a new panel, with a 95% interval from **−90.6 to +149.6**. Training longer alone had an uncertain payoff. [Early comparison and long run](EXPERIMENTS.md#discard-focused-pilot-at-ppo-update-20)

Explain the next intervention with a tie. Two discards can leave a hand the same distance from readiness (*shanten*). One may allow more unseen tile copies to improve it on the next draw (*ukeire*). Before readiness (*tenpai*), with nobody in riichi (a public declaration of readiness), our teacher switches the hard bot’s minimum-shanten discard only for a strictly wider tie. A wider choice might still sacrifice points or safety, so we tested it in complete hands. The teacher gained **218.7** points/hand over the original bot. Its clone with an explicit ukeire input gained **215.5** over the original hard-bot clone on a separate panel. The stronger teacher supplied 1,700 demonstration hands, split into 1,530 for fitting and 170 for validation. [Teacher intervention and clone transfer](EXPERIMENTS.md#teacher-result-and-the-clone-transfer-test)

### 4. Could the student use what the teacher knew?

Show this four-cell comparison. Each cell is the student's **absolute mean net points per hand** against three original hard bots, on the same 1,024 openings played from all four seats.

| Demonstration teacher | Student without explicit ukeire | Student with explicit ukeire |
|---|---:|---:|
| Original hard bot | −87.2 | −96.7 |
| Ukeire teacher | −129.0 | +108.5 |

With the stronger teacher, supplying the count improved score by **237.5 points/hand** (paired 95% interval **+111.2 to +366.3**). Under the original teacher the same input produced little observed change. This is evidence that the demonstration labels and the student’s inputs worked together for these fitted clones. [Four-clone comparison](EXPERIMENTS.md#stronger-teacher-clone-without-explicit-ukeire)

### 5. Did reinforcement learning add anything?

![Six paired comparisons against hard bots. The teacher and clone each gained over 200 points per hand. Two PPO fits gained 37.55 points and five new fits gained 36.96, with the interval over training seeds and deals crossing zero.](../report/figures/paired-score-effects.png)

Use **rows three and four** for the main RL result. Two frozen update-460 PPO policies averaged **+37.55** points/hand over their clone (95% interval **+0.28 to +74.51**). We repeated training five times from that same clone and compared the new policies on a fresh panel. All five outscored it, by **+24 to +56** points/hand. PPO averaged **+310.22** against three hard bots and the clone earned **+273.25**, a paired gain of **+36.96**. The primary 95% interval across training seeds and deals was **−1.09 to +75.44**. [Two-seed confirmation](EXPERIMENTS.md#frozen-ppo-confirmation-on-4096-new-deals) · [Five-seed results](EXPERIMENTS.md#five-seed-results) · [Slide-size PNG](../report/figures/paired-score-effects.png) · [Editable figure data](../report/figures/paired-score-effects.csv)

**Did longer PPO help?** Seed 43 gained **63.87 points per hand** over its update-460 policy after a further 9,840 PPO updates (paired 95% interval **+12.47 to +115.58**). Both endpoints share the same behavior clone. This is direct evidence of further RL improvement for one long run. The five-seed result in the figure addresses repeatability at update 460. [Long-run results](EXPERIMENTS.md#seed-43-after-10300-ppo-updates)

**How to explain the error bars.** Every candidate plays all four seats on the same openings against the same three hard bots. For the five-seed study, asking “How strong are these five saved policies on new deals?” gives a deal-only interval of **+3.16 to +71.25**. Asking “What average gain can we expect if we train again?” also requires resampling training seeds. That interval, shown in row four, includes zero. Five fits gave consistent positive estimates and limited precision about future runs. Each figure row has its own comparison.

If asked whether PPO always helped, the earlier seed-42 pilot differed from its clone by **−6.6** points/hand (95% interval **−95.6 to +79.7**). This uncertainty motivated the two additional training seeds and larger evaluation. [Seed-42 pilot](EXPERIMENTS.md#teacher-result-and-the-clone-transfer-test)

**Did the gain carry over to the stronger opponent?** Use this table alongside the figure. The five PPO policies and the starting clone were identical across both evaluations. Each lineup used its own 4,096 opening deals.

| Three opponents at the table | Clone net points/hand | PPO net points/hand | PPO minus clone, 95% interval over seeds and deals |
|---|---:|---:|---:|
| Original hard bots | +273.25 | +310.22 | +36.96 [−1.09, +75.44] |
| Ukeire-aware hard bots | −44.98 | −14.58 | +30.40 [−6.16, +67.51] |

All five policies scored above the clone on both panels. Against the ukeire-aware table the average PPO policy still lost points. Its lead over the clone was small enough that either sign remains plausible. [Transfer results](EXPERIMENTS.md#ukeire-opponent-transfer-results)

### 6. What did we try when the PPO gain was small?

For the three-way comparison, use [Figure 1 and its accompanying results](TRAINING_OPPONENT_COMPARISON.md#results-at-10300-updates). The upper panel compares training opponents. The lower panel shows what PPO added to the clone.

**Does training exclusively against the benchmark bot help?** On a common panel of 4,096 fresh openings, the starting clone earned +241.20 net points per hand. At update 10,300, hard-only PPO earned +349.69, mixed PPO +349.77 and newest-only PPO +370.43. Hard-only beat the clone by 108.49 points per hand (paired 95% interval +55.20 to +158.31). Its difference from mixed was −0.09 (−50.81 to +46.36). For seed 43, PPO improved on imitation under all three opponent choices. The score differences among training recipes remain unresolved. [Four-policy comparison](EXPERIMENTS.md#hard-only-training-at-update-10300)

**Did PPO need scripted opponents during training?** Starting from the same behavior clone, seed 43 faced only the newest frozen network for 10,300 PPO updates. On 4,096 fresh hard-bot openings it gained **120.17 points per hand** over its own update 460 (95% interval **+65.67 to +174.00**). Its lead over the mixed-league policy at 10,300 was **26.57 points per hand** (**−25.58 to +79.63**). PPO improved with learned opponents alone for this seed. Which recipe performs better remains open. [Matched comparison](EXPERIMENTS.md#newest-snapshot-self-play-at-update-10300)

Using full-hand returns (λ = 1) changed score by **−28.5** points/hand versus λ = 0.95 (95% interval **−62.2 to +5.2**). Giving the critic six public hand-quality features raised the fraction of return variance it explained on both seeds, from **3.19% to 4.10%** and **2.82% to 3.79%** on each actor’s own choice turns. The resulting actors’ average score changed by **−5.7** (95% interval **−38.1 to +29.3**). We retained λ = 0.95 and the original critic. [Return experiment](EXPERIMENTS.md#run-the-return-estimator-and-critic-experiments) · [Critic experiment](EXPERIMENTS.md#online-critic-results)

**The December 2 discard experiment is complete.** We froze seed 43, played alternative discards from the same Mahjong position and trained a small scorer to choose among them using only information visible to the learner. Across 432 eligible held-out positions its choices averaged **−96.9 points per position** relative to the original choices (95% interval **−332.3 to +131.2**). When allowed to intervene throughout complete hands, it changed 72.9% of eligible discards. On 2,048 new openings the frozen PPO agent earned **+363.11** points/hand and the version using the scorer earned **−181.25**. The paired difference was **−544.4** (**−643.9 to −446.9**). The scorer failed the prespecified test for using its labels in PPO. We kept the existing policy. [Protocol, outcomes and limits](EXPERIMENTS.md#discard-rollout-results)

## Dividing the work

| Presenter role | Material to prepare | Source to open |
|---|---|---|
| Game and methods | Slides 1–2. Sketch the information available to one player and trace a terminal score back to that seat’s decisions. | [Architecture and research citations](ARCHITECTURE.md) |
| Teacher and imitation | Slides 3–4. Walk through one tied discard and explain the rows and columns of the four-clone table. | [Teacher and feature controls](EXPERIMENTS.md#control-for-the-teacher-and-the-ukeire-input) |
| RL and conclusions | Slides 5–6. Use the supplied figure, identify each reference, and distinguish measured gain from follow-up hypotheses. | [Experiment chronology](../experiments/experiment_log.md) · [Research roadmap](RESEARCH_ROADMAP.md) |

For questions about scope, the original objective was to beat MahJax’s bundled rule-based player (called `hard` in this project) on mean net points in single-hand, four-player, no-red Riichi Mahjong. Seed 43 at update 460 earned **+272.20, +332.62 and +332.05** points per hand against three such players on three disjoint 4,096-deal panels. The team wrote `easy`, `medium` and `hard_ukeire`. The latter served as an imitation teacher and a later transfer benchmark. Continuing the measured seed-43 policy against its original league is the remaining training priority. Full-match rank and human strength are open questions. [Bot implementations](../mahjong_rl/agents/rule_based_agent.py) · [Checkpoint and score evidence](DOWNTIME_TRAINING.md)
