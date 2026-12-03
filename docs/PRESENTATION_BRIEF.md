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

![Five paired comparisons of points per hand against hard bots. The teacher and its clone gained over 200 points. PPO added about 38. Both changes to the PPO credit estimate had intervals spanning zero.](../report/figures/paired-score-effects.png)

Use the **third row** for the main RL result. Freeze two independently trained PPO policies at the prespecified update 460 and compare each with its starting clone. On 4,096 fresh openings, the clone averaged **+219.35** points/hand against hard. The seed-43 and seed-44 PPO policies averaged **+272.20** and **+241.60**. Their equal-weight paired gain was **+37.55** (95% interval **+0.28 to +74.51**). This supports a modest gain for this pair of policies. Its size remains uncertain. [Confirmation design and scores](EXPERIMENTS.md#frozen-ppo-confirmation-on-4096-new-deals) · [Slide-size PNG](../report/figures/paired-score-effects.png) · [Editable figure data](../report/figures/paired-score-effects.csv)

**How to explain the error bars.** Candidates play the same openings against the same three benchmark bots, taking each of the four seats in turn. Compute a within-deal score difference and resample whole deals for a 95% interval. That gives 16,384 hands per policy on the PPO panel and 4,096 opening deals for the uncertainty calculation. The figure’s rows have different references, so their gains cannot be added. The intervals describe deal variability for the fitted policies. Additional training seeds would show how reliably the pipeline yields a stronger agent.

If asked whether PPO always helped, the earlier seed-42 pilot differed from its clone by **−6.6** points/hand (95% interval **−95.6 to +79.7**). This uncertainty motivated the two additional training seeds and larger evaluation. [Seed-42 pilot](EXPERIMENTS.md#teacher-result-and-the-clone-transfer-test)

### 6. What did we try when the PPO gain was small?

Using full-hand returns (λ = 1) changed score by **−28.5** points/hand versus λ = 0.95 (95% interval **−62.2 to +5.2**). Giving the critic six public hand-quality features raised the fraction of return variance it explained on both seeds, from **3.19% to 4.10%** and **2.82% to 3.79%** on each actor’s own choice turns. The resulting actors’ average score changed by **−5.7** (95% interval **−38.1 to +29.3**). We retained λ = 0.95 and the original critic. [Return experiment](EXPERIMENTS.md#run-the-return-estimator-and-critic-experiments) · [Critic experiment](EXPERIMENTS.md#online-critic-results)

**The December 2 discard experiment is complete.** We froze seed 43, played alternative discards from the same Mahjong position and trained a small scorer to choose among them using only information visible to the learner. Across 432 eligible held-out positions its choices averaged **−96.9 points per position** relative to the original choices (95% interval **−332.3 to +131.2**). When allowed to intervene throughout complete hands, it changed 72.9% of eligible discards. On 2,048 new openings the frozen PPO agent earned **+363.11** points/hand and the version using the scorer earned **−181.25**. The paired difference was **−544.4** (**−643.9 to −446.9**). The scorer failed the prespecified test for using its labels in PPO. We kept the existing policy. [Protocol, outcomes and limits](EXPERIMENTS.md#discard-rollout-results)

## Dividing the work

| Presenter role | Material to prepare | Source to open |
|---|---|---|
| Game and methods | Slides 1–2. Sketch the information available to one player and trace a terminal score back to that seat’s decisions. | [Architecture and research citations](ARCHITECTURE.md) |
| Teacher and imitation | Slides 3–4. Walk through one tied discard and explain the rows and columns of the four-clone table. | [Teacher and feature controls](EXPERIMENTS.md#control-for-the-teacher-and-the-ukeire-input) |
| RL and conclusions | Slides 5–6. Use the supplied figure, identify each reference, and distinguish measured gain from follow-up hypotheses. | [Experiment chronology](../experiments/experiment_log.md) · [Research roadmap](RESEARCH_ROADMAP.md) |

For questions about scope, every score above is for **single-hand, four-player, no-red Riichi Mahjong**. This project has measured performance against fixed scripted opponents. Full-match rank, human strength and the benefit of historical opponents relative to hard-only training remain open. The next study repeats PPO from the same strong clone across five new training seeds to measure how often the incremental gain recurs. Its results are pending. The presentation can be prepared from this checkout without training a model or downloading game logs. [Five-seed experiment design](EXPERIMENTS.md#five-fresh-ppo-training-seeds)
