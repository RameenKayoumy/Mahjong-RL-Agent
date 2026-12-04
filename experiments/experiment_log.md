# Experiment log

The detailed protocols, effect estimates and uncertainty intervals are in the [experiment record](../docs/EXPERIMENTS.md). The [research roadmap](../docs/RESEARCH_ROADMAP.md) tracks the next decisions.

| Completed (2026, local dates) | Comparison | Where to find the result |
|---|---|---|
| Nov 22 | CPU reference, bot calibration and small hard-bot clone | [Scratch baseline](../docs/EXPERIMENTS.md#completed-cpu-reference-experiment) · [Tier calibration](../docs/EXPERIMENTS.md#scripted-opponent-calibration) · [Laptop pilot](../docs/EXPERIMENTS.md#laptop-pilot-and-transfer-to-a-gpu) |
| Nov 23 | Flat 9,500-update agent, structured clone, fixed opponents versus league, and structured league through 10,000 updates | [Discard intervention](../docs/EXPERIMENTS.md#discard-focused-pilot-at-ppo-update-20) · [Long-run audit](../results/discard-10000-audit/fresh-pair.csv) |
| Nov 26–27 | Fixed, weak and scheduled teacher penalties. Discard/call hybrid evaluation | [Teacher penalty](../docs/EXPERIMENTS.md#teacher-penalty-comparison-at-update-460) · [Hybrid evaluation](../docs/EXPERIMENTS.md#discard-only-turns-and-other-decisions) |
| Nov 28–29 | Ukeire as a PPO actor input, four-table CPU/GPU timing, and the 460-to-800 extension | [Feature, budget and timing comparisons](../docs/EXPERIMENTS.md#pre-tenpai-ukeire-comparison) |
| Nov 30–Dec 1 | Ukeire teacher, demonstration transfer and four-clone teacher-by-feature comparison | [Teacher and clone](../docs/EXPERIMENTS.md#teacher-result-and-the-clone-transfer-test) · [Four-clone results](../docs/EXPERIMENTS.md#stronger-teacher-clone-without-explicit-ukeire) |
| Nov 30–Dec 1 | PPO from the stronger clone, seeds 42–44, and the held-out confirmation for seeds 43–44 | [Replication](../docs/EXPERIMENTS.md#does-ppo-improve-the-stronger-clone-across-training-seeds) · [Frozen confirmation](../docs/EXPERIMENTS.md#frozen-ppo-confirmation-on-4096-new-deals) |
| Dec 1 | Full-hand versus bootstrapped returns and the offline public-information critic | [Matched lambda comparison and critic probe](../docs/EXPERIMENTS.md#run-the-return-estimator-and-critic-experiments) |
| Dec 2 | Online public critic, seeds 43 and 44. Enriched minus original PPO averaged −5.7 points per hand (95% interval −38.1 to +29.3). Retain the original critic. | [Matched results and value diagnostics](../docs/EXPERIMENTS.md#online-critic-results) |
| Dec 2 | Paired discard rollouts from frozen seed 43. A public scorer averaged −96.9 points per eligible position and −544.4 per complete hand versus the incumbent. Retain the incumbent. | [Coverage, both endpoints and paired intervals](../docs/EXPERIMENTS.md#discard-rollout-results) |
| Dec 3 | Five independent 460-update PPO runs. All five outscored the clone against hard. Mean +36.96 points/hand, primary 95% interval over seeds and deals −1.09 to +75.44. | [All five results and deal-only comparison](../docs/EXPERIMENTS.md#five-seed-results) |
| Dec 3 | Same five PPO policies against three ukeire-aware hard bots. Mean +30.40 points/hand over the clone (95% interval over seeds and deals −6.16 to +67.51). Both PPO and clone averaged negative net points. | [Transfer results and absolute scores](../docs/EXPERIMENTS.md#ukeire-opponent-transfer-results) |
| Dec 4 | Seed 43 at update 10,300 gained +63.87 points/hand over update 460 and +424.68 over the original hard bot on 4,096 fresh openings. Promote 10,300. | [Matched estimates and intervals](../docs/EXPERIMENTS.md#seed-43-after-10300-ppo-updates) |
