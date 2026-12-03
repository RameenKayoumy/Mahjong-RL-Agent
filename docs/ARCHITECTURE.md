# Architecture and simulator contract

## From a deal to an update

`mahjong_rl/simulation.py` owns the MahJax state. A game has four controllers that stay fixed through settlement. Only the controller whose seat equals `state.current_player` chooses an action. The network accepts encoded fields of `env.observe(state)` and the acting seat's legal mask. Scorekeeping, opponent routing, RNGs, and win flags live outside its input boundary. Both heads share the same information. No recurrent state survives a seat switch or a new deal.

CPU lanes run independent games in a thread pool. Each lane executes 16 table actions per compiled `jax.lax.scan` and returns compact public features and bookkeeping to the host. Tail slots after termination are masked and the state is held fixed. On a JAX GPU backend, compatible lanes use `jit(vmap(scan))` in batches of up to `num_envs`; padding ends when the last game finishes. Mixed-width evaluation tables can fall back to individual games. PPO and BC evaluate entire minibatches on device. Whole-game collection trades some accelerator utilization and variable batch sizes for unambiguous terminal targets and reproducible checkpoint boundaries.

## Installed API and public features

The target is MahJax 0.3.3. The official example sources inspected use identifiers such as `no_red_mahjong` and older observation/model helpers. This release exposes `no_red_4p`, `red_4p`, the top-level `rule_based_player(state, key)`, and a four-player `random_player` in `mahjax.mahjong_4p.players`. Its 2D observer is unimplemented. Initializing and stepping both consume JAX keys. The driver requests dictionary observations, zero order bonuses and `round_end="confirm"`. The latter exposes settled hands in multi-hand matches. DUMMY confirmations are executed by the driver and excluded from learner trajectories and demonstrations. Changing the deal or scoring rules requires a new run. [MahJax documentation](https://nissymori.github.io/mahjax/)

| Installed observation | Shape | Use in the v1 encoder |
|---|---|---|
| `hand`, `is_red`, `tiles_seen`, `can_win` | 34 each | Aligned tile-type counts divided by four and binary indicators |
| `discard_shanten` | 34 × 3 | Normal, seven-pairs and thirteen-orphans values divided by 14, including the absent-tile sentinel |
| `discard_can_win` | 34 × 34 | The flat board omits the raw table. The structured discard scorer summarizes the number of winning tile types and estimated unseen winning copies for each discard. |
| `action_history` | 3 × 200 | Relative seat, action and tsumogiri flag. Count all recorded public discards by seat and base tile. Keep the last eight public events in order |
| `melds` | 3 × 4 × 4 | Sixteen owner/slot-ordered triples of action, red-aware called tile and source seat |
| `scores`, `riichi`, `ippatsu`, `is_hand_concealed` | 4 each | Seat-relative scores centered at 250 simulator units and divided by 250, plus public flags |
| `dora_indicators` | 5 | Count red-aware indicator IDs in 37 bins |
| `last_draw`, `target` | scalar each | Separate 37-way tile indicators. Missing tiles yield zeros |
| `last_player`, `seat_wind`, `prevalent_wind` | scalar each | Four-way indicators |
| `round`, `round_limit`, `honba`, `kyotaku`, `wall_remaining`, `shanten_count` | scalar each | Scale by 12, 8, 10, 10, 70 and 8 respectively |
| `furiten`, `is_discard_node` | scalar each | Binary context |

MahJax rotates the public player axis so seat zero in the observation is the acting player. Its `can_win` cache can describe the pre-call hand immediately after a pon or chi. The encoder also supplies freshly computed shanten. Hidden wall identities, opponents' concealed tiles, potential calls that were passed, and `observe_privileged` never reach either head.

The resulting records have a 521-float board, eight event triples and sixteen meld triples, plus the boolean action mask. `neural_agent.py` learns 8-dimensional action and tile embeddings with a separate padding index. Relative seats and discard flags use one-hot vectors. Ordered event embeddings retain sequence order. All 16 meld slots retain owner and slot position. Concatenating the board, mask, events and melds yields 1,040 inputs. Two shared tanh dense layers of configurable width (64 by default) combine tile relationships, history and table context. Separate linear heads emit 87 action logits and one scalar value. The small policy-head initialization starts near uniform among legal moves. The critic is unbounded, in the same units as the training target.

## Actions and masking

### Shared discard scorer

The `candidate_head: true` presets add a learnable score to each of the 37 red-aware tile discards and to tsumogiri. A public observation yields a 38 × 15 int8 array. The tsumogiri row uses the actual draw. Red fives share their base type's wait and shanten features while retaining their red identity. Each row includes the three hand-specific shanten counts, minimum applicable shanten, number of winning tile types and estimated number of unseen winning copies, tile counts in hand and in sight, riichi opponents who have discarded this type and those who have not, rank distance from the edge of the suit, and honor/red/draw/tsumogiri flags. Open or closed melds rule out seven pairs and thirteen orphans when computing minimum applicable shanten. Unseen copies are a public estimate and can already be in opponents' hands or the dead wall.

At inference the model adds a sixteenth feature, the shanten cost relative to the best **legal** discard. One 24-unit SiLU layer scores every candidate using the same weights and the shared board representation as context. Each score adds to its original action logit. Calls, wins and other actions retain their own learned logits. The final mask and the PPO log-probability refer to the complete 87-way policy. The critic continues using the shared board representation. The score reward and rules are the same as in the original experiment.

With `candidate_head: true` and `ukeire: true`, the encoder also stores a 38-element unsigned byte array aligned with the discard rows. For each held base tile type whose discard leaves positive shanten, it removes one copy and tries every next draw type. Each improving draw contributes `4 - tiles_seen[type]` copies. A discarded tile stays visible, so its unseen count stays the same. Counts use the normal-hand distance plus seven pairs and thirteen orphans when the hand has no melds. Red fives and tsumogiri use their underlying tile types. Non-discard turns and tenpai candidates receive zero. The existing wait features already describe tenpai. The live action mask still determines eligibility. Ukeire estimates copies outside the player's view, including copies that could be held by opponents or in the dead wall.

The count divided by 64 enters the existing 24-unit candidate layer through 24 additional weights. A structured BC policy can initialize the extended actor and its frozen reference exactly by adding a zero vector. By default the critic sees the shared latent. Complete checkpoints record the extended encoder and all optimizer state. Legacy checkpoints default to the previous feature set. [Training and matched evaluation](TRAINING_GUIDE.md#train-the-ukeire-experiment)

With `public_critic: true`, six additional weights connect summaries of the public board and legal discard candidates directly to the scalar value. They start at zero when extending a legacy clone. Gradients from PPO's value loss fit these weights online. Updated value estimates enter subsequent learner trajectories through GAE. The actor and critic also continue to train the shared representation. [Feature definitions and matched experiment](EXPERIMENTS.md#online-ppo-with-a-richer-public-critic)

Each encoder has a distinct archive ID. Evaluation supports different encoders at the same table. Cloning datasets and full training resumes require matching specifications.

The upstream example Transformer has independent four-layer actor and critic encoders and describes a 79-way no-red head. The installed no-red environment returns a mask of length 87. The CPU network sizes its head from that mask and shares both hidden layers. [Official example network](https://github.com/nissymori/mahjax/blob/main/examples/networks/network.py)

| IDs in this release | Decision |
|---|---|
| 0–36 | Red-aware discard |
| 37–70 | Closed or added kan by tile type |
| 71, 72 | Tsumogiri, riichi |
| 73, 74 | Tsumo, ron |
| 75–77 | Pon, red pon, open kan |
| 78–83 | Left/middle/right chi variants including red choices |
| 84–86 | Pass, nine-terminals abort, end-of-round confirmation |

The live mask supplies the action dimension used at initialization. Masking precedes log-softmax, sampling, masked cross-entropy, PPO importance ratios, entropy and reference KL. A finite minimum-float sentinel underflows to exactly zero probability. This keeps entropy finite with one legal action. Every episode checks the chosen indices against its recorded live masks. A terminal state can expose an all-true mask in 0.3.3. The terminal flag controls the driver.

## Rewards and game boundaries

A typical starting score of 250 means 25,000 Mahjong points. A riichi deposit, win settlement, or exhaustive-draw payment can change the score. A game can end without any transfer, for example when no seat is in tenpai. A single-hand episode can end with sticks on the table, so the sum of the four net changes can be negative.

The default terminal reward is `100 * (final_score[seat] - initial_score[seat]) / score_scale`, with a 10,000-point scale. This credits deposits even if accepted on another player's turn. Accumulated simulator rewards are a separate audit field. The policy receives the terminal outcome once. No shanten bonus or other shaping is enabled or implemented. Full-match `placement` gives rewards +1.5, +0.5, −0.5 and −1.5 for first through fourth. Equal scores use starting wind order, the installed simulator's tiebreak. The full-match score objective is also available.

A diagnostic using uniformly legal and bundled rule policies on seeds 0–3 produced four zero-transfer random hands. The rule-policy reward vectors in simulator units were [30, 0, −30, 0], [−20, 0, 0, 20], [−7, −7, 21, −7] and [−3, −15, 31, −13]. They matched the final score differences on those hands. RNG consumption for this initial diagnostic differs from the chunked trainer. These measurements establish a learning signal only.

Hand-win metrics count settled ron/tsumo flags; a multiple-ron hand can have multiple winners. Deal-ins count the responsible discarder once on a settled ron, including settlement on a later pass. Tsumo payments and exhaustive-draw transfers do not count as deal-ins. Nagashi mangan is represented by MahJax as a draw payment and excluded from ron/tsumo wins. A rising round-end flag counts one hand, independently of the number of confirmations or who wins. Unexpected truncation or the 20,000-table-action guard aborts a rollout.

## PPO and the opponent pool

The current single-hand study initializes from a clone of `hard_ukeire`. This teacher starts from MahJax's hard-bot decision and changes an eligible pre-tenpai discard only when nobody has declared riichi and an equally fast discard accepts strictly more unseen improving copies. PPO trains one learner against independent opposing seats drawn from 50% original hard, 25% recent snapshot and 25% older snapshots. Default development evaluations seat three original hard bots. The original update-460 PPO controls use the shared latent for the value head. The matched public-critic runs add the six inputs described above. [Teacher implementation](../mahjong_rl/agents/rule_based_agent.py) · [PPO and critic experiments](EXPERIMENTS.md#online-ppo-with-a-richer-public-critic)

1. Freeze the current parameters. Rotate the learning seat by completed-game index modulo four. Sample each other seat independently from the active curriculum stage. A current-policy opponent uses the pre-update weights for the entire game.
2. Play complete waves until at least `rollout_length` learner decisions have arrived. Keep behavior action log-probabilities and value estimates at collection time. Remove opponent and confirmation records. A game with no learner action contributes to outcome reporting and has no gradient.
3. Within each game, put the terminal objective on the last learner decision. Discount once between learner decisions regardless of the number of intervening table actions. With default gamma 1 the target has no timing preference. Compute delta as reward + gamma × next value − old value. Accumulate advantage backwards as delta + gamma × lambda × next advantage, starting with zero terminal value and advantage. The value target is old value + advantage. Normalize advantages across the fresh learner batch.
4. Shuffle without replacement each epoch. The clipped surrogate uses the smaller of the unclipped and clipped probability-ratio products for each signed advantage. Regress values using half squared error. Subtract the masked entropy bonus. Optionally add the exact masked categorical KL(current || frozen BC). Runs initialized with `kl_coef=0` omit the reference branch. Minibatch padding has zero loss weight. Optax clips the global gradient norm, then applies Adam at constant learning rate.

The optional `kl_decay` setting controls departure from the frozen clone. It holds `kl_coef` through the specified start update, interpolates linearly to the final coefficient at the end update, then holds that value. Every minibatch of an update gets the same coefficient. The trainer uses the absolute update restored from the checkpoint. Older checkpoints use their original constant coefficient. In `training.csv`, `kl_weight` is the coefficient and `bc_kl` is the measured divergence in nats on the rollout states. Their product is the teacher's contribution to the mean loss. PPO clipping and `approx_kl` concern the policy that collected the rollout. [Scheduled preset](../configs/discard_league_kl_decay.yaml)
5. Discard the batch after its epochs. Insert a frozen policy at the snapshot interval. The historical pool is FIFO with a fixed capacity. `recent` means newest. `older` samples uniformly from retained snapshots excluding newest when possible. Snapshot zero is the initialization, including a supplied pretrained policy. There is no rating system. The independent best-policy slot retains the highest fixed-rule development score (or lowest placement for placement training). Ties retain the earlier policy.

## Checkpoints and reproducibility

A training archive is a compressed NumPy NPZ containing numeric parameter arrays for each named policy and each Adam leaf, plus a UTF-8-compatible JSON manifest stored as a Unicode array. Array loading uses `allow_pickle=False`. The manifest records configuration, versions, encoder ID, every raw observation shape/dtype, action count, update/game/action counters, PCG64 state, snapshot names, best score, BC source and metrics history. Adam's step counter and moments are restored against the expected optimizer tree. All model arrays are checked for compatible shape, dtype and finiteness. The embedded reference and historical opponents make a run portable without its original BC file. An exported policy omits training state.

The coordinator's NumPy generator chooses opponents, game seeds and minibatch orders. Each game splits its own JAX key for the deal, action and environment at each tick. Evaluation uses independent deterministic seeds. At a saved boundary all games have ended and all minibatches finished, so there is no partially consumed game RNG or rollout to serialize. File replacement is atomic on a single filesystem. Resume reconstructs CSVs from the committed history; a crash can cost work since the last save. The training directory admits a single writer. Exact replay targets the same code, dependency versions and CPU/device execution settings. A different accelerator or math kernel can change floating-point results.

## Research lineage

Suphx motivates representing visible history and distinguishing hand score from final match rank. Meowjong motivates compact tile features and an optional imitation start. This project uses one policy across all legal four-player decisions. Privileged guidance, a learned global reward predictor, online adaptation, and a Transformer are potential extensions. [Suphx](https://arxiv.org/abs/2003.13590) · [Meowjong](https://arxiv.org/abs/2202.12847)

The MahJax examples influenced collection of observation/action/mask tuples, masked BC, per-player advantage bookkeeping and reference regularization. This implementation calls the installed simulator and bundled opponents directly. It uses its own CPU encoder, complete-game learner trajectories, optimizer loop and archive format. AlphaHoldem motivates frozen historical opponents and candidate selection. Four-player results here provide empirical comparisons with no two-player equilibrium guarantee. [MahJax paper](https://arxiv.org/abs/2605.20577) · [Data collection](https://github.com/nissymori/mahjax/blob/main/examples/collect_offline_data.py) · [BC](https://github.com/nissymori/mahjax/blob/main/examples/bc.py) · [PPO](https://github.com/nissymori/mahjax/blob/main/examples/ppo_with_reg.py) · [AlphaHoldem](https://aaai.org/papers/04689-alphaholdem-high-performance-artificial-intelligence-for-heads-up-no-limit-poker-via-end-to-end-reinforcement-learning/)

The clipping and advantage estimators follow the original PPO and GAE formulations. The simulator and baselines retain their upstream licensing. [PPO](https://arxiv.org/abs/1707.06347) · [GAE](https://arxiv.org/abs/1506.02438)
