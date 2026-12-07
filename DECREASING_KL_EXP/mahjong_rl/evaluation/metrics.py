"""Fixed-deal benchmarks. The independent sampling unit is a deal, not a seat."""
import numpy as np


def choice_value_sums(ep, scale):
    """Per-hand sufficient statistics for the focal critic against realized net points."""
    keep = (ep.trace["actor"] == ep.seat) & (ep.trace["mask"].sum(axis=-1) > 1)
    predictions = ep.trace["value"][keep].astype(np.float64) * scale
    target = float(ep.points[ep.seat])
    errors = predictions - target
    return dict(choices=len(errors), error_sum=float(errors.sum()), error_square_sum=float(errors @ errors),
                target_sum=len(errors) * target, target_square_sum=len(errors) * target**2)


def choice_value_metrics(rows):
    """Decision-weighted scores for the frozen policy on its own held-out hands."""
    count = sum(r["choices"] for r in rows)
    if count == 0:
        raise ValueError("No learner choices in critic diagnostic panel")
    def mean(key):
        return sum(r[key] for r in rows) / count
    bias, mse = mean("error_sum"), mean("error_square_sum")
    target_ms = mean("target_square_sum")
    target_var = target_ms - mean("target_sum")**2
    return dict(choices=count, rmse_points=float(np.sqrt(mse)), bias_points=bias,
                zero_prediction_rmse_points=float(np.sqrt(target_ms)),
                explained_variance=1 - (mse - bias**2) / target_var if target_var > 0 else None)


def paired_deal_differences(candidate, reference):
    """One candidate-minus-reference score per opening, in ascending seed order."""
    def panel(rows):
        return {(r["seed"], r["seat"]): r["net_points"] for r in rows}
    left, right = panel(candidate), panel(reference)
    if not left or left.keys() != right.keys() or len(left) != len(candidate) or len(right) != len(reference):
        raise ValueError("Paired evaluation requires the same unique deal/seat combinations")
    deals = sorted({seed for seed, _ in left})
    if len(left) != 4 * len(deals) or any(seat not in range(4) for _, seat in left):
        raise ValueError("Every paired deal must cover all four seats")
    return np.array([np.mean([left[seed, s] - right[seed, s] for s in range(4)]) for seed in deals])


def deal_interval(diff):
    """Summarize seat-averaged differences, resampling complete opening deals."""
    lo = hi = None
    if len(diff) >= 8:
        samples = np.random.default_rng(123).choice(diff, size=(2000, len(diff))).mean(1)
        lo, hi = map(float, np.quantile(samples, [0.025, 0.975]))
    return dict(deals=len(diff), paired_net_points=float(diff.mean()), ci_low=lo, ci_high=hi)


def paired_points(candidate, reference):
    """Compare identical deals/seats, bootstrapping deals as independent units."""
    return deal_interval(paired_deal_differences(candidate, reference))


def game_row(ep, game, reward, scale):
    s = ep.seat
    row = dict(seed=ep.seed, seat=s, env_id=game.env_id, round_mode=game.round_mode,
                steps=ep.steps, hands=ep.hands, wins=int(ep.wins[s]), deal_ins=int(ep.deal_ins[s]),
                final_points=int(ep.final[s] * 100), net_points=int(ep.points[s]),
                placement=int(ep.placements[s]), reward=float(ep.reward(reward, scale)),
                objective=reward, score_scale=scale, env_reward=float(ep.trace["rewards"][:, s].sum()))
    if "ukeire_override" in ep.trace:
        row["ukeire_overrides"] = int((ep.trace["ukeire_override"] & (ep.trace["actor"] == s)).sum())
        row["opponent_ukeire_overrides"] = int(ep.trace["ukeire_override"].sum()) - row["ukeire_overrides"]
    return row


def summarize(rows):
    def avg(key):
        return float(np.mean([r[key] for r in rows]))
    hands = sum(r["hands"] for r in rows)
    placements = np.array([r["placement"] for r in rows])
    full = rows[0]["round_mode"] != "single"
    result = dict(env_id=rows[0]["env_id"], round_mode=rows[0]["round_mode"],
                  objective=rows[0]["objective"], score_scale=rows[0]["score_scale"],
                  deals=len({r["seed"] for r in rows}), games=len(rows), hands=hands,
                  net_points=avg("net_points"), final_points=avg("final_points"),
                  reward=avg("reward"), win_rate=sum(r["wins"] for r in rows) / hands,
                  deal_in_rate=sum(r["deal_ins"] for r in rows) / hands,
                  placement=avg("placement") if full else None)
    for rank in range(1, 5):
        result[f"place_{rank}_rate"] = float(np.mean(placements == rank)) if full else None
    if "ukeire_overrides" in rows[0]:
        result["ukeire_overrides_per_hand"] = sum(r["ukeire_overrides"] for r in rows) / hands
    if "opponent_ukeire_overrides" in rows[0]:
        result["opponent_ukeire_overrides_per_hand"] = sum(r["opponent_ukeire_overrides"] for r in rows) / hands
    groups = {}
    for row in rows:
        groups.setdefault(row["seed"], []).append(row["net_points"])
    means = np.array([np.mean(g) for g in groups.values()])
    result["net_points_deal_sd"] = float(means.std(ddof=1)) if len(means) >= 2 else None
    # Percentile cluster bootstrap for the seat-balanced mean.
    lo = hi = None
    if len(means) >= 8:
        draws = np.random.default_rng(123).choice(means, size=(2000, len(means))).mean(axis=1)
        lo, hi = map(float, np.quantile(draws, [0.025, 0.975]))
    return dict(result, net_points_ci_low=lo, net_points_ci_high=hi)
