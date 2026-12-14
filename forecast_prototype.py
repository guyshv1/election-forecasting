"""Transparent prototype for aggregating Israeli Knesset seat polls.

Historical data come from the cloned ``israel-polls-dashboard/data.js``.  The
current poll table below is transcribed from israelielections.com and is cut
off at the final published polls on 2026-10-23.  Multiple outlets using the
same polling firm are averaged first, so publication frequency does not give
that firm extra weight.

This is deliberately a small-data model.  It uses strong shrinkage and reports
leave-one-election-out results alongside the forecast; it is not presented as
a calibrated Bayesian posterior.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_JS = ROOT / "external" / "israel-polls-dashboard" / "data.js"

# Final-window choices are fixed before looking at backtest scores.
FINAL_WINDOW_DAYS = 14
RELIABILITY_PRIOR_CYCLES = 3.0
PARTY_BIAS_PRIOR_ELECTIONS = 4.0
BLOC_BIAS_PRIOR_ELECTIONS = 3.0
FIRM_BLOC_PRIOR_ELECTIONS = 4.0

# These four lists have sufficiently stable identities through all five
# completed elections to justify transferring a party-specific bias.  New
# lists, mergers and splits are corrected only through generic firm accuracy;
# treating a reused label as the same statistical object would be false
# precision.
STABLE_PARTY_LINEAGES = {"Likud", "Shas", "UTJ", "Yisrael Beiteinu"}


def load_poll_data(path: Path = DATA_JS) -> dict:
    text = path.read_text(encoding="utf-8")
    return json.loads(text.split("=", 1)[1].strip().rstrip(";"))


def completed_cycles(data: dict) -> list[dict]:
    return [cycle for cycle in data["cycles"] if cycle.get("result")]


def final_poll_by_firm(cycle: dict, window_days: int = FINAL_WINDOW_DAYS) -> pd.DataFrame:
    """Return each firm's last pre-election poll in a common party matrix.

    Election-day exit polls are excluded.  Duplicate cells on a firm/date are
    averaged; they are rare upstream table duplicates, not extra observations.
    Missing final-ballot parties are treated as zero seats.
    """

    frame = pd.DataFrame(cycle["polls"])
    frame["d"] = pd.to_datetime(frame["d"])
    election = pd.Timestamp(cycle["election"])
    frame = frame[(frame["d"] < election) & (frame["d"] >= election - pd.Timedelta(days=window_days))]
    if frame.empty:
        raise ValueError(f"No final-window polls for {cycle['id']}")

    frame = frame.groupby(["d", "f", "p"], as_index=False)["s"].mean()
    latest = frame.groupby("f")["d"].transform("max")
    frame = frame[frame["d"].eq(latest)]
    parties = list(cycle["result"])
    matrix = frame.pivot_table(index="f", columns="p", values="s", aggfunc="mean")
    return matrix.reindex(columns=parties, fill_value=0.0).fillna(0.0).astype(float)


def right_parties(cycle: dict) -> list[str]:
    return [p for p in cycle["result"] if cycle["sides"].get(p) == "rh"]


@dataclass
class TrainingStats:
    global_mae: float
    reliability_mae: dict[str, float]
    party_bias: dict[str, float]
    bloc_bias: float
    firm_bloc_deviation: dict[str, float]
    consensus_bloc_errors: list[float]


def learn_stats(cycles: Iterable[dict]) -> TrainingStats:
    """Estimate strongly-shrunk accuracy and signed-error terms."""

    cycles = list(cycles)
    firm_mae: dict[str, list[float]] = defaultdict(list)
    party_consensus_errors: dict[str, list[float]] = defaultdict(list)
    consensus_bloc_errors: list[float] = []
    firm_bloc_residuals: dict[str, list[float]] = defaultdict(list)

    # First pass: consensus errors and per-firm absolute accuracy.
    cycle_cache: list[tuple[dict, pd.DataFrame, pd.Series, float]] = []
    for cycle in cycles:
        matrix = final_poll_by_firm(cycle)
        actual = pd.Series(cycle["result"], dtype=float)
        consensus = matrix.mean(axis=0)
        for party in actual.index:
            party_consensus_errors[party].append(float(consensus[party] - actual[party]))
        right = right_parties(cycle)
        actual_right = float(actual[right].sum())
        consensus_bloc_error = float(consensus[right].sum() - actual_right)
        consensus_bloc_errors.append(consensus_bloc_error)
        cycle_cache.append((cycle, matrix, actual, consensus_bloc_error))

        for firm, row in matrix.iterrows():
            firm_mae[firm].append(float((row - actual).abs().mean()))

    all_mae = [value for values in firm_mae.values() for value in values]
    global_mae = float(np.mean(all_mae))
    reliability_mae: dict[str, float] = {}
    for firm, values in firm_mae.items():
        n = len(values)
        reliability_mae[firm] = (
            n * float(np.mean(values)) + RELIABILITY_PRIOR_CYCLES * global_mae
        ) / (n + RELIABILITY_PRIOR_CYCLES)

    # Field-wide signed party miss, one observation per election (not per poll).
    party_bias: dict[str, float] = {}
    for party, values in party_consensus_errors.items():
        n = len(values)
        party_bias[party] = (
            n / (n + PARTY_BIAS_PRIOR_ELECTIONS)
        ) * float(np.mean(values))

    # Field-wide bloc miss, then a firm's deviation from that election's field.
    n_cycles = len(consensus_bloc_errors)
    bloc_bias = (
        n_cycles / (n_cycles + BLOC_BIAS_PRIOR_ELECTIONS)
    ) * float(np.mean(consensus_bloc_errors))
    for cycle, matrix, actual, consensus_error in cycle_cache:
        right = right_parties(cycle)
        actual_right = float(actual[right].sum())
        for firm, row in matrix.iterrows():
            firm_error = float(row[right].sum() - actual_right)
            firm_bloc_residuals[firm].append(firm_error - consensus_error)

    firm_bloc_deviation: dict[str, float] = {}
    for firm, values in firm_bloc_residuals.items():
        n = len(values)
        firm_bloc_deviation[firm] = (
            n / (n + FIRM_BLOC_PRIOR_ELECTIONS)
        ) * float(np.mean(values))

    return TrainingStats(
        global_mae=global_mae,
        reliability_mae=reliability_mae,
        party_bias=party_bias,
        bloc_bias=bloc_bias,
        firm_bloc_deviation=firm_bloc_deviation,
        consensus_bloc_errors=consensus_bloc_errors,
    )


def firm_weights(firms: Iterable[str], stats: TrainingStats) -> pd.Series:
    # The +1 regularises the inverse-error transform and prevents a lucky firm
    # with very few elections from dominating.
    raw = {
        firm: 1.0 / (stats.reliability_mae.get(firm, stats.global_mae) ** 2 + 1.0)
        for firm in firms
    }
    series = pd.Series(raw, dtype=float)
    return series / series.sum()


def reconcile_to_bloc(
    values: pd.Series,
    right: list[str],
    target_right: float,
) -> pd.Series:
    values = values.clip(lower=0.0).copy()
    other = [p for p in values.index if p not in set(right)]
    right_sum = float(values[right].sum())
    other_sum = float(values[other].sum())
    if right_sum <= 0 or other_sum <= 0:
        raise ValueError("Cannot reconcile an empty bloc")
    values[right] *= target_right / right_sum
    values[other] *= (120.0 - target_right) / other_sum
    return values


def model_forecast(
    matrix: pd.DataFrame,
    sides: dict[str, str],
    stats: TrainingStats,
) -> tuple[pd.Series, float, pd.Series]:
    """Accuracy-weighted, signed-error-corrected seat forecast."""

    weights = firm_weights(matrix.index, stats)
    weighted = matrix.mul(weights, axis=0).sum(axis=0)

    # Party correction only transfers when the exact list identity recurs.
    corrected = weighted.copy()
    for party in corrected.index:
        corrected[party] -= stats.party_bias.get(party, 0.0)
    corrected = corrected.clip(lower=0.0)

    right = [p for p in matrix.columns if sides.get(p) == "rh"]
    corrected_firm_blocs = []
    corrected_firm_weights = []
    for firm, row in matrix.iterrows():
        raw_bloc = float(row[right].sum())
        correction = stats.bloc_bias + stats.firm_bloc_deviation.get(firm, 0.0)
        corrected_firm_blocs.append(raw_bloc - correction)
        corrected_firm_weights.append(float(weights[firm]))
    target_right = float(np.average(corrected_firm_blocs, weights=corrected_firm_weights))
    target_right = min(120.0, max(0.0, target_right))
    corrected = reconcile_to_bloc(corrected, right, target_right)
    return corrected, target_right, weights


def stable_party_bias_forecast(
    matrix: pd.DataFrame,
    stats: TrainingStats,
) -> tuple[pd.Series, pd.Series]:
    """Deployed prototype: reliability weights + stable-list bias correction.

    An independent bloc correction is intentionally not applied here.  The
    leave-one-election-out table tests that extra term separately; on these
    five elections it makes bloc error worse, so the safer model rejects it.
    """

    weights = firm_weights(matrix.index, stats)
    corrected = matrix.mul(weights, axis=0).sum(axis=0)
    for party in corrected.index:
        if party in STABLE_PARTY_LINEAGES:
            corrected[party] -= stats.party_bias.get(party, 0.0)
    corrected = corrected.clip(lower=0.0)
    corrected *= 120.0 / corrected.sum()
    return corrected, weights


def evaluate_forecast(forecast: pd.Series, cycle: dict) -> dict[str, float]:
    actual = pd.Series(cycle["result"], dtype=float)
    forecast = forecast.reindex(actual.index).fillna(0.0)
    right = right_parties(cycle)
    return {
        "party_mae": float((forecast - actual).abs().mean()),
        "party_rmse": float(np.sqrt(((forecast - actual) ** 2).mean())),
        "bloc_abs_error": abs(float(forecast[right].sum() - actual[right].sum())),
    }


def backtest(cycles: list[dict]) -> pd.DataFrame:
    rows: list[dict] = []
    for held_out in cycles:
        train = [cycle for cycle in cycles if cycle["id"] != held_out["id"]]
        stats = learn_stats(train)
        matrix = final_poll_by_firm(held_out)
        baseline = matrix.mean(axis=0)
        weighted = matrix.mul(firm_weights(matrix.index, stats), axis=0).sum(axis=0)
        stable_corrected, _ = stable_party_bias_forecast(matrix, stats)
        corrected, _, _ = model_forecast(matrix, held_out["sides"], stats)
        for name, forecast in [
            ("equal_latest", baseline),
            ("accuracy_weighted", weighted),
            ("weighted_stable_party_bias", stable_corrected),
            ("all_party_plus_bloc_sensitivity", corrected),
        ]:
            rows.append({"cycle": held_out["id"], "model": name, **evaluate_forecast(forecast, held_out)})
    return pd.DataFrame(rows)


def prospective_backtest(cycles: list[dict], min_train_elections: int = 2) -> pd.DataFrame:
    """Rolling-origin evaluation: train only on elections already observed.

    The first two cycles merely initialise the model.  Consequently only 2020,
    2021 and 2022 can be tested with at least two earlier elections; this is a
    much stricter but necessarily small prospective check.
    """

    rows: list[dict] = []
    for index in range(min_train_elections, len(cycles)):
        held_out = cycles[index]
        train = cycles[:index]
        stats = learn_stats(train)
        matrix = final_poll_by_firm(held_out)
        baseline = matrix.mean(axis=0)
        weighted = matrix.mul(firm_weights(matrix.index, stats), axis=0).sum(axis=0)
        stable_corrected, _ = stable_party_bias_forecast(matrix, stats)
        corrected, _, _ = model_forecast(matrix, held_out["sides"], stats)
        for name, forecast in [
            ("equal_latest", baseline),
            ("accuracy_weighted", weighted),
            ("weighted_stable_party_bias", stable_corrected),
            ("all_party_plus_bloc_sensitivity", corrected),
        ]:
            rows.append(
                {
                    "cycle": held_out["id"],
                    "n_train_elections": len(train),
                    "model": name,
                    **evaluate_forecast(forecast, held_out),
                }
            )
    return pd.DataFrame(rows)


CURRENT_PARTIES = [
    "Likud",
    "Yashar",
    "Beyachad",
    "The Democrats",
    "Joint List",
    "Otzma Yehudit",
    "Shas",
    "UTJ",
    "Yisrael Beiteinu",
    "Religious Zionist",
    "Ra'am",
    "Reservists-NEP",
    "Amcha Yisrael",
    "Blue & White",
]

CURRENT_SIDES = {
    "Likud": "rh",
    "Otzma Yehudit": "rh",
    "Shas": "rh",
    "UTJ": "rh",
    "Religious Zionist": "rh",
    "Amcha Yisrael": "rh",
    **{
        party: "cla"
        for party in CURRENT_PARTIES
        if party
        not in {
            "Likud",
            "Otzma Yehudit",
            "Shas",
            "UTJ",
            "Religious Zionist",
            "Amcha Yisrael",
        }
    },
}

# One row per outlet.  Values are seats in CURRENT_PARTIES order.  A zero is a
# reported below-threshold result or an unreported/non-running list, never a
# missing value.  All rows sum to 120.
CURRENT_OUTLET_POLLS = {
    "Kantar / Kan 11 / 2026-10-23": [20, 22, 14, 8, 9, 8, 7, 8, 8, 7, 5, 4, 0, 0],
    "Kantar / Israel Hayom / 2026-10-22": [21, 23, 14, 8, 9, 8, 8, 7, 7, 6, 5, 4, 0, 0],
    "Midgam / Channel 12 / 2026-10-23": [21, 23, 15, 10, 9, 8, 8, 7, 8, 6, 5, 0, 0, 0],
    "Midgam Project consortium / Channel 13 / 2026-10-23": [19, 22, 14, 10, 9, 8, 7, 8, 8, 8, 7, 0, 0, 0],
    "Direct Polls / i24 / 2026-10-22": [26, 21, 12, 8, 9, 8, 8, 7, 6, 6, 5, 0, 4, 0],
    "Shlomo Filber / Channel 14 / 2026-10-22": [30, 20, 11, 8, 8, 8, 9, 8, 5, 7, 6, 0, 0, 0],
    "Menachem Lazar / Maariv / 2026-10-22": [19, 21, 15, 10, 9, 7, 8, 7, 8, 7, 5, 4, 0, 0],
    "Menachem Lazar / Walla / 2026-10-19": [19, 23, 14, 9, 8, 8, 8, 7, 8, 6, 6, 4, 0, 0],
    "Maagar Mochot / 103FM / 2026-10-22": [17, 20, 14, 9, 9, 9, 7, 8, 7, 7, 5, 4, 4, 0],
    "Yossi Tatika / Zman Yisrael / 2026-10-22": [21, 23, 11, 8, 9, 8, 8, 8, 9, 6, 5, 4, 0, 0],
}

OUTLET_TO_FIRM = {
    "Kantar / Kan 11 / 2026-10-23": "Kantar",
    "Kantar / Israel Hayom / 2026-10-22": "Kantar",
    "Midgam / Channel 12 / 2026-10-23": "Midgam",
    # This is Midgam Project + The Madad + Stat-Net + Askaria, not the former
    # Camil Fuchs house.  It deliberately receives the generic prior.
    "Midgam Project consortium / Channel 13 / 2026-10-23": "Midgam Project consortium",
    "Direct Polls / i24 / 2026-10-22": "Direct Polls",
    "Shlomo Filber / Channel 14 / 2026-10-22": "Shlomo Filber",
    "Menachem Lazar / Maariv / 2026-10-22": "Menachem Lazar",
    "Menachem Lazar / Walla / 2026-10-19": "Menachem Lazar",
    "Maagar Mochot / 103FM / 2026-10-22": "Maagar Mochot",
    "Yossi Tatika / Zman Yisrael / 2026-10-22": "Yossi Tatika",
}


def current_firm_matrix() -> tuple[pd.DataFrame, pd.DataFrame]:
    outlets = pd.DataFrame.from_dict(
        CURRENT_OUTLET_POLLS, orient="index", columns=CURRENT_PARTIES, dtype=float
    )
    if not np.allclose(outlets.sum(axis=1).to_numpy(), 120.0):
        raise AssertionError("Every current outlet poll must sum to 120")
    outlets["firm"] = [OUTLET_TO_FIRM[index] for index in outlets.index]
    firms = outlets.groupby("firm").mean(numeric_only=True)
    return firms, outlets.drop(columns="firm")


def filber_family_cluster(matrix: pd.DataFrame) -> pd.DataFrame:
    """Sensitivity: treat i24 Direct Polls and Ch14 SF+ND as correlated.

    Their seat vectors are averaged before aggregation, so together they get a
    single house's influence.  The cluster inherits Direct Polls' historical
    reliability because the earlier completed-election data use that label.
    """

    required = {"Direct Polls", "Shlomo Filber"}
    if not required.issubset(matrix.index):
        raise ValueError("Both Filber-family rows are required")
    clustered = matrix.drop(index=list(required)).copy()
    clustered.loc["Direct Polls"] = matrix.loc[list(required)].mean(axis=0)
    return clustered


def largest_remainder(values: pd.Series, total: int = 120) -> pd.Series:
    floors = np.floor(values).astype(int)
    remaining = total - int(floors.sum())
    order = (values - floors).sort_values(ascending=False).index.tolist()
    rounded = floors.copy()
    if remaining > 0:
        for party in order[:remaining]:
            rounded[party] += 1
    elif remaining < 0:
        for party in reversed(order[: -remaining]):
            rounded[party] -= 1
    return rounded.astype(int)


def current_spread(firms: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"min_firm": firms.min(), "max_firm": firms.max()})


def pass_probabilities(matrix: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Weighted share of firms putting each list at 4+ seats."""

    return matrix.ge(4.0).mul(weights, axis=0).sum(axis=0)


def threshold_scenario(
    expected: pd.Series,
    sides: dict[str, str],
    passing: set[str],
    fixed_seats: dict[str, float] | None = None,
) -> pd.Series:
    """Convert expected seats into one coherent threshold scenario.

    Expected seats below four are meaningful (e.g. a 50% chance of four seats
    has expectation two) but are not a possible election result.  This helper
    sets failed lists to zero, optionally fixes a borderline passer at four,
    and redistributes within each bloc while preserving the model's bloc total.
    """

    fixed_seats = fixed_seats or {}
    output = pd.Series(0.0, index=expected.index)
    for side in ("rh", "cla"):
        members = [p for p in expected.index if sides[p] == side]
        target = float(expected[members].sum())
        survivors = [p for p in members if p in passing]
        fixed = {p: fixed_seats[p] for p in survivors if p in fixed_seats}
        free = [p for p in survivors if p not in fixed]
        fixed_total = float(sum(fixed.values()))
        if target < fixed_total or not free:
            raise ValueError("Invalid threshold scenario")
        for party, seats in fixed.items():
            output[party] = seats
        free_base = float(expected[free].sum())
        output[free] = expected[free] * ((target - fixed_total) / free_base)
    return output


def main() -> None:
    data = load_poll_data()
    cycles = completed_cycles(data)
    bt = backtest(cycles)
    print("LEAVE-ONE-ELECTION-OUT BACKTEST")
    print(bt.round(3).to_string(index=False))
    print("\nBACKTEST MEANS")
    print(bt.groupby("model")[["party_mae", "party_rmse", "bloc_abs_error"]].mean().round(3).to_string())
    rolling = prospective_backtest(cycles)
    print("\nPROSPECTIVE ROLLING-ORIGIN BACKTEST (ONLY PRIOR ELECTIONS USED)")
    print(rolling.round(3).to_string(index=False))
    print("\nPROSPECTIVE MEANS (3 held-out elections; small sample)")
    print(
        rolling.groupby("model")[["party_mae", "party_rmse", "bloc_abs_error"]]
        .mean()
        .round(3)
        .to_string()
    )

    stats = learn_stats(cycles)
    firms, outlets = current_firm_matrix()
    baseline = firms.mean(axis=0)
    forecast, weights = stable_party_bias_forecast(firms, stats)
    full_sensitivity, sensitivity_right, _ = model_forecast(firms, CURRENT_SIDES, stats)
    pass_prob = pass_probabilities(firms, weights)
    # A weighted house share close to 50% is not a calibrated probability.
    # Require a clear 60% house consensus for the single point scenario and
    # print a separate four-seat scenario for the borderline Reservists list.
    central_passing = set(pass_prob[pass_prob >= 0.60].index)
    central_fixed = {p: 4.0 for p in central_passing if forecast[p] < 4.0}
    central_scenario = threshold_scenario(
        forecast, CURRENT_SIDES, central_passing, fixed_seats=central_fixed
    )
    rounded = largest_remainder(central_scenario)

    reservists_pass = set(central_passing) | {"Reservists-NEP"}
    alternative = threshold_scenario(
        forecast,
        CURRENT_SIDES,
        reservists_pass,
        fixed_seats={"Reservists-NEP": 4.0},
    )
    alternative_rounded = largest_remainder(alternative)

    correlated_firms = filber_family_cluster(firms)
    correlated_forecast, correlated_weights = stable_party_bias_forecast(correlated_firms, stats)
    correlated_scenario = threshold_scenario(
        correlated_forecast,
        CURRENT_SIDES,
        central_passing,
        fixed_seats=central_fixed,
    )
    correlated_rounded = largest_remainder(correlated_scenario)
    spread = current_spread(firms)
    table = pd.DataFrame(
        {
            "baseline": baseline,
            "model": forecast,
            "rounded": rounded,
            "reservists_pass": alternative_rounded,
            "pass_prob_pct": pass_prob * 100.0,
            "firm_min": spread["min_firm"],
            "firm_max": spread["max_firm"],
        }
    ).sort_values(["model", "baseline"], ascending=False)

    right = [p for p in CURRENT_PARTIES if CURRENT_SIDES[p] == "rh"]
    print("\nTRAINED POLLSTER WEIGHTS")
    print((weights * 100).round(1).sort_values(ascending=False).to_string())
    print("\nSHRUNK HISTORICAL PARTY BIASES (poll minus result; exact recurring list only)")
    print(pd.Series(stats.party_bias).sort_values().round(3).to_string())
    print(f"\nShrunk historical right-bloc bias (poll minus result): {stats.bloc_bias:+.2f} seats")
    print("\nCURRENT FORECAST (source cutoff 2026-10-23)")
    print(table.round(2).to_string())
    print(
        f"\nRight/haredi bloc: baseline {baseline[right].sum():.2f}; "
        f"model {forecast[right].sum():.2f}; rounded {int(rounded[right].sum())}"
    )
    print(
        f"Other lists: baseline {120-baseline[right].sum():.2f}; "
        f"model {120-forecast[right].sum():.2f}; rounded {int(rounded.drop(index=right).sum())}"
    )
    print(
        f"Independent all-party + bloc correction sensitivity: "
        f"right/haredi {sensitivity_right:.2f} seats (not deployed; backtest is worse)."
    )
    print("\nFILBER-FAMILY CORRELATION SENSITIVITY")
    comparison = pd.DataFrame(
        {
            "independent_houses": forecast,
            "filber_family_clustered": correlated_forecast,
            "difference": correlated_forecast - forecast,
        }
    ).sort_values("independent_houses", ascending=False)
    print(comparison.round(3).to_string())
    print(
        f"Clustered right/haredi bloc: "
        f"{correlated_forecast[right].sum():.2f} seats "
        f"(vs {forecast[right].sum():.2f} when treated independently); "
        f"coherent rounded scenario {int(correlated_rounded[right].sum())}."
    )
    print("Clustered coherent rounded scenario:")
    print(correlated_rounded[correlated_rounded > 0].sort_values(ascending=False).to_string())
    print("Clustered model weights (%):")
    print((correlated_weights * 100).round(1).sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
