"""2026 Knesset forecast weighted by each pollster's 2022 final-poll accuracy.

This is a deliberately transparent sensitivity model requested by the user.
It uses only the final pre-election poll from each house in the 14 days before
the 2022 election to estimate relative reliability.  Every final-ballot list
is scored, including lists that ultimately missed the threshold (actual seats
zero).  Thus a predicted four-seat Meretz result versus the actual zero is a
four-seat error and contributes 16 to squared error; threshold mistakes are
not hidden or scored only among the parties that won seats.

The 2022 sample is one election, so house MSE is shrunk halfway toward the
2022 field mean.  New or materially changed 2026 houses receive the field
mean.  Duplicate outlets are averaged within house, and Direct Polls/i24 plus
Shlomo Filber+NEXT DATA/Channel 14 form one correlated Filber-family cluster.

The primary output also retains the earlier prototype's strongly-shrunk
multi-election correction for only four stable party lineages (Likud, Shas,
UTJ, Yisrael Beiteinu), then applies the user's hard assumption that Amcha
Yisrael and Reservists-NEP fail.  A no-bias-correction ablation and a 50%
Filber-prior sensitivity are printed separately.

This is a seat-space prototype, not a calibrated vote-share posterior.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import forecast_prototype as base


TARGET_CYCLE = "2022"
FINAL_WINDOW_DAYS = 14
MSE_PRIOR_STRENGTH = 1.0  # one field-average pseudo-election per pollster
ASSUMED_FAILURES = {"Amcha Yisrael", "Reservists-NEP", "Blue & White"}

# Current clusters -> the genuinely comparable 2022 house.  The two omitted
# current houses are new/materially changed and deliberately receive the field
# mean rather than inheriting an outlet's former pollster record.
CURRENT_TO_2022 = {
    "Direct Polls": "Direct Polls",  # correlated Filber-family cluster
    "Kantar": "Kantar",
    "Maagar Mochot": "Maagar Mochot",
    "Menachem Lazar": "Panels Politics",
    "Midgam": "Midgam",
    "Midgam Project consortium": None,
    "Yossi Tatika": None,
}


@dataclass(frozen=True)
class ForecastResult:
    expected_before_failures: pd.Series
    continuous_after_failures: pd.Series
    rounded: pd.Series
    weights: pd.Series


def cycle_2022() -> tuple[list[dict], dict]:
    data = base.load_poll_data()
    cycles = base.completed_cycles(data)
    return cycles, next(cycle for cycle in cycles if cycle["id"] == TARGET_CYCLE)


def final_dates(cycle: dict) -> pd.Series:
    """Return each house's final campaign-poll date in the fixed window."""

    frame = pd.DataFrame(cycle["polls"])
    frame["d"] = pd.to_datetime(frame["d"])
    election = pd.Timestamp(cycle["election"])
    frame = frame[
        (frame["d"] < election)
        & (frame["d"] >= election - pd.Timedelta(days=FINAL_WINDOW_DAYS))
    ]
    return frame.groupby("f")["d"].max()


def score_2022(cycle: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Score every final-list seat and threshold outcome for each 2022 house."""

    matrix = base.final_poll_by_firm(cycle, window_days=FINAL_WINDOW_DAYS)
    actual = pd.Series(cycle["result"], dtype=float)
    dates = final_dates(cycle)
    actual_pass = actual.gt(0.0)
    right = base.right_parties(cycle)
    rows: list[dict] = []

    for firm, poll in matrix.iterrows():
        residual = poll - actual
        predicted_pass = poll.ge(4.0)
        true_positive = int((predicted_pass & actual_pass).sum())
        true_negative = int((~predicted_pass & ~actual_pass).sum())
        false_positive = int((predicted_pass & ~actual_pass).sum())
        false_negative = int((~predicted_pass & actual_pass).sum())
        rows.append(
            {
                "firm": firm,
                "last_poll": dates.get(firm),
                "mae_all_lists": float(residual.abs().mean()),
                "mse_all_lists": float((residual**2).mean()),
                "rmse_all_lists": float(np.sqrt((residual**2).mean())),
                "threshold_tp": true_positive,
                "threshold_tn": true_negative,
                "threshold_fp": false_positive,
                "threshold_fn": false_negative,
                "threshold_misses": false_positive + false_negative,
                "right_poll": float(poll[right].sum()),
                "right_actual": float(actual[right].sum()),
                "right_signed_error": float(residual[right].sum()),
                "right_abs_error": abs(float(residual[right].sum())),
            }
        )

    scores = pd.DataFrame(rows).set_index("firm").sort_values("mse_all_lists")
    return scores, matrix, actual


def current_clusters() -> pd.DataFrame:
    """Return seven approximately independent 2026 polling clusters."""

    firms, _ = base.current_firm_matrix()
    return base.filber_family_cluster(firms)


def current_reliability_weights(
    clusters: pd.DataFrame,
    scores: pd.DataFrame,
    prior_strength: float = MSE_PRIOR_STRENGTH,
) -> tuple[pd.Series, pd.DataFrame]:
    """Map 2022 all-list MSE to current clusters with one-election shrinkage."""

    field_mse = float(scores["mse_all_lists"].mean())
    diagnostics: list[dict] = []
    for current_firm in clusters.index:
        historical_firm = CURRENT_TO_2022[current_firm]
        has_direct_record = historical_firm is not None
        observed_mse = (
            float(scores.loc[historical_firm, "mse_all_lists"])
            if has_direct_record
            else field_mse
        )
        # With one observed election and one pseudo-election at the field mean,
        # an established house is 50% own score / 50% field score.  A new house
        # stays exactly at the field mean.
        n_observed = 1.0 if has_direct_record else 0.0
        shrunk_mse = (
            n_observed * observed_mse + prior_strength * field_mse
        ) / (n_observed + prior_strength)
        diagnostics.append(
            {
                "current_cluster": current_firm,
                "mapped_2022_house": historical_firm or "new/generic",
                "observed_2022_mse": observed_mse if has_direct_record else np.nan,
                "field_2022_mse": field_mse,
                "shrunk_mse": shrunk_mse,
                "precision": 1.0 / shrunk_mse,
            }
        )

    diag = pd.DataFrame(diagnostics).set_index("current_cluster")
    weights = diag["precision"] / diag["precision"].sum()
    diag["weight"] = weights
    return weights, diag


def stable_lineage_correction(
    expected: pd.Series,
    stats: base.TrainingStats,
) -> pd.Series:
    """Retain only the previous model's strongly-shrunk stable-party bias."""

    corrected = expected.copy()
    for party in base.STABLE_PARTY_LINEAGES:
        if party in corrected.index:
            corrected[party] -= stats.party_bias.get(party, 0.0)
    corrected = corrected.clip(lower=0.0)
    return corrected * (120.0 / corrected.sum())


def hard_fail_globally(expected: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Set assumed failures to zero, then redistribute seats across all passers.

    In a vote-share model, votes cast for failed lists are wasted and every
    passing list's effective share increases.  Global rescaling is a closer
    seat-space approximation than transferring those seats only inside the
    failed list's political bloc.
    """

    output = expected.copy()
    output.loc[list(ASSUMED_FAILURES)] = 0.0
    if output.sum() <= 0:
        raise ValueError("No passing parties remain")
    output *= 120.0 / output.sum()
    return output, base.largest_remainder(output)


def forecast_from_weights(
    clusters: pd.DataFrame,
    weights: pd.Series,
    stats: base.TrainingStats,
    apply_prior_corrections: bool,
) -> ForecastResult:
    expected = clusters.mul(weights, axis=0).sum(axis=0)
    if apply_prior_corrections:
        expected = stable_lineage_correction(expected, stats)
    continuous, rounded = hard_fail_globally(expected)
    return ForecastResult(expected, continuous, rounded, weights)


def force_filber_share(weights: pd.Series, share: float) -> pd.Series:
    """Set the one Filber-family cluster to a chosen total influence."""

    if not 0.0 < share < 1.0:
        raise ValueError("Filber share must be between zero and one")
    others = weights.drop(index="Direct Polls")
    adjusted = others * ((1.0 - share) / others.sum())
    adjusted.loc["Direct Polls"] = share
    return adjusted.reindex(weights.index)


def minimum_filber_share_for_likud_25(
    clusters: pd.DataFrame,
    empirical_weights: pd.Series,
    stats: base.TrainingStats,
) -> float:
    for share in np.linspace(float(empirical_weights["Direct Polls"]), 0.95, 1001):
        candidate = force_filber_share(empirical_weights, float(share))
        result = forecast_from_weights(clusters, candidate, stats, True)
        if int(result.rounded["Likud"]) >= 25:
            return float(share)
    raise RuntimeError("Likud never reaches 25 in sensitivity grid")


def print_forecast(label: str, result: ForecastResult) -> None:
    right = [
        party for party in base.CURRENT_PARTIES if base.CURRENT_SIDES[party] == "rh"
    ]
    print(f"\n{label}")
    print(result.rounded[result.rounded > 0].sort_values(ascending=False).to_string())
    print(
        f"Right/haredi bloc: {int(result.rounded[right].sum())}; "
        f"other lists: {int(result.rounded.drop(index=right).sum())}; "
        f"Likud expected {result.continuous_after_failures['Likud']:.2f}"
    )


def main() -> None:
    cycles, election_2022 = cycle_2022()
    scores, matrix_2022, actual_2022 = score_2022(election_2022)
    clusters = current_clusters()
    weights, mapping = current_reliability_weights(clusters, scores)
    stats = base.learn_stats(cycles)

    no_bias = forecast_from_weights(clusters, weights, stats, False)
    primary = forecast_from_weights(clusters, weights, stats, True)
    prior_50_weights = force_filber_share(weights, 0.50)
    prior_50 = forecast_from_weights(clusters, prior_50_weights, stats, True)
    min_share = minimum_filber_share_for_likud_25(clusters, weights, stats)

    print("2022 FINAL-POLL ACCURACY — ALL FINAL-BALLOT LISTS")
    print(scores.round(3).to_string())
    print("\n2022 ACTUAL SEATS (zero = failed threshold)")
    print(actual_2022.sort_values(ascending=False).to_string())
    print("\n2022 FINAL POLL MATRIX")
    print(matrix_2022.to_string())
    print(
        "\nThreshold note: every scored 2022 house correctly classified 12/13 "
        "final-ballot lists and falsely projected Meretz to pass; no house had "
        "a false negative.  The Meretz miss is already included in all-list "
        "MSE/RMSE and therefore in the weights."
    )

    print("\nCURRENT 2026 CLUSTER MAPPING AND 2022-BASED WEIGHTS")
    display = mapping.copy()
    display["weight_pct"] = 100.0 * display["weight"]
    print(
        display[
            [
                "mapped_2022_house",
                "observed_2022_mse",
                "field_2022_mse",
                "shrunk_mse",
                "weight_pct",
            ]
        ].round(3).to_string()
    )

    print_forecast("ABLATION: 2022 RELIABILITY WEIGHTS ONLY", no_bias)
    print_forecast(
        "PRIMARY: 2022 WEIGHTS + PREVIOUS STABLE-PARTY CORRECTIONS + HARD FAILURES",
        primary,
    )
    print_forecast("USER-PRIOR SENSITIVITY: FILBER FAMILY = 50%", prior_50)
    print(
        f"\nEmpirical 2022-derived Filber-family cluster weight: "
        f"{weights['Direct Polls']:.1%}"
    )
    print(
        f"Minimum Filber-family share for rounded Likud >=25 under this model: "
        f"{min_share:.1%}"
    )


if __name__ == "__main__":
    main()
