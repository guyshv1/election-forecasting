"""Sensitivity analysis for a Filber-weighted subjective election scenario.

This module deliberately keeps three objects separate:

1. the evidence-first prototype in ``forecast_prototype.py``;
2. an empirical two-expert blend (Filber family versus the rest of the field);
3. the user's hard assumptions that Amcha Yisrael and Reservists-NEP fail.

The historical Filber-family evidence contains only Direct Polls' final
pre-election polls for 2020, 2021 and 2022.  That is far too little evidence
for a stable house-effect estimate, so the results below are a sensitivity
scenario, not a calibrated posterior forecast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import forecast_prototype as base


HISTORICAL_FILBER_CYCLES = ("2020", "2021", "2022")
ASSUMED_FAILURES = {"Amcha Yisrael", "Reservists-NEP", "Blue & White"}


def historical_comparison(cycles: list[dict]) -> pd.DataFrame:
    """Compare Direct Polls with the mean of all other final-window houses."""

    by_id = {cycle["id"]: cycle for cycle in cycles}
    rows: list[dict] = []
    for cycle_id in HISTORICAL_FILBER_CYCLES:
        cycle = by_id[cycle_id]
        matrix = base.final_poll_by_firm(cycle)
        actual = pd.Series(cycle["result"], dtype=float)
        direct = matrix.loc["Direct Polls"]
        field = matrix.drop(index="Direct Polls").mean(axis=0)
        right = base.right_parties(cycle)
        rows.append(
            {
                "cycle": cycle_id,
                "direct_party_mae": float((direct - actual).abs().mean()),
                "field_party_mae": float((field - actual).abs().mean()),
                "direct_party_mse": float(((direct - actual) ** 2).mean()),
                "field_party_mse": float(((field - actual) ** 2).mean()),
                "direct_right": float(direct[right].sum()),
                "field_right": float(field[right].sum()),
                "actual_right": float(actual[right].sum()),
            }
        )
    result = pd.DataFrame(rows)
    result["direct_bloc_abs_error"] = (
        result["direct_right"] - result["actual_right"]
    ).abs()
    result["field_bloc_abs_error"] = (
        result["field_right"] - result["actual_right"]
    ).abs()
    return result


def inverse_mse_weight(direct_mse: float, field_mse: float) -> float:
    """Normalised inverse-MSE weight assigned to the Direct/Filber expert."""

    direct_precision = 1.0 / direct_mse
    field_precision = 1.0 / field_mse
    return direct_precision / (direct_precision + field_precision)


def expert_forecasts(cycles: list[dict]) -> tuple[pd.Series, pd.Series]:
    """Return field-only and one-cluster Filber-family current forecasts."""

    stats = base.learn_stats(cycles)
    firms, _ = base.current_firm_matrix()
    field = firms.drop(index=["Direct Polls", "Shlomo Filber"])
    filber = firms.loc[["Direct Polls", "Shlomo Filber"]].mean(axis=0).to_frame().T
    # Historical completed-election rows are called Direct Polls.  The 2026
    # family average inherits that label once, rather than being counted twice.
    filber.index = ["Direct Polls"]
    field_forecast, _ = base.stable_party_bias_forecast(field, stats)
    filber_forecast, _ = base.stable_party_bias_forecast(filber, stats)
    return field_forecast, filber_forecast


def coherent_hard_failure_scenario(
    expected: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Set assumed failures to zero and return continuous and rounded seats."""

    passing = set(expected.index) - ASSUMED_FAILURES
    continuous = base.threshold_scenario(expected, base.CURRENT_SIDES, passing)
    return continuous, base.largest_remainder(continuous)


def main() -> None:
    data = base.load_poll_data()
    cycles = base.completed_cycles(data)
    history = historical_comparison(cycles)

    party_weight = inverse_mse_weight(
        float(history["direct_party_mse"].mean()),
        float(history["field_party_mse"].mean()),
    )
    direct_bloc_mse = float(
        ((history["direct_right"] - history["actual_right"]) ** 2).mean()
    )
    field_bloc_mse = float(
        ((history["field_right"] - history["actual_right"]) ** 2).mean()
    )
    bloc_weight = inverse_mse_weight(direct_bloc_mse, field_bloc_mse)

    field_forecast, filber_forecast = expert_forecasts(cycles)
    right = [
        party
        for party in base.CURRENT_PARTIES
        if base.CURRENT_SIDES[party] == "rh"
    ]

    # The evidence-first clustered model is retained as the reference.
    stats = base.learn_stats(cycles)
    firms, _ = base.current_firm_matrix()
    evidence_forecast, _ = base.stable_party_bias_forecast(
        base.filber_family_cluster(firms), stats
    )

    scenarios: list[tuple[str, float | None, pd.Series]] = [
        ("evidence_first_clustered", None, evidence_forecast),
        ("equal_two_expert_subjective", 0.5, 0.5 * field_forecast + 0.5 * filber_forecast),
        (
            "party_inverse_mse_filber_weight",
            party_weight,
            (1.0 - party_weight) * field_forecast + party_weight * filber_forecast,
        ),
        (
            "bloc_inverse_mse_filber_weight",
            bloc_weight,
            (1.0 - bloc_weight) * field_forecast + bloc_weight * filber_forecast,
        ),
    ]

    # How much Filber-family influence is needed for the requested Likud level?
    weight_for_unrounded_25 = float(
        (25.0 - field_forecast["Likud"])
        / (filber_forecast["Likud"] - field_forecast["Likud"])
    )
    weight_for_rounded_25: float | None = None
    for weight in np.linspace(0.0, 1.0, 1001):
        expected = (1.0 - weight) * field_forecast + weight * filber_forecast
        _, rounded = coherent_hard_failure_scenario(expected)
        if int(rounded["Likud"]) >= 25:
            weight_for_rounded_25 = float(weight)
            break
    assert weight_for_rounded_25 is not None

    print("HISTORICAL DIRECT POLLS VS NON-FILBER FIELD")
    print(history.round(3).to_string(index=False))
    print("\nTHREE-ELECTION SUMMARY")
    print(
        f"Party MAE: Direct {history['direct_party_mae'].mean():.3f}; "
        f"field {history['field_party_mae'].mean():.3f}"
    )
    print(
        f"Bloc MAE: Direct {history['direct_bloc_abs_error'].mean():.3f}; "
        f"field {history['field_bloc_abs_error'].mean():.3f}"
    )
    print(f"Inverse party-MSE Filber weight: {party_weight:.3f}")
    print(f"Inverse bloc-MSE Filber weight: {bloc_weight:.3f}")
    print(
        f"Filber weight required for Likud expected seats >=25 before threshold "
        f"redistribution: {weight_for_unrounded_25:.3f}"
    )
    print(
        f"Filber weight required for a rounded Likud 25 after the two assumed "
        f"failures: {weight_for_rounded_25:.3f}"
    )

    print("\nCURRENT SENSITIVITY SCENARIOS (ASSUME AMCHA + RESERVISTS FAIL)")
    summaries: list[dict] = []
    for label, weight, expected in scenarios:
        continuous, rounded = coherent_hard_failure_scenario(expected)
        summaries.append(
            {
                "scenario": label,
                "filber_weight": weight,
                "likud_expected_before_failures": float(expected["Likud"]),
                "likud_continuous_after_failures": float(continuous["Likud"]),
                "likud_rounded": int(rounded["Likud"]),
                "right_rounded": int(rounded[right].sum()),
            }
        )
        print(f"\n{label}")
        if weight is not None:
            print(f"Filber-family weight: {weight:.1%}")
        print(rounded[rounded > 0].sort_values(ascending=False).to_string())
    print("\nSUMMARY")
    print(pd.DataFrame(summaries).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
