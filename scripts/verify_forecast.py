"""Reproduce the selected original forecast and verify its published seat table.

Run from the repository root after cloning the pinned historical dataset.
This verifies reproduction, not future predictive accuracy or the external election result.
"""

from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import forecast_2022_weighted as model
import forecast_prototype as base

EXPECTED = {
    "Likud": 25, "Yashar": 21, "Beyachad": 13, "Joint List": 9,
    "Shas": 9, "The Democrats": 8, "Otzma Yehudit": 8, "UTJ": 8,
    "Yisrael Beiteinu": 7, "Religious Zionist": 7, "Ra'am": 5,
}


def main():
    cycles, historical = model.cycle_2022()
    scores, _, actual = model.score_2022(historical)
    clusters = model.current_clusters()
    weights, _ = model.current_reliability_weights(clusters, scores)
    stats = base.learn_stats(cycles)
    selected_weights = model.force_filber_share(weights, 0.5)
    selected = model.forecast_from_weights(clusters, selected_weights, stats, True)
    empirical = model.forecast_from_weights(clusters, weights, stats, True)

    if not np.isclose(weights.sum(), 1) or not np.isclose(selected_weights.sum(), 1):
        raise AssertionError("Weights must sum to one")
    if not np.isclose(selected_weights["Direct Polls"], 0.5):
        raise AssertionError("Selected Filber weight must be 50%")
    if not np.isclose(actual.sum(), 120):
        raise AssertionError("Historical modeled seats must total 120")
    for result in (selected, empirical):
        if result.rounded.sum() != 120 or (result.rounded < 0).any():
            raise AssertionError("Forecast must contain 120 nonnegative integer seats")
        if (result.rounded.loc[list(model.ASSUMED_FAILURES)] != 0).any():
            raise AssertionError("Assumed failing lists must receive zero")
    positive = {p: int(v) for p, v in selected.rounded.items() if v > 0}
    if positive != EXPECTED:
        raise AssertionError(f"Forecast differs from original report: {positive}")
    right = [p for p in base.CURRENT_PARTIES if base.CURRENT_SIDES[p] == "rh"]
    if selected.rounded[right].sum() != 57 or empirical.rounded[right].sum() != 54:
        raise AssertionError("Bloc totals differ from original report")
    if empirical.rounded["Likud"] != 22:
        raise AssertionError("Empirical scenario differs from original report")

    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    selected.rounded.rename("forecast_seats").to_csv(output / "final-forecast.csv")
    selected_weights.rename("weight").to_csv(output / "final-weights.csv")
    scores.to_csv(output / "2022-scorecard.csv")
    evidence = {
        "historical_commit": "e785b75f19e4d855ee8de3b100cef73ddb8bca2a",
        "historical_cycles": [c["id"] for c in cycles],
        "modeled_2022_lists": len(actual),
        "empirical_filber_weight": float(weights["Direct Polls"]),
        "selected_filber_weight": float(selected_weights["Direct Polls"]),
        "selected_weight_sum": float(selected_weights.sum()),
        "selected_likud": int(selected.rounded["Likud"]),
        "selected_right_haredi": int(selected.rounded[right].sum()),
        "selected_total_seats": int(selected.rounded.sum()),
        "empirical_likud": int(empirical.rounded["Likud"]),
        "empirical_right_haredi": int(empirical.rounded[right].sum()),
        "full_seat_table_matches_report": True,
    }
    (output / "verification.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
