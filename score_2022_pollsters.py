"""Score each pollster's final 2022 pre-election poll, including threshold misses.

The scored universe is every list represented in the final-result row.  Lists
that failed the threshold have an actual seat count of zero, so a projected
four or five seats is penalised directly in MAE/MSE.  Election-day exit polls
are excluded.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import forecast_prototype as fp  # noqa: E402


PRIOR_PSEUDO_ELECTIONS = 2.0
ERROR_FLOOR_SEATS2 = 1.0


def last_dates(cycle: dict, window_days: int = 14) -> pd.Series:
    polls = pd.DataFrame(cycle["polls"])
    polls["d"] = pd.to_datetime(polls["d"])
    election = pd.Timestamp(cycle["election"])
    keep = (polls["d"] < election) & (
        polls["d"] >= election - pd.Timedelta(days=window_days)
    )
    return polls.loc[keep].groupby("f")["d"].max()


def score_2022() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    data = fp.load_poll_data()
    cycle = next(c for c in fp.completed_cycles(data) if c["id"] == "2022")
    matrix = fp.final_poll_by_firm(cycle)
    actual = pd.Series(cycle["result"], dtype=float)
    residuals = matrix.subtract(actual, axis="columns")
    right = fp.right_parties(cycle)

    predicted_pass = matrix.ge(4.0)
    actual_pass = actual.gt(0.0)
    tp = predicted_pass.loc[:, actual_pass].sum(axis=1)
    fn = (~predicted_pass.loc[:, actual_pass]).sum(axis=1)
    fp_count = predicted_pass.loc[:, ~actual_pass].sum(axis=1)
    tn = (~predicted_pass.loc[:, ~actual_pass]).sum(axis=1)

    mse = residuals.pow(2).mean(axis=1)
    field_mse = float(mse.mean())
    shrunk_mse = (
        mse + PRIOR_PSEUDO_ELECTIONS * field_mse
    ) / (1.0 + PRIOR_PSEUDO_ELECTIONS)
    raw_quality = 1.0 / (shrunk_mse + ERROR_FLOOR_SEATS2)
    weights = raw_quality / raw_quality.sum()

    dates = last_dates(cycle).reindex(matrix.index)
    metrics = pd.DataFrame(
        {
            "last_poll": dates.dt.strftime("%Y-%m-%d"),
            "mae_all_lists": residuals.abs().mean(axis=1),
            "rmse_all_lists": np.sqrt(mse),
            "signed_mean_error": residuals.mean(axis=1),
            "threshold_TP": tp,
            "threshold_TN": tn,
            "threshold_FP": fp_count,
            "threshold_FN": fn,
            "threshold_misses": fp_count + fn,
            "right_poll": matrix[right].sum(axis=1),
            "right_actual": float(actual[right].sum()),
            "right_signed_error": matrix[right].sum(axis=1) - actual[right].sum(),
            "shrunk_mse": shrunk_mse,
            "weight_pct": weights * 100.0,
        }
    ).sort_values("weight_pct", ascending=False)
    return metrics, residuals, actual


def main() -> None:
    metrics, residuals, actual = score_2022()
    print("2022 FINAL PRE-ELECTION POLLSTER SCORECARD")
    print(metrics.round(3).to_string())
    print("\nACTUAL RESULT (0 = FAILED THRESHOLD)")
    print(actual.to_string())
    print("\nSIGNED PARTY ERRORS: POLL MINUS RESULT")
    print(residuals.to_string())
    print("\nWEIGHT RULE")
    print(
        "MSE includes all final-ballot lists, including failures at 0; "
        "MSE is shrunk toward the seven-firm mean using two neutral "
        "pseudo-elections, then quality = 1 / (shrunk_MSE + 1 seat^2)."
    )


if __name__ == "__main__":
    main()
