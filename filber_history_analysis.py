"""Compare final pre-election Direct Polls calls with the rest of the field."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_JS = ROOT / "external" / "israel-polls-dashboard" / "data.js"


def load_data() -> dict:
    text = DATA_JS.read_text(encoding="utf-8")
    return json.loads(text.split("=", 1)[1].strip().rstrip(";"))


def latest_matrix(cycle: dict, window_days: int = 14) -> tuple[pd.DataFrame, dict[str, str]]:
    frame = pd.DataFrame(cycle["polls"])
    frame["d"] = pd.to_datetime(frame["d"])
    election = pd.Timestamp(cycle["election"])
    frame = frame[(frame["d"] < election) & (frame["d"] >= election - pd.Timedelta(days=window_days))]
    frame = frame.groupby(["d", "f", "p"], as_index=False)["s"].mean()
    last_dates = frame.groupby("f")["d"].max()
    frame = frame[frame["d"].eq(frame["f"].map(last_dates))]
    parties = list(cycle["result"])
    matrix = frame.pivot_table(index="f", columns="p", values="s", aggfunc="mean")
    matrix = matrix.reindex(columns=parties, fill_value=0.0).fillna(0.0).astype(float)
    return matrix, {firm: day.date().isoformat() for firm, day in last_dates.items()}


def metrics(pred: pd.Series, actual: pd.Series) -> dict[str, float]:
    seated = actual > 0
    return {
        "mae_all": float((pred - actual).abs().mean()),
        "rmse_all": float(np.sqrt(((pred - actual) ** 2).mean())),
        "mae_seated": float((pred[seated] - actual[seated]).abs().mean()),
        "rmse_seated": float(np.sqrt(((pred[seated] - actual[seated]) ** 2).mean())),
    }


def main() -> None:
    data = load_data()
    rows = []
    detail = []
    for cycle in data["cycles"]:
        if cycle["id"] not in {"2020", "2021", "2022"}:
            continue
        matrix, dates = latest_matrix(cycle)
        actual = pd.Series(cycle["result"], dtype=float)
        right = [party for party in actual.index if cycle["sides"].get(party) == "rh"]
        actual_bloc = float(actual[right].sum())
        direct = matrix.loc["Direct Polls"]
        field = matrix.drop(index="Direct Polls").mean(axis=0)
        for name, pred in [("Direct Polls", direct), ("Non-Filber field", field)]:
            m = metrics(pred, actual)
            pred_bloc = float(pred[right].sum())
            rows.append(
                {
                    "cycle": cycle["id"],
                    "source": name,
                    "last_date": dates["Direct Polls"] if name == "Direct Polls" else min(
                        dates[f] for f in matrix.index if f != "Direct Polls"
                    ) + ".." + max(dates[f] for f in matrix.index if f != "Direct Polls"),
                    **m,
                    "bloc_prediction": pred_bloc,
                    "bloc_actual": actual_bloc,
                    "bloc_signed_error": pred_bloc - actual_bloc,
                    "bloc_abs_error": abs(pred_bloc - actual_bloc),
                }
            )
        for party in actual.index:
            detail.append(
                {
                    "cycle": cycle["id"],
                    "party": party,
                    "actual": actual[party],
                    "direct": direct[party],
                    "field": field[party],
                    "direct_abs_error": abs(direct[party] - actual[party]),
                    "field_abs_error": abs(field[party] - actual[party]),
                }
            )

        rankings = []
        for firm, pred in matrix.iterrows():
            rankings.append((firm, metrics(pred, actual)["mae_all"]))
        rankings.sort(key=lambda item: item[1])
        print(f"\n{cycle['id']} firm MAE ranking (all final-ballot lists):")
        for rank, (firm, mae) in enumerate(rankings, 1):
            marker = " <DIRECT>" if firm == "Direct Polls" else ""
            print(f"{rank:2d}. {firm:25s} {mae:.3f}{marker}  last={dates[firm]}")

    summary = pd.DataFrame(rows)
    print("\nSUMMARY")
    print(summary.round(3).to_string(index=False))
    print("\nTHREE-ELECTION MEANS")
    print(
        summary.groupby("source")[
            ["mae_all", "rmse_all", "mae_seated", "rmse_seated", "bloc_abs_error"]
        ].mean().round(3).to_string()
    )
    details = pd.DataFrame(detail)
    print("\nPARTY DETAIL")
    print(details.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
