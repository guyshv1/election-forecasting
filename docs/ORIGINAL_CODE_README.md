# guy_scheuerman_prediction — Israel 2026 Election Forecast

This repository contains the code for a weighted forecast of the 2026 Israeli election. The selected final scenario gives the Filber-family polling cluster 50 percent of the model weight.

## Method

1. Score each polling house against the official 2022 result using its last poll in the 14 days before election day.
2. Calculate mean squared error over every final-ballot list. A list that failed to cross the threshold receives an actual result of zero seats.
3. Shrink each pollster's 2022 MSE halfway toward the polling-field average to reduce overfitting to one election.
4. Assign empirical reliability weights in inverse proportion to the shrunken MSE and group related polls into clusters.
5. Apply strongly shrunk historical corrections only to stable party lineages with comparable observations across elections.
6. In the selected scenario, assign 50 percent to the Filber-family cluster and distribute the remaining 50 percent among the other clusters according to their empirical reliability.
7. Set Amcha Yisrael, Reservists-Economic and Blue and White to zero under the stated threshold assumptions, rescale the surviving estimates to 120 seats and apply largest-remainder rounding.

The resulting conditional point forecast gives Likud 25 seats and the right-Haredi bloc 57 seats. The 50 percent Filber weight is an explicit modelling judgment, not a value estimated mechanically from the 2022 data.

## Files

- `forecast_prototype.py` contains historical data cleaning, party mappings, stable-party corrections and shared utilities.
- `score_2022_pollsters.py` provides an alternative diagnostic scorecard for the final 2022 polls. It uses a stronger two-pseudo-election shrinkage rule and an error floor, so it is not the estimator used for the final forecast.
- `forecast_2022_weighted.py` estimates the 2022-based reliability weights and produces the selected 50 percent scenario.
- `filber_prior_scenario.py` evaluates alternative Filber-family mixture weights.
- `filber_history_analysis.py` summarizes the historical Filber-family record.

## Setup

Use Python 3.10 or later.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
git clone https://github.com/YardenMorad2003/israel-polls-dashboard.git external/israel-polls-dashboard
git -C external/israel-polls-dashboard checkout e785b75f19e4d855ee8de3b100cef73ddb8bca2a
python forecast_2022_weighted.py
```

The historical dataset is cloned separately and is intentionally excluded from this repository. It comes from Yarden Morad's `israel-polls-dashboard`, is derived from Wikipedia and is distributed under CC BY-SA 4.0. The pinned commit above makes the historical input reproducible without copying the upstream repository into this one.

The current polling snapshot is stored directly in `forecast_prototype.py` and has a cutoff of 23 October 2026. The repository therefore reproduces the fixed forecast described here; it does not download live polling data.

## Data sources

- [Official historical election results](https://data.gov.il/he/datasets/central-election-committee/votes-knesset)
- [Final 2026 polling table and source links](https://israelielections.com/2026/polls/)
- [Structured 2026 polling dataset](https://huggingface.co/datasets/danielrosehill/Israel-Election-2026-Polls)
- [Historical polling dataset and dashboard](https://github.com/YardenMorad2003/israel-polls-dashboard)
- [Knesset explanation of the electoral threshold and Bader-Ofer method](https://main.knesset.gov.il/EN/About/Lexicon/pages/seats.aspx)

## Limitations

The pollster weights rely heavily on one election, polling errors can be correlated across firms and parties, and the current implementation works in seat space rather than reproducing the complete vote-share and Bader-Ofer process. The output is a conditional point forecast rather than a calibrated probability distribution.

## AI assistance

Codex assisted with data processing, implementation, verification and English drafting. The modelling assumptions, including the threshold judgments and the 50 percent Filber-family weight, were selected by the project author.
