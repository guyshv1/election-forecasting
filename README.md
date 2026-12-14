# Election Forecasting — 1st Place at Hebrew University

**1st place — 26th Knesset Election Forecasting Competition**  
Department of Statistics and Data Science, The Hebrew University of Jerusalem.

## Start here

| My final presentation | Instructor-published competition results |
|---|---|
| **[View the final slides — PDF](docs/election-forecasting-hebrew.pdf)** | **[View the official competition leaderboard](https://barakino.github.io/election-2026-results/)** |
| [Download the original PowerPoint](docs/election-forecasting-hebrew.pptx) · [Original shared presentation](https://drive.google.com/file/d/1fHFsG3exbOVf0LrBeYLp1QUVgVF3UbA8/view) | [Instructor's GitHub results repository — barakino/election-2026-results](https://github.com/barakino/election-2026-results) |

The presentation explains my model and reviews its errors after the election.
The instructor's results site is the external source for the competition ranking.
The turnout forecast broke a tie on the seat-prediction score with the runner-up.

**A poll-aggregation and historical-calibration project by Guy Scheuerman.**

For implementation details: [full methodology](docs/original-methodology.md) ·
[full report — PDF](docs/forecast-report.pdf) · [reproducibility checks](docs/VALIDATION.md).

## Approach

- Combine **10 polls into seven pollster groups**; average polls within a group.
- Calibrate baseline pollster weights using their last pre-election polls in **2022**.
- Shrink each pollster's mean squared error halfway toward the average error, then
  normalize inverse-error weights.
- Apply a deliberate final **50% weight to the Filber group**; distribute the remaining
  weight across the other groups proportionally to their baseline weights.
- Adjust historical bias in four stable party lists using **five elections, 2019–2022**.
- Apply explicit threshold assumptions and normalize the final forecast to **120 seats**.
- Submit a separate **75% turnout forecast**.

## Forecast and post-election analysis

The original presentation reports a total absolute seat error of **14** and turnout of
**77.98%** versus the **75%** forecast. The largest party-level errors were Shas (+3 seats)
and Ra'am (−3). The right/religious bloc was overestimated by four seats; Arab lists were
underestimated by five. See the original presentation for all party-level comparisons.

The most interesting part was returning to the forecast after the election: understanding
which assumptions worked, which failed, and how human behavior and strategic decisions
show up in polling data.

## Reproduce the forecast

Python 3.10 or later is required. The ten current polls are embedded in the original code;
the historical data is loaded from a separately cloned, pinned upstream repository.

```bash
python -m venv .venv
# Activate .venv, then:
python -m pip install -r requirements.txt
git clone https://github.com/YardenMorad2003/israel-polls-dashboard.git external/israel-polls-dashboard
git -C external/israel-polls-dashboard checkout e785b75f19e4d855ee8de3b100cef73ddb8bca2a
python forecast_2022_weighted.py
python scripts/verify_forecast.py
```

The historical input is attributed to Yarden Morad's `israel-polls-dashboard`, described
in the original source README as Wikipedia-derived CC BY-SA 4.0 data. It is not bundled.

## Verified results

The original code was rerun against the pinned historical commit on **14 December 2026**.
It reproduced the full final seat table in the uploaded report and presentation:

| Scenario | Likud | Right–Haredi bloc | Total seats |
|---|---:|---:|---:|
| Empirical reliability weights + stable-party corrections | 22 | 54 | 120 |
| **Selected 50% Filber-family prior** | **25** | **57** | **120** |

The empirical Filber weight is **15.196%**; the selected scenario overrides it to **50%**.
All seven final weights sum to one. The three assumed failing lists receive zero seats.
See [the reproducibility check](docs/VALIDATION.md) and [machine-readable results](results/verification.json).

![Final forecast and slide-reported outcome](docs/assets/forecast-comparison.png)

## Code and documents

| Location | Contents |
|---|---|
| `forecast_2022_weighted.py` | Final estimator, empirical weights and selected 50% scenario |
| `forecast_prototype.py` | Historical input cleaning, fixed current polls, shared utilities and bias corrections |
| `score_2022_pollsters.py` | Alternative diagnostic scorecard; **different shrinkage**, not the final estimator |
| `filber_prior_scenario.py` | Earlier prior-sensitivity analysis |
| `filber_history_analysis.py` | Historical pollster analysis |
| `scripts/verify_forecast.py` | Checks final outputs against the report and exports results |
| `docs/forecast-report.docx` / `.pdf` | Original full English report and PDF export |
| `docs/original-methodology.md` | Original detailed methodology, formulas and data-source links |
| `docs/election-forecasting-hebrew.pptx` / `.pdf` | Final Hebrew presentation and PDF export |
| `docs/ORIGINAL_CODE_README.md` | README supplied with the original source ZIP |

## Interpretation and limitations

The 50% coefficient is a transparent **modeling judgment**, not the weight learned from
2022 alone. The method works in seat space and uses largest-remainder rounding; it does
not simulate the full Bader–Ofer vote-allocation procedure. Pollster weights rely on one
calibration election, and forecast errors are correlated. It is a conditional point
forecast, without calibrated probability intervals.

The historical score uses **13 modeled lists** in the source dataset. The original report
calls these “all final-ballot lists”; this should not be read as coverage of every minor
list that appeared on the actual ballot. The original files are retained, with this
scope clarification. Turnout is a separately submitted assumption; these scripts do not
estimate it. Post-election outcome values in the chart come from the supplied final slides.

## AI assistance

As disclosed in the original report, Codex assisted with implementation, data processing,
verification and drafting. Guy selected the modeling assumptions and remains responsible
for their interpretation. The portfolio preparation adds documentation and checks; it
does not change the historical forecast inputs or selected model.

## Author

**Guy Scheuerman** — BSc student in Computer Science and Statistics & Data Science,
The Hebrew University of Jerusalem. Expected graduation: September 2027.
