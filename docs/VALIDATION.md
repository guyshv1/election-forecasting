# Reproducibility validation

Verified on 14 December 2026 using the original uploaded Python source and the historical
dataset pinned to `e785b75f19e4d855ee8de3b100cef73ddb8bca2a`.

## Checks passed

- The complete selected forecast seat vector exactly matches the full report and final slides.
- Likud: **25 seats**; right–Haredi bloc: **57**; total: **120**.
- The empirical comparison gives Likud **22** and the right–Haredi bloc **54**.
- Filber's empirical weight is **0.1519557165**; selected weight is **0.5**.
- All final weights sum to one within floating-point precision.
- Assumed failing lists have zero seats; both forecasts contain nonnegative integer seats.
- Historical bias input covers **2019a, 2019b, 2020, 2021, 2022**.
- All original Python source modules parse successfully.
- Both uploaded Word documents are byte-identical; one is included to avoid duplication.

Run `python scripts/verify_forecast.py` to repeat these checks and regenerate the CSV/JSON
results. `forecast_2022_weighted.py` itself also ran successfully.

## Source distinctions

- `forecast_2022_weighted.py` is the selected estimator. Its empirical pollster shrinkage
  uses a 50/50 own-error/field-error blend for established polling houses.
- `score_2022_pollsters.py` is an alternative diagnostic, with a different shrinkage rule.
  It is not the implementation behind the selected final weight table.
- Earlier prior-analysis scripts are retained as research history and are not silently
  substituted for the selected forecast.
- Original methodology describes the score universe as all final-ballot lists; the
  recovered historical input actually models **13 lists**, including three with zero seats.
  This is not a claim to cover every minor list on the official ballot.
- The turnout figure and post-election actual results are transcribed from the supplied
  final presentation. Reproducing the forecast does not independently validate the outcome
  data or prove predictive generalization from one competition.

## Presentation artifacts

The original four-slide Hebrew presentation and full English Word report are included,
alongside PDF exports for in-browser review. The original content is preserved.
