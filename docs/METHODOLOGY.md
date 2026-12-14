# Methodology guide

The original complete method has now been recovered: see [original-methodology.md](original-methodology.md)
and [forecast-report.pdf](forecast-report.pdf).

The selected estimator is `forecast_2022_weighted.py`. Its 2022 MSE shrinkage uses one
field-average pseudo-election (a 50/50 blend). `score_2022_pollsters.py` is a diagnostic
variant with stronger shrinkage and an error floor; it must not be substituted for the
selected estimator when reproducing the final report.

The signed party-bias shrinkage in `forecast_prototype.py` uses `PARTY_BIAS_PRIOR_ELECTIONS = 4`:
`bias = n / (n + 4) * mean_historical_error`. Only Likud, Shas, UTJ and Yisrael Beiteinu
receive these corrections in the selected model. The final seat vector uses largest-remainder
rounding after assumed failures are removed and survivors rescaled to 120.

Raw current polling values are embedded in `forecast_prototype.py`. Historical data is
pinned to the upstream commit in the README. See [VALIDATION.md](VALIDATION.md) for the
rerun results and remaining scope qualifications.
