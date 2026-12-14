# A 2026 Israeli Election Forecast Using 2022 Pollster Accuracy and a 50% Filber-Family Prior

**Forecast prepared:** 26 October 2026  
**Polling-data cutoff:** 23 October 2026  
**Election date:** 27 October 2026  
**Output:** Conditional point forecast for the 120 seats of the Knesset

## Executive summary

My goal was to combine the published Israeli election polls into one transparent statistical forecast rather than treating every poll as equally informative. I first evaluated each polling house using its last campaign poll before the 2022 election and compared it with the official result. The score included every list on the final ballot, including lists that failed to cross the electoral threshold.

Because one election provides limited evidence about a pollster's long-run quality, I shrank each 2022 error estimate toward the industry average. I also grouped polls produced by the same or closely related organizations so that correlated estimates were not counted as independent observations.

The final specification then applies my explicit modelling judgment: the correlated Filber-family cluster receives 50% of the total influence, while the other 50% is distributed among the remaining polling clusters according to their 2022 reliability scores. I also condition the forecast on Amcha Yisrael and the Reservists–Economic Party failing to cross the threshold.

Under these assumptions, the final forecast is **Likud 25 seats** and **57 seats for the right–Haredi bloc**. The 50% Filber coefficient is an informative subjective prior. It is not presented as a weight estimated mechanically from the 2022 data alone.

## 1. Research question

The project asks:

> Can historical pollster accuracy, explicit treatment of threshold errors, dependence-aware aggregation, and a transparent prior belief produce a more informative forecast than a simple average of Israeli election polls?

The model separates two tasks:

1. estimating relative pollster reliability from observed historical performance; and
2. introducing a clearly labelled prior when I believe the broad polling field may systematically understate a particular electoral bloc.

This separation is important. It allows the data-driven component and the judgmental component to be evaluated independently after the election.

## 2. Data and preprocessing

The historical ground truth is the official 2022 election result. For each polling house, I used its final campaign poll within the 14 days before election day. Election-day exit polls were excluded because they were not available to a genuine pre-election forecast.

The current input consists of the final 2026 mandate polls published through 23 October 2026. I retained only the standard national scenario and kept the polling organization separate from the media outlet that published the poll.

Several outlets use the same polling organization. Counting them as independent observations would create pseudo-replication and give one methodology too much influence. I therefore constructed seven approximately independent clusters:

- Kantar: the average of Kan 11 and *Israel Hayom*;
- Menachem Lazar: the average of *Maariv* and Walla, with partial continuity to Panels Politics in 2022;
- the Filber family: the average of Direct Polls/i24NEWS and Shlomo Filber–NEXT DATA/Channel 14;
- Midgam Research & Consulting;
- Maagar Mochot;
- the current Channel 13 consortium; and
- Yossi Tatika.

The current Channel 13 consortium and Yossi Tatika do not have clean comparable predecessors in the 2022 scoring exercise, so they receive the industry-average reliability score.

## 3. Measuring accuracy in 2022

For pollster \(s\), I measured accuracy using mean squared error over all \(P=13\) lists on the final 2022 ballot:

\[
MSE_s=\frac{1}{P}\sum_{p=1}^{P}
\left(\widehat m_{s,p}-m_p\right)^2,
\]

where \(\widehat m_{s,p}\) is the projected number of seats and \(m_p\) is the actual result. A list that failed to cross the threshold received an actual value of zero.

This loss function automatically incorporates threshold mistakes. Predicting four seats for a list that ultimately receives none contributes \(4^2=16\) to the squared-error total. I therefore did not add a second threshold penalty, which would count the same error twice.

Every scored polling house made the same threshold-classification mistake in 2022: all correctly classified 12 of the 13 final-ballot lists, but all projected Meretz to pass when it ultimately received zero seats. Consequently, threshold performance increased every house's error but did not distinguish among them.

The raw 2022 results were:

| 2022 polling house | All-list MAE | All-list RMSE | Right-bloc forecast | Actual right bloc |
|---|---:|---:|---:|---:|
| Smith | 0.92 | 1.41 | 61 | 64 |
| Direct Polls | 1.08 | 1.57 | 62 | 64 |
| Panels Politics | 0.92 | 1.62 | 60 | 64 |
| Maagar Mochot | 1.23 | 1.62 | 61 | 64 |
| Midgam | 1.08 | 1.75 | 60 | 64 |
| Kantar | 1.08 | 1.80 | 60 | 64 |
| Camil Fuchs | 1.54 | 1.96 | 60 | 64 |

Smith had the lowest all-party squared error, while Direct Polls was the closest to the final right-bloc total. This is why the report does not claim that Filber was unconditionally the most accurate pollster in every dimension.

## 4. Shrinkage and the bias–variance trade-off

A performance score from one election is a noisy estimator of a pollster's underlying reliability. Directly applying inverse-MSE weights would give too much influence to random success in a single election. To reduce this variance, I used an empirical-Bayes-style shrinkage rule:

\[
\widetilde{MSE}_s
=0.5MSE_s+0.5\overline{MSE},
\]

where \(\overline{MSE}\) is the average 2022 MSE across the field. The reliability weights are then

\[
w_s\propto\frac{1}{\widetilde{MSE}_s},
\qquad \sum_s w_s=1.
\]

New or materially changed polling houses receive \(\overline{MSE}\). This is equivalent to partial pooling: a house's own record matters, but with only one observed election it cannot dominate the model.

The resulting empirical 2026 cluster weights were:

| 2026 cluster | Empirical weight from 2022 accuracy |
|---|---:|
| Filber family | 15.20% |
| Maagar Mochot | 14.77% |
| Menachem Lazar | 14.77% |
| Current Channel 13 consortium | 14.19% |
| Yossi Tatika | 14.19% |
| Midgam | 13.61% |
| Kantar | 13.27% |

These weights are deliberately close to equal. A single past election supports moderate reweighting, not extreme confidence in one polling house.

## 5. Stable-party bias corrections

Reliability and directional bias are different quantities. MSE measures the size of past errors and determines reliability weights. A signed correction asks whether a party was consistently under- or overestimated.

One election is not enough to estimate a stable directional effect. I therefore retained the earlier model's strongly shrunk, multi-election corrections only for four clearly recurring party lineages: Likud, Shas, United Torah Judaism, and Yisrael Beiteinu. New parties, mergers, and renamed lists do not inherit historical party corrections.

This step reflects the distinction between variance and bias that is central in statistical modelling: a noisy pollster should receive less weight, while a consistent signed miss may justify a small correction only when it recurs across elections.

## 6. The 50% Filber-family prior

The empirical 2022 procedure assigns the Filber-family cluster 15.20% of the seven-cluster model. My final forecast instead assigns this cluster exactly 50% of the total influence. The other 50% is distributed among the remaining clusters in proportion to their 2022-derived reliability:

| Final forecast cluster | Final weight |
|---|---:|
| Filber family | **50.00%** |
| Maagar Mochot | 8.71% |
| Menachem Lazar | 8.71% |
| Current Channel 13 consortium | 8.37% |
| Yossi Tatika | 8.37% |
| Midgam | 8.03% |
| Kantar | 7.82% |

The final estimator can be written as a two-regime mixture:

\[
\widehat\theta_{final}
=0.50\widehat\theta_{Filber}
+0.50\widehat\theta_{non\text{-}Filber}.
\]

The 50% coefficient is a deliberate informative prior motivated by two considerations: Direct Polls was comparatively strong at estimating the right-bloc result in 2022, and I believe that the broader polling field may again underrepresent Likud/right-bloc support. It is not claimed to be the objective weight implied by 2022 alone.

I did not separately force Likud to receive at least 25 seats. Doing so in addition to assigning 50% to the Filber signal would count the same substantive belief twice. Before the threshold assumptions, the model estimates Likud at 24.13 seats. After applying the assumed failures and rescaling, its continuous estimate is 24.68, which rounds to 25.

## 7. Threshold assumptions and seat coherence

For the final conditional forecast, I assume that Amcha Yisrael and the Reservists–Economic Party fail to cross the 3.25% threshold. Blue and White is also assigned zero in the final scenario.

The current implementation operates in seat space. It sets these lists to zero, rescales all surviving estimates to a total of 120, and applies largest-remainder rounding. This preserves a coherent 120-seat forecast, but it is an approximation. It does not transfer the failed lists' seats specifically to Likud or to their political bloc.

A full production model should instead estimate vote shares, retain votes cast for failed lists as wasted votes, apply the threshold, and then implement the official Bader–Ofer allocation and surplus-vote agreements in every simulation.

## 8. Final forecast

The following is my **final conditional forecast under a 50% Filber-family prior and the assumed failure of Amcha Yisrael and the Reservists–Economic Party**:

| List | Forecast seats |
|---|---:|
| Likud | **25** |
| Yashar! | 21 |
| Beyachad | 13 |
| Joint List | 9 |
| Shas | 9 |
| The Democrats | 8 |
| Otzma Yehudit | 8 |
| United Torah Judaism | 8 |
| Yisrael Beiteinu | 7 |
| Religious Zionism–Zehut | 7 |
| Ra'am | 5 |
| Amcha Yisrael | 0 |
| Reservists–Economic | 0 |
| Blue and White and other lists | 0 |
| **Total** | **120** |

Bloc totals:

- **Right–Haredi bloc: 57**
- **Zionist anti-Netanyahu parties: 49**
- **Arab-majority lists: 14**

For comparison, the evidence-first model using the empirical 2022 weights, the stable-party corrections, and the same threshold assumptions produces Likud 22 and a 54-seat right–Haredi bloc. The difference between 22/54 and 25/57 measures the forecast's sensitivity to my 50% Filber prior.

## 9. Statistical interpretation

The model uses several ideas from undergraduate statistics and data science:

- **Squared-error loss:** large seat errors, especially threshold mistakes, receive a disproportionately large penalty.
- **Regularization and shrinkage:** one-election estimates are pulled toward the industry mean to control variance and overfitting.
- **Bias–variance decomposition:** reliability weights address error magnitude, while signed party corrections address recurring directional bias.
- **Dependence and effective sample size:** related polls are clustered because correlated observations contain less independent information than their raw count suggests.
- **Mixture models and informative priors:** the final 50% Filber specification combines an empirical component with a transparent substantive belief.
- **Compositional constraints:** all party estimates must form one coherent vector summing to 120 seats.
- **Sensitivity analysis:** the empirical forecast and the final prior-driven forecast are reported separately so the impact of the modelling judgment is measurable.

## 10. Limitations

1. Pollster reliability weights are based on only one election, so they remain highly uncertain.
2. Every scored pollster missed the same Meretz threshold outcome in 2022.
3. Several 2026 polling organizations changed ownership, personnel, partners, or methodology since 2022.
4. Polling errors are correlated across firms, parties, and blocs; they are not independent observations.
5. The current implementation is a seat-space approximation rather than a vote-share model with an exact Bader–Ofer calculation.
6. Turnout differences, undecided voters, strategic voting, and late movement remain partially unobserved.
7. The report provides a conditional point forecast, not calibrated posterior intervals or probabilities.
8. The 50% Filber weight is a modelling judgment and is much larger than the 15.20% empirical weight obtained from the 2022 reliability calculation.

## 11. Evaluation plan

After the official result is available, I will evaluate:

1. mean absolute error and root mean squared error by party;
2. absolute error for each political bloc;
3. threshold pass/fail accuracy;
4. the evidence-first 22/54 forecast separately from the final 25/57 forecast; and
5. whether any improvement came from the empirical reliability weights, the stable-party corrections, or the 50% Filber prior.

This decomposition is essential. A correct final result does not by itself prove that every modelling assumption was valid, just as one incorrect election does not automatically prove that the entire approach was invalid.

## 12. Reproducibility and sources

The forecast can be reproduced from the following scripts:

- `score_2022_pollsters.py` — scores final 2022 polls, including threshold failures;
- `forecast_2022_weighted.py` — constructs the 2022-based weights and the final 50% scenario;
- `filber_prior_scenario.py` — sensitivity analysis for different Filber-family weights; and
- `forecast_prototype.py` — historical cleaning, stable-party corrections, and shared utilities.

Primary and derived data sources:

- [Official historical election results — Central Elections Committee/data.gov.il](https://data.gov.il/he/datasets/central-election-committee/votes-knesset)
- [Final 2026 polling table and source links](https://israelielections.com/2026/polls/)
- [Structured 2026 polling dataset](https://huggingface.co/datasets/danielrosehill/Israel-Election-2026-Polls)
- [Historical polling dataset and dashboard](https://github.com/YardenMorad2003/israel-polls-dashboard)
- [Knesset explanation of the electoral threshold and Bader–Ofer method](https://main.knesset.gov.il/EN/About/Lexicon/pages/seats.aspx)

The data cutoff, formulas, mappings, assumptions, and final outputs were fixed before the official 2026 result was known, allowing the forecast to be evaluated honestly after the election.

## AI assistance disclosure

Codex assisted with data processing, implementation, verification, and English drafting. I selected the modelling assumptions, including the two threshold judgments and the 50% Filber-family prior, and I remain responsible for their interpretation and for the final forecast.
