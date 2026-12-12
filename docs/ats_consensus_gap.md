# Does the latest consensus help predict covers at the opener?

**Measured** in `artifacts/ats_consensus_gap_20261212/results.json`. The challenger
went **19–13** on 32 changed picks, paired exact two-sided p = 0.3771. It
picked 298 of 533 correctly, against 292 for the historical replay of the
current recipe. The gain was 1.126 accuracy points [−1.321, +3.592],
probability_positive 0.8194. Seven extra wins came from 2024. It lost one
in 2025. Both seasons improved on Brier score and log loss.

**Inferred.** Keep this candidate for independent measurement. The year-to-year
reversal in pick accuracy and prior use of these seasons make the size and
durability of the gain uncertain. There is no evidence here that any particular
accuracy is a ceiling. No change to production, locked picks or enrollment.

## Design

**Read** in [the declaration](lanes/done/ats-consensus-gap.md) and
[the evaluator](../scripts/ats_consensus_gap.py). The current movement term
sums changes starting Wednesday, by book, then takes the median for the
leaders. Those starting lines can differ from the Tuesday grade. Add one
coefficient for the difference between the latest median home line across
books and the opener, less the existing movement. A positive coefficient
gives weight to repricing the existing term missed. Fit the intercept,
discrete model log odds, situational sum, leader move, availability and
this term together. One fitted probability selects the side at 0.5.

**Read.** This is related to [MOD-57 J1](lanes/mod57-p2j-confirmed-moves.md),
which used a later cutoff and extra historical coverage. Where coverage
matches, adding the difference spans the same linear predictors as adding
the full consensus move. Standardized ridge penalties need not be invariant
to that change. The present question is how this performs with the active
input window and earlier-season training. The related historical work,
flag selection and book selection make this a development replay.

**Measured.** The pinned model input covers 1,503 decisive regular-season
games in 2020–25. The new measurement uses the 2023–25 hourly archive.
There are no eligible observations for the new term in the earlier training
years by design. Use zero there, as for the existing move. Of 816 games in
the quote seasons, 799 have decisive grades. No push is scored as a loss.
The opener is the historical Tuesday line, not a reconstruction of the
actual pool submission line.

**Read** in `scripts/ats_consensus_gap.py:34–159`. The quote window starts
Monday Eastern. Use the last quote per book strictly before the earliest
of the scheduled kickoff, earliest listed kickoff and Sunday 12:45 Eastern,
matching the cap in `scripts/sunday_market_probability_eval.py:22–45`.
Book updates and snapshots cannot postdate observation. Reject conflicting
same-time lines, incomplete coverage, wrong game grades or non-discrete
input probabilities. The model uses mass conditional on no push. The
archived base predictions and flags were reused, without reconstructing
every raw feature timestamp.

**Measured.** The 533 forward grades had 9–11 books each. Every retained
quote preceded its cutoff, with at least 262 seconds to spare on these games.
The four-term probabilities reproduced the active artifact in all five
folds. Coefficients were independently applied to the prediction rows.

## Results

**Measured.** Train on all earlier seasons for each forward year. No
hyperparameter selection, separate post-fit calibration or retuning.
The other-season check excludes the test season but can use later years.
The two analyses overlap, with identical 2025 fits.

| Forward arm | Correct | Accuracy | Brier | Log loss |
|---|---:|---:|---:|---:|
| Neutral market | 271 | 50.84% | 0.250000 | 0.693147 |
| Model alone | 288 | 54.03% | 0.250798 | 0.694819 |
| Current recipe | 292 | 54.78% | 0.245457 | 0.683908 |
| With consensus | 298 | 55.91% | 0.244474 | 0.681826 |

The neutral probability is 0.5. The common tie convention picks home, so
its forced-pick accuracy reports the home-cover frequency.

| Fit | Season | Changed W–L | Current wins | New wins | Games | Brier gain | Log loss gain |
|---|---|---:|---:|---:|---:|---:|---:|
| Earlier | 2024 | 9–2 | 143 | 150 | 266 | +0.000693 | +0.001401 |
| Earlier | 2025 | 10–11 | 149 | 148 | 267 | +0.001272 | +0.002761 |
| Other | 2023 | 11–12 | 146 | 145 | 266 | −0.000409 | −0.000852 |
| Other | 2024 | 9–8 | 152 | 153 | 266 | +0.001014 | +0.002082 |
| Other | 2025 | 10–11 | 149 | 148 | 267 | +0.001272 | +0.002761 |

**Measured.** The other-season check changed 61 picks, 30–31, exact p = 1.
Its 446–353 compares with 447–352 for the current recipe, 420–379 for the
model alone and 406–393 under the neutral tie convention.

| Fit | Paired gain | Estimate | 95% week interval | probability_positive |
|---|---|---:|---:|---:|
| Earlier | Accuracy points | +1.1257 | [−1.3208, +3.5917] | 0.8194 |
| Earlier | Brier | +0.000983 | [−0.000480, +0.002433] | 0.9058 |
| Earlier | Log loss | +0.002082 | [−0.000921, +0.005064] | 0.9127 |
| Other | Accuracy points | −0.1252 | [−2.3602, +2.0330] | 0.4610 |
| Other | Brier | +0.000627 | [−0.001271, +0.002435] | 0.7494 |
| Other | Log loss | +0.001332 | [−0.002570, +0.005081] | 0.7551 |

**Read.** The week bootstrap resamples whole season-weeks and reweights by
games, with 20,000 draws, seed 20260928 and 95% limits from
`registry/studies/combined_vs_raw_2026.json:26–28`. Ties receive half
credit. This measures uncertainty conditional on the fitted predictions.
The exact comparison assumes independent changes under a fair null.
Neither accounts for earlier searches on this archive.

## Calibration and stability

**Measured.** Forward reliability, in games / mean confidence / observed accuracy.
Bands use the [independent study convention](independent_combination_validation.md).

| Confidence | Neutral | Model | Current | With consensus |
|---|---|---|---|---|
| 50–55% | 533 / 50.00 / 50.84 | 292 / 52.36 / 55.82 | 308 / 52.26 / 50.97 | 307 / 52.34 / 51.47 |
| 55–60% | 0 | 171 / 57.30 / 53.22 | 145 / 57.09 / 58.62 | 144 / 57.03 / 62.50 |
| 60–65% | 0 | 61 / 61.76 / 45.90 | 53 / 62.14 / 62.26 | 52 / 62.32 / 55.77 |
| 65–100% | 0 | 9 / 65.96 / 66.67 | 27 / 68.63 / 62.96 | 30 / 68.85 / 70.00 |

**Measured.** Challenger coefficients in natural units. The gap coefficient
is positive in both forward fits but almost doubles. The last columns give
training accuracy, held-out accuracy and the difference in percentage points.

| Fit | Year | Intercept | Log odds | Flags | Move | Available | Gap | Train | Held | Difference |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Earlier | 2024 | −.0195 | .3224 | .2760 | .2059 | .0505 | .0854 | 56.91% | 56.39% | −0.52 |
| Earlier | 2025 | −.0170 | .3307 | .2491 | .1843 | .0355 | .1553 | 56.80% | 55.43% | −1.37 |
| Other | 2023 | −.0091 | .3635 | .1995 | .2368 | −.0005 | .2438 | 55.05% | 54.51% | −0.54 |
| Other | 2024 | −.0224 | .3006 | .2463 | .2462 | .0272 | .1703 | 55.62% | 57.52% | +1.90 |
| Other | 2025 | −.0170 | .3307 | .2491 | .1843 | .0355 | .1553 | 56.80% | 55.43% | −1.37 |

## Reproduction and decision

**Measured.** Six paired contrasts in family `ats_consensus_gap_20261212`.
Diagnostic output covers five fold fits for each of two fitted arms,
four arms by three metrics on each of five folds and two pooled views,
seven disagreement records, and 32 reliability cells across the two views.
These overlap and were not used to choose a variant. All six paired
results are `unresolved_below_power` in the
[registry](../registry/weak_signals/ats_consensus_gap_20261212.json).
The stability and closure rules are in `AGENTS.md:73–118`.

Run `.\.tools\uv.exe run --no-sync python scripts/ats_consensus_gap.py`
with the pinned local inputs in a checkout without this run's output.
The script refuses to overwrite saved evidence. Local output in
`artifacts/ats_consensus_gap_20261212/` includes `predictions.parquet`,
`quotes.parquet` and `results.json` with both arms' coefficients, training
gaps, and all baseline metrics. No live cohort results were accessed.
