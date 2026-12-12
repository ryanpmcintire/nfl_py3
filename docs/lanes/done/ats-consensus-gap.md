# ATS accuracy from the deadline consensus

## Goal

Improve forced-pick ATS accuracy on the original opener. No target is a ceiling.

## State

Declaration, 2026-12-12 before grading, family `ats_consensus_gap_20261212`.
**Read** in `scripts/sunday_market_probability_eval.py:22–74`, the live
recipe uses changes from a per-book midweek baseline. It can miss repricing
between the opener and that baseline and differences between books.
Fit one extra term, the latest cross-book median home line minus the frozen
Tuesday line minus the existing leader move. Expect a positive coefficient.
Use one latest valid hourly quote per book since Monday, observed before both
kickoff and Sunday 12:45 Eastern, with no later book or snapshot timestamp.
Set the term to zero without market coverage. No thresholds, hard flips or
new calibration. Preserve the discrete conditional model input.

## Tried

Historical development only on previously mined seasons. Match the active
four-term recipe at `artifacts/pick_probability/20261212T171549Z`. Use the
same ridge and training-only scaling. Score 2024 and 2025 separately from
earlier seasons only, starting after the first quote season (2023).
Primary is pooled paired accuracy, secondary Brier and log loss. Repeat
descriptively leaving each quote season out (2023–25). Six paired looks.
Compare market, raw, current and challenger on identical decisive games.
Report exact changed picks, paired week blocks using the independent study's
bootstrap settings, calibration, training gap and fold coefficients.
All split, band and baseline summaries are diagnostics, never selectors.

**Measured** in `artifacts/ats_consensus_gap_20261212/results.json`.
19–13 on changes, 298–235 versus 292–241 in the forward replay, +1.126
points [−1.321, +3.592], probability_positive 0.8194. Seven extra correct
in 2024, one fewer in 2025. The other-season comparison lost one pick.
All six cells are unresolved. See `docs/ats_consensus_gap.md`. No live
change. The 2026 study remains sealed.

## Next

Use the frozen definition for a separate prospective comparison against
the same original lines. Preserve point-in-time coverage. Do not backfill
the study, tune on this result, or assume a maximum attainable accuracy.

## Open

Future confirmation needs prospectively captured inputs.
