# Can broader market movement improve NFL ATS picks?

**Measured** in the [historical replay](ats_consensus_gap.md),
the candidate went 19–13 where the picks differed over 533 games predicted
using only earlier seasons. It improved accuracy by 1.13 percentage points, with a 95% week
bootstrap interval of −1.32 to +3.59 and probability_positive 0.8194.
It lost one pick on the other-season comparison. **Inferred** from the mixed
evidence, a prospective comparison can help decide whether to keep developing
this term. The six retrospective results remain unresolved. The study has no
accuracy ceiling and grants no automatic promotion.

## Frozen comparison

**Measured** by `scripts/ats_consensus_forward.py enroll` on December 12,
2026, the [registration](../registry/studies/ats_consensus_forward_2026.json)
commits to 78 regular-season games. Fourteen still had open deadlines in
Week 14. Weeks 15–18 each contribute 16. The already-played Thursday game
is excluded. Enrollment precedes any research prediction. The study retains
its original comparator even after the live promotion.
The cohorts share games, so their eventual results are dependent.

**Read** in `scripts/ats_consensus_forward.py:135–212,282–301,358–450`.
Fit two logistic regressions once on the same 1,503 decisive 2020–25
openers with the historical ridge and feature definitions. No 2026 label
enters training, selection, or calibration. The underlying weekly forecast
continues to refresh under the same recipe. Both arms use that same raw
discrete probability conditional on no push and the same frozen pool hook.
One fitted probability per arm chooses home at or above 0.5. No override.

| Log-odds term | Current | Challenger |
| --- | ---: | ---: |
| Intercept | -0.020023 | -0.019333 |
| Raw model log odds | 0.310888 | 0.313925 |
| Composition flag sum | 0.234248 | 0.230808 |
| Leader movement toward home | 0.220030 | 0.221712 |
| Leader movement available | 0.024282 | 0.025273 |
| Broader movement left after leader movement | — | 0.188614 |
| Common pool hook | 0.804770 | 0.804770 |

**Measured** from the local enrollment file. The table shows rounded values for
display. The manifest retains full precision. The current arm reproduces the
historical fit and must also reproduce each recorded card probability.
Enrollment compared the reference and active training rows exactly by game,
including the four predictors, outcome, opener, and raw and fitted probabilities.

## What gets recorded

**Read** in `scripts/ats_consensus_forward.py:104–123,213–279,303–450`.
Use the original contest spread, positive when home is favored, verified
against the pool capture. For each game take the latest valid spread from
each book in the historical universe since Monday midnight Eastern. Require
a nonleader and usable leader movement. The new term is the median spread
minus the pool spread minus leader movement. The historical baseline used
Tuesday market openers. The live comparison uses actual contest lines,
the production hook and available capture times. This is a test of transfer
to the pool. It cannot isolate the effect of changing the quote provider.

The saved private responses contain books beyond the three in the normalized
leader feed. Check source scan, local observation, raw response digest, both
teams, kickoff, spread sign and opposite sides. Live timestamps establish when
the feed was seen. They do not establish when each book last moved. The private
data stays under the ignored research directory. No new source is queried.

**Read** in `scripts/capture_scheduler.py:3176–3196`. The Wednesday 19:25,
Thursday 19:52, Friday 12:40, Saturday 10:40, Sunday 08:48 and Sunday 12:27
Eastern jobs follow scheduled private market reads. Keep the latest valid
record completed strictly before kickoff or Sunday 12:45 Eastern, whichever
comes first. Respect an earlier listed kickoff and recheck the latest schedule.
An earlier valid observation survives a failed refresh. Never backfill.
The local hash chain detects edits and broken links. It is not independent
proof of recording time and cannot detect deletion of an unanchored tail.

## Evaluation plan

**Read** in `scripts/ats_consensus_forward.py:453–515` and
`scripts/ats_consensus_gap.py:164–200`. Withhold scoring until every
enrolled game has a valid pregame pair and final scores. Preserve pushes in
the output and omit them from decisive denominators. Report the changed-pick
record and two-sided exact paired null first. The single primary contrast
is challenger minus current ATS accuracy. Positive Brier and log-loss
improvements mean lower loss. This family has three paired estimates and
one exact disagreement check on the same primary outcome.

Report week-block intervals, probability_positive with half credit for
tied draws, and the five weekly records. Use the inherited 20,000 resamples,
seed 20260928 and 95% intervals. Only five week blocks limit precision.
The four forecasts include a neutral 0.5 market reference and raw model.
A 0.5 forced pick breaks toward home. Show all 20 week-by-forecast summaries,
16 confidence bins across the four forecasts, both fixed fits and their
training gaps as diagnostics. The gaps also reflect the pool-line change.
No cell selects a new model. One season cannot establish cross-season stability.

Follow the closure and promotion rules in `AGENTS.md`. Record the results
with `nfl-ats weak-signals record` before adjudicating them. Do not combine
these findings with earlier-season results as independent evidence.

## December 12 promotion

**Measured** by `scripts/activate_ats_consensus.py --activate`. At the
owner's direction the challenger became the served model for the remaining
Week 14 games. Its opening-spread replay went 298–235 in 2024–25. The
paired record and uncertainty above remain the evidence for this decision.
The 2026 study was still collecting. No interim results were used.

**Read** in `src/nfl_ats/consensus.py:41–184`. The release under
`artifacts/consensus_serving` is selected by `active_ats_consensus.json`.
The release checks the base calibration and uses the registered slopes,
the same hook and the verified market median. Both market measures use
the pregame cutoff. Failure to read the archive or loss of coverage on
the activation slate blocks publication. For later slates the base fit
remains available while pool and market inputs accumulate.

**Measured** on the regenerated dashboard and both Markdown cards. All
14 open teams and cover chances matched the frozen predictions to display
precision. Ten displayed probabilities changed. Thursday stayed locked.
The first local render lost leader movement and was discarded. The final
build required the previously verified inputs. The dashboard's historical
record uses the earlier-season opener replay, which excludes the live hook.

## Study commands after promotion

From the repository root, run with `.\.tools\uv.exe run --no-sync python`.

```text
scripts/run_dec12_study.py ats-consensus status
scripts/run_dec12_study.py ats-consensus capture --dry
scripts/run_dec12_study.py ats-consensus score
scripts/run_dec12_study.py independent-validation status
scripts/run_dec12_study.py independent-validation capture --dry
scripts/run_dec12_study.py independent-validation score
```

The scheduler handles recording. Enrollment is one-time. Coverage and
premature scoring reveal no performance. A completed score writes
`artifacts/prospective/ats_consensus_forward_2026/scored.json` once.
Enrollment, captured quotes, probabilities, and outcomes stay local.

**Read** in `scripts/run_dec12_study.py:15–55`. Both studies use the
verified pre-promotion package under `artifacts/prospective/source_8815bd4d`.
The runner checks the Python source digest before loading the original
study code. Both original enrollment guards remain in force. Preserve
the snapshot with the research artifacts. The one-time `freeze` command
requires the exact original source bytes from commit `8815bd4d`.
