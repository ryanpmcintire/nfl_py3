# W5 market and forward reads through settled Week 12 (2026-12-04)

## Goal
Unit W5 of docs/lanes/backlog-all-2026-12-04.md. Bring MKT-26, MKT-25, the weekly-scoreable forward terms (MOD-35, MOD-41, MOD-49, MOD-54) and XLG-12 up to settled 2026 Week 12. Week 13 is in play and is not scored.

## Declarations (2026-12-04 12:03 ET, before any Week 11-12 outcome was joined)
- MKT-26 unit 4 (declared step from unit 3 Next): rerun the unit 3 live arm unchanged (scripts/mkt26_unit3_reserve.py `live`) through tests/scratch/w5/w5_mkt26_unit4.py, which only re-points WEEKS_LIVE and the output folder (artifacts/mkt26/unit4; the unit 3 cache is left in place and a fresh 2026 book series is built). 2 looks: Weeks 11-12 increment (recorded) and Weeks 1-12 cumulative (lane only, so the Weeks 1-10 cell is not counted twice). Graded at the Splash pool line, pushes counted, decisive record first, within-week permutation p.
- Forward terms: scored per their frozen declarations with scripts/forward_ledger.py --weeks 9 10 11 12 (verified rule: record written before the game's kickoff, earliest record kept), then tests/scratch/w5/w5_forward_terms.py grades each term against its own base at the Splash pool line: log-loss gain (game bootstrap 10000), accuracy points, decisive record, within-week permutation of the term's logit shift (5000) as the matched null, detectable size = 2.8 x bootstrap sd. Intercept-only control = base and arm vs a coin. MOD-54 graded mirrored vs its unmirrored base (declared comparison) and vs the card. Family w5_forward_terms_wk9_12, 6 looks.
- MKT-25 forward log (no forward log was declared before Week 11 openers; Weeks 11-13 are NOT graded as forward): population 2026 REG Weeks 14-18, every game with a Splash Tuesday pool line. R = pool opener (home spread, positive = home favoured) minus the home margin implied by the unit 1 trailing 17-week closing-line rating (scripts/mkt25_opener_revision.py `fit_ratings`/`build`, closes through the prior week only). Follow side = the side R moves toward (R > 0 home, R < 0 away, R = 0 no row). Outcome: result against the pool line, pushes counted separately. Each week's rows are written with a UTC timestamp before that week's first kickoff to artifacts/mkt25/forward/2026_weekNN.json; a week not written before its first kickoff is lost, never back-filled. 2 looks after Week 18 only (no interim verdict): follow-side record vs half (exact binomial, probability_positive from a flat Beta), and the logit coefficient of R per point beside the served card logit (out_of_season_home_probability). Family mkt25_opener_revision_forward2026. No served term; one calibrated probability selects every side.

## State (done 2026-12-04; all measured unless marked)
- MKT-26 unit 4 (artifacts/mkt26/unit4/unit4_result.json; argv `uv run --no-sync python tests/scratch/w5/w5_mkt26_unit4.py` then `w5_mkt26_split.py`). Weeks 1-10 reproduce unit 3 exactly (+0.0024245, 8-1, 83-67 vs 90-60). Weeks 11-12 (n 29, 0 pushes): 0 flips, base 19-10 = arm 19-10, gain +0.00055 [-0.0120,+0.0127] P+ .54, perm p .58, detectable .018. Weeks 1-12 (n 179): decisive 8-1 of 9, base 102-77 vs arm 109-70, +0.0021 [-0.0033,+0.0074] P+ .78, perm p .16, detectable .0078. Intercept-only control: deadline-anchored base beats a coin by +0.012 (Wk 1-10) and +0.057 (Wk 11-12) log loss, i.e. the base itself is line-following; the arm-vs-base test shares that anchor. Tuesday captures now dense (median gap 0.2 h for Wk 11-12 vs 29 h before). The separate wk11_12 run lacked earlier-2026 move classes in its pool (1 flip); the cumulative-run split is the faithful one and is what was recorded.
- MKT-25: no forward log was declared before Week 11 openers (no script or artifact; lane Next 1 was only a plan). Declaration above for Weeks 14-18; Weeks 11-13 are not forward.
- Forward terms Weeks 9-12 (artifacts/forward_ledger/w5_20261204/{ledger.parquet,term_scores_wk9_12.json}; `forward_ledger.py --weeks 9 10 11 12 --require term_mod41_avgwin_served --out artifacts/forward_ledger/w5_20261204`, then tests/scratch/w5/w5_forward_terms.py). Writers: Week 9 by hand 11-03, Weeks 10-11 MANUAL-RUN forward_terms_tue / mod54_forward_tue (scheduler blocked on weekly_lock), Week 12 scheduled RUN OK 11-24 13:10 ET; all Tuesday, all verified before kickoff, 58/58 games, 0 pushes at the Splash line. No lost weeks. Log-loss gain [95%] P+ | accuracy pts [95%] P+ | decisive arm-base | null pct | detectable acc:
  - mod35_cold_exposure (7 of 58 nonzero): -0.0029 [-.0127,+.0060] .27 | +1.7 [-3.4,+8.6] .60 | 2-1 | 15 | 8.4
  - mod41_residual_load_served: -0.0030 [-.0356,+.0281] .42 | -1.7 [-15.5,+12.1] .35 | 8-9 | 78 | 19.8
  - mod41_residual_load (raw base): -0.0033 [-.0372,+.0286] .42 | +1.7 [-12.1,+15.5] .55 | 9-8 | 79 | 20.0
  - mod41_avgwin_served: +0.0008 [-.0200,+.0204] .53 | -3.4 [-15.5,+8.6] .25 | 6-8 | 77 | 18.0
  - mod54 mirrored vs unmirrored: -0.0057 [-.0226,+.0124] .26 | -6.9 [-17.2,+3.4] .07 | 3-7 | 41 | 15.0
  - mod54 mirrored vs played card: -0.0015 [-.0495,+.0453] .47 | +5.2 [-12.1,+22.4] .69 | 14-11 | 84 | 24.1
  MOD-36 reference: one-term tests see about 1.5 pts at 1503 games (memory add-one-noise-floor); here 8-24 pts, so all below power.
- XLG-12: freezes wrote Week 12 396 rows/66 games (11-17), Week 13 414/69 (11-24), Week 14 60/10 (12-01), every row written and line observed before kickoff, 0 duplicate keys, both versions. Week 11 stays lost (7 games). Cumulative scorer (forward_scores.csv, Weeks 10-13): v1 Bovada base 81-112 (P+ .013, [.352,.490]), cv 92-101 (.26); v1 DK base 92-111 (.09), cv 100-103 (.42); v2 Bovada base 87-106 (.09), cv 96-97 (.47); v2 DK base 94-109 (.15), cv 96-107 (.22); slope = base sides. Log loss .695-.700 vs coin .693.
- Recorded unresolved_below_power: mkt26u4_L2_2026_wk11_12_reserve_pool_line_graded (family mkt26_move_dispersion); 6 cells w5fwd_*_wk9_12_pool_line (family w5_forward_terms_wk9_12, log_loss_improvement). Pool exit 0.

## Tried
Nothing closed, nothing served. XLG-12 not recorded (lane records when the tally is written up).

## Next
1. MKT-25: build scripts/mkt25_forward_log.py per the declaration and write Week 14 before Thu 12-10 first kickoff; root adds the job.
2. MKT-26 unit 5 and the terms: rerun after Week 14 settles (Week 13 in play now).
3. XLG-12: root adjudicates v1 Bovada base 81-112 (whole interval below half; 1 of 12 overlapping looks) before any wrong_sign_resolved.

## Open
- Flag (measured): the forward-term base (Tuesday card) and the ledger's played card disagree on side in 16 of 58 Week 9-12 games; Tuesday base 31-27 vs played card 27-31 at the pool line, so the Tuesday side won those 16 games 10-6 (inferred arithmetic). Cause not checked.
- Zero crossing closes nothing; one calibrated probability selects every side.

## ROADMAP update
- MKT-26: **2026-12-04 W5 (measured):** Unit 4: 2026 Weeks 11-12 n 29, no flips, +0.0006 [-0.0120,+0.0127] P+ .54; Weeks 1-12 decisive 8-1 of 9, 109-70 vs 102-77, +0.0021 [-0.0033,+0.0074] P+ .78, perm .16, detectable .0078. Unresolved; next rerun after Week 14.
- MKT-25: **2026-12-04 W5:** no pre-Week 11 forward declaration existed; forward log declared for Weeks 14-18 (lane w5-market-forward-week12-2026-12-04.md), writer not yet built.
- MOD-35: **2026-12-04 W5 (measured):** forward Weeks 9-12 at the pool line, 7 of 58 games nonzero: -0.0029 [-0.0127,+0.0060] P+ .27, decisive 2-1. Unresolved.
- MOD-41: **2026-12-04 W5 (measured):** forward Weeks 9-12, served-scale -0.0030 [-0.036,+0.028] P+ .42, decisive 8-9; raw-scale -0.0033 P+ .42, 9-8. Unresolved, below power (detectable about 20 pts).
- MOD-49: **2026-12-04 W5 (measured):** mod41_avgwin_served forward Weeks 9-12 +0.0008 [-0.020,+0.020] P+ .53, decisive 6-8. Unresolved.
- MOD-54: **2026-12-04 W5 (measured):** forward Weeks 9-12, mirrored vs unmirrored -0.0057 [-0.023,+0.012] P+ .26, decisive 3-7, accuracy -6.9 pts P+ .07. Unresolved.
- XLG-12: **2026-12-04 W5 (measured):** Weeks 12-14 frozen on time (66/69/10 games); Weeks 10-13 cumulative cv 92-101 to 100-103, base 81-112 to 94-109, log loss above a coin.
