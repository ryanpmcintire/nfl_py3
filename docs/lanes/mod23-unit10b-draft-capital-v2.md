# MOD-23 unit 10b v2: starter draft capital, corrected joins

## Goal
Corrected second version of unit 10b (family mod23_unit10b_draft_capital_v2). Same declaration as v1 (prior game top-11 off/def snaps, snap-weighted draft_ovr and years, home minus away; arm A 88+4, arm B 88+off/def draft_ovr; eras 2013-19 proxy, 2020-25 true, base 802-701). Zero crossing closes nothing; one fitted probability picks the side. Cumulative looks with v1: 8 (4 + 4).

## State
Script scripts/mod23_unit10b_v2.py, artifacts artifacts/mod23_unit10b_v2/ (run.log, report_all.json, weak_signals_batch.json). Draft data fetched to data/raw/draft_picks/<stamp>/ (nflreadpy draft_picks + players id map; none existed). Join: snap_counts pfr_player_id to draft_picks pfr id, fallback pfr->gsis via players then draft_picks gsis_id; unmatched = undrafted value max pick + 1. Coefficient mapping via imputer statistics_ (kept from v1 audit). Leak check: corrupt scored-season outcomes, arm B picks must be identical.

## Tried
Run launched in background (log artifacts/mod23_unit10b_v2/run.log).

## Next
Read report_all.json; record cells with weak-signals record --batch artifacts/mod23_unit10b_v2/weak_signals_batch.json (unresolved_below_power).

## Open
Results, match rate, recording status: see below once filled.

## RESULT (done, recorded)
Match 71.8% of snap rows via pfr id (gsis fallback added 0.0%; 2,804 unmatched unique players coded undrafted 337). Base reproduced 802-701, 897-834 (2013-19). d_acc pp (season-block pp): A 2013-19 -0.58 (0.12), A 2020-25 +0.47 (0.75), B 2013-19 +0.46 (0.76), B 2020-25 +0.13 (0.60). Flips W-L: A 73-83, 77-70; B 62-54, 47-45. B ll 0.7246 v 0.7182 (2013-19), 0.6964 v 0.6969 (2020-25). Coefs negative, share_positive 0-0.33. Leak check: weeks <10 picks identical when weeks >=10 outcomes corrupted (134 games). 4 cells recorded, unresolved_below_power. Next: forward log of arm B (v1 decision unchanged).

## State 2026-12-09 (after 08:29 -05:00; clock not stamped, tool cap) draftcap guard-failure diagnosis, read-only
- Log (measured, data/scheduler_log.txt): v2 last OK 2026-11-22 11:15 ET (Week 11, table a47bf0ae); FAIL from 2026-11-26 19:15 ET every run (11-29, 12-03, 12-06). Logged: v1 Weeks 7, 9, 10 (Week 8 missed); v2 Week 11 (12 games, IND at HOU lost). Missing: Weeks 12, 13, 14; Week 15 Thu 12-10 will fail too.
- Size (measured, scratch coef_diag.py: U.add_features + fit_frozen on current table 67d48dc5, nothing written): off 0.0286585 -> 0.0261702 (abs -2.49e-3, rel 8.7%); def -0.2313265 -> -0.2199922 (abs +1.13e-2, rel 4.9%). Guard is np.allclose (draftcap_forward_log.py:113), tolerance ~3e-7 abs, so any change to 2013-2025 FULL rows trips it.
- Ruled out (measured): snap file choice (wk11/12/13 give identical coefs, digest 9f75983a); 2013-2025 snap rows identical across forward_snaps wk10-14; combine 20260822 and picks 20260816 unchanged; raw nflverse 1117 -> 1124 schedules/team_stats <=2025 no substantive change (None/NaN repr only); pbp <=2025 per-season sha256 identical 1117 -> 1124 (only 2026 partition changed, 26246 -> 28467 rows); player injuries and weekly_rosters <=2025 identical 1122 -> 1124. Code (read): no model-path commits 11-21..11-27; unit scripts unchanged since 11-03.
- Event (read, lineage.json week-11 20261122T144525Z vs week-12 20261124T173515Z): the 11-24 12:20 ET rebuild (table 69a3e0dd) was the first after 2026 Week 11 Sun/Mon results; inputs changed: raw 1117->1124, pbp 2026 partition, players 1122->1124, QB depth 20261122T143412Z->20261123T172306Z (+192 rows, not compared).
- Cause (inferred, not isolated; the 11-22 table was not retained): 2013-2025 FULL rows moved although no <=2025 input changed, so the weak_stack builder makes historical rows depend on 2026 data. Candidates: QB features from the 2026 pbp partition (players.py:1248 _debut_qb_fill sorts by qb_dropbacks with an unstable sort before drop_duplicates; QB state histories), the learned availability rates window, QB depth rows. Possible chronology issue for backtests; check before calling it benign.
- Second, later cause (read, armb-forward-log.md State 2026-12-09): 12-01 team_stats EPA re-release feeds diff_*epa_per_play in FULL. Today's size includes both; not separated.
- Hazard (read): the --dry path writes data/players/forward_snaps/... (mod24_forward_log.py:346-349); avoided. forward_snaps before_week_14 failed to read (no parquet footer) mid-run, another process was rewriting it.
Repair options (orchestrator decides; none applied): (a) freeze the 2013-2025 training frame (FULL + arm cols + market_residual) as a versioned frozen input and compare/refit against it, so upstream drift cannot move the fit; (b) enroll v3 from the current table, window = games not kicked off at enrollment (Week 15 if before 12-10 19:15 ET), Weeks 12-14 lost, v2/v3 never pooled silently; without (a) or a builder fix it breaks at the next rebuild; (c) never loosen the allclose guard.

## Next
Isolate the builder dependency: rebuild weak_stack to a scratch path from 11-24 inputs twice (2026 pbp cut at Week 11 Thursday vs full) and diff 2013-2025 FULL columns; then the same with raw 1124 vs 1201 team_stats to size the EPA share.

## State 2026-12-09 09:43 -05:00 v3 enrollment shipped (subagent)
- Measured (scratch coef_diag.py, table a8eb7731, rebuilt 09:36 after the players.py:1253 tie-break fix and EPA ingest undo; snaps wk11/13/14 identical): off 0.028658540 -> 0.028659029 (abs +4.89e-07, rel 1.71e-05); def -0.231326535 -> -0.231330675 (abs -4.14e-06, rel 1.79e-05). np.allclose tolerance (1e-8 + 1e-5*|b|) is about 2.97e-07 and 2.32e-06, so the v2 guard still fails (inferred: the stable order differs from the order in force at the v2 freeze). Guard not loosened.
- Shipped (scripts/draftcap_forward_log.py only): ENROLLMENT_VERSION 3, ENROLLMENT_FIRST_WEEK 14; frozen_v3.json written once ("x"), refused if now >= the first Week 14 kickoff (2026-12-11 01:15Z); carries supersedes (v1/v2 frozen sha, coefs, first week, weeks logged, games per week, weeks unlogged, closed_to_writes), reason with the file:line, coefficient_difference_vs_v2, latest raw snapshot 20261209T140722Z, feature table sha; same allclose guard against v3; runs go to runs/v3/ with enrollment_version on the payload and every row; writes for weeks below 14 are refused (dry included); status reports frozen files and runs per enrollment. Coefficient and probability code unchanged. Ruff: added noqa E402 on the imports, strict=False on the old zip (same behaviour), and split the help string; check and format are clean.
- Shas (measured): frozen.json e15acc97... and frozen_v2.json 0fcd4c20... are the same before and after; frozen_v3.json 1115fec1bf818f58...; v3 coefficient digest 073702b4b474...
- Run (measured): `2026-12-09T09:42:36-05:00 MANUAL-RUN draftcap_forward_log_thu_1915`, then OK; runs/v3/2026-week-14-v3-20261209T144245Z.json, 15 rows, 0 refused. A second --dry passed the v3 guard with 15 rows; --week 13 --dry was refused. Both dry runs and the job rewrote data/players/forward_snaps/snap_counts_2026_before_week_14.parquet (mod24_forward_log.py:346-349).
- Weeks: v1 logged 7 (14 games), 9 (15), 10 (14), with 8 unlogged; v2 logged 11 (12 games, IND at HOU lost), with 12 and 13 unlogged; v3 has logged 14 (15 games) and covers 15-18 through the Thu 19:15 and Sun 11:15 jobs.
- Week 18 scoring rule: score each enrollment separately at the opener grade from the canonical row (the latest per game before its deadline). Compare the arm with the same-pipeline base and never pool across enrollments silently. One fitted calibrated probability picks each side. An interval crossing zero closes nothing. Record the verdict with weak-signals record (unresolved_below_power unless an admissible closing ground applies).
- Open: the next rebuild that moves 2013-2025 rows would trip the v3 guard again; repair option (a), freezing the training frame, is not applied.

## Protocol change (2026-11-21 11:21 EST, root)
- The draftcap forward log was re-enrolled as frozen v2 on 2026-11-21 (artifacts/draftcap_forward/frozen_v2.json, digest 633f2257...; v1 37d1a0a8... kept as history) after the 2026-11-17 feature rewrite (62d554ea, inferred cause) stopped v1 from reproducing. v2 covers Week 11 games not kicked off at freeze time through Week 18; IND at HOU (Week 11 Thursday) is lost. v1 and v2 rows are scored per version and never pooled without saying so (docs/lanes/draftcap-forward-log.md).
