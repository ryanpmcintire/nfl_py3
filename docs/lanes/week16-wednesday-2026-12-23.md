# week16-wednesday-2026-12-23

## Goal
Lock and publish Week 16 on the pool lines, bring the pool panel to Week 15, and repair the scheduler failures of 12-12..12-23 that nobody was told about.

## State (2026-12-23 15:34 ET)
- **Board.** Measured in Chrome 15:16 ET, two reads agree: data/splash/2026_week16_20261223_1517.json, 16 games, tiebreaker NYG at DET. Entry had 0 of 16 picks; nothing was changed on Splash.
- **Lock.** Started 15:17. weekly-run finished every step and recorded 16 paper picks at 16:00; the wrapper then exited 1 because its 3300 s limit had passed (the machine was sharing its processor with other projects). Verified by hand: 16 of 16 decision lines equal Splash, `card-ledger-check` no disagreements, `lockday_verify` 44 recorded, 18 skipped, 1 missing (movement_rule_composed_v1, which skips when no line was captured the same day, as in Weeks 14-15). No weekly_summary.json was written for Week 16.
- **Picks at the lock.** HOU -6.5, DEN +3.5, CHI -3.5, SEA -3.5, IND +7.5, WAS +6.5, ARI +6.5, CAR -2.5, BAL -2.5, DAL +3.5, LAC -3.5, NYJ -2.5 (Best Pick), KC +3.5, TB -2.5, LV -2.5, NYG +5.5; tiebreaker 49.
- **Arrests member held** 2026-12-23 16:42 ET: the source answers every request with success=false since 2026-12-22 afternoon and the last snapshot expires 19:00 ET tonight. No Week 16 game carries an arrest flag, and the refit without the member has identical coefficients, so no pick moves. consensus.release now ignores only the held-members list when it compares the calibration. The two December 12 studies read their own frozen package and pause until the member is restored. Restore on the first fresh complete snapshot: remove it from OWNER_HELD_MEMBERS, run fit-pick-probability, then publish; no re-enrollment is needed if the coefficients still match.
- **Pool.** After Week 15: 116 points, rank 45 of 250, leader 129. Weeks 14 and 15 read: column sums 1789 and 1814 equal the winning-pick counts; Weeks 1-13 rows identical to the w01-13 file.

## Failures found and their causes (measured from data/scheduler_log.txt)
1. Tuesday lock missed 12-08, 12-15, 12-22: the board is a hand read and no alert was sent. 12 dependent Tuesday jobs each week were blocked by it.
2. Friday 12-18 12:21 to Saturday 12:36: arrests source broke on page 11 after the new model was activated and before its probability was fitted; four Friday refreshes, refresh_sat, ats_consensus and independent_validation then failed. The partial snapshot also blocked the 36-hour fallback.
3. card_terms failed after every refresh since 12-12: the consensus term added in 899c03fa was not added to scripts/card_term_recorder.py. The served picks were right.
4. g55, draft-capital and MOD-25 forward logs refused since 12-12: nflverse filled pfr_id in weekly_rosters on 12-11. Proven by rebuild and repaired; see frozen-logs-roster-rerelease-2026-12-23.md. Week 15 is lost for all three.
5. airnow_tue_checkpoint: 1 to 3 stadium counties not reporting; the all-or-nothing rule is pinned by a test. No served term reads this file.

## Fixed
- weekly.py: arrests ingest runs before the model is activated, and a failed refit puts the previous model back.
- cli_commands/data.py: a partial arrests attempt moves to data/raw/player_arrests_failed so the fallback works.
- card_term_recorder.py: consensus term included; Week 15 rerun has no mismatch.
- scheduled_weekly_lock.py and capture_scheduler.py: run limits raised to 6900 s and 7200 s.
- capture_scheduler.py: phone alert for a missing board, a missed or failed lock, and any failed refit or refresh.

## Result (2026-12-23 17:16 ET)
- Committed and pushed: 631f00c0 (fixes), a69d471e (site). Live page checked by fetch: Week 16, After Week 15, six early deadlines. Durable tests 1,645 passed; ruff and mypy clean on changed files.
- Blocked Tuesday jobs rerun MANUAL-RUN OK: card_fidelity (all 16 probabilities, card, ledger and quarterbacks agree), card_terms, served_terms_check, forward_terms, mod25_wfj, mod54, mod27_pool_offset, forward_ledger, team_hfa, per13 refresh and log, mos_fetch, mkt25. lead99 read not run.
- Line movement is 0 of 16 games until the first Wednesday 18:00 capture, as in Week 14; sides near 50% (WAS, LAC, LV, NYG) can move at 18:15.
- Late changes this season (measured from the paper ledger and revisions, Weeks 1-15): 49 sides changed after first posting, first-posted side won 28, final side won 21; season 122-102 first posted, 115-109 played. One look, no rule; belongs to the MOD-27 audit.

## Best Pick question (2026-12-23 18:45 ET, owner doubts NYJ)
- Measured: NYJ -2.5 is 60.7%, of which the model alone gives 53.6%; the division and protection adjustments both fire and the shared weight is added twice (without the second, about 55%). Games since 2020 with both firing: 10, flagged side 5-5, stated 62%. Maye is out (Vrabel, Tuesday), so the DeVito input is right.
- DEN +3.5 is 62.5% after the 18:23 refresh with no adjustment firing, so it is the card's highest pick, but only the Sunday pass moves the star (docs/late_week_refresh.md:957) and DEN locks Friday 4:30 PM.
- **Decided:** the site keeps NYJ until the Sunday pass and the rule stays. Measured on 107 weeks of 2020-2025: letting the star move early 68-39, holding 67-40; the two differ in 14 weeks (8 against 7 wins); +0.93 pts [-4.67, +6.54], probability_positive 0.626; recorded as best_pick_early_game_star_move_2020_2025. AGENTS.md: a probability just above 0.5 with a near-even record is not enough to serve a change. DEN is a thin lean for a manual star, not a finding.
- Weekly top pick since 2020: 60-47; with no adjustment 12-14; top by model alone 54-53.
- Three arms scored leave-one-season-out, not recorded in the registry and not adjudicated: cap at one adjustment 841-662, log loss 0.68657; served 836-667, 0.68673; own weight each 825-678, 0.68770.
- Team records: TEN 3-11, ARI, KC and DET 4-10 in Weeks 1-15. Shuffled results give a worst team that bad 48% of the time; first-half to second-half correlation -0.04. Picking NYJ 15-23 in 2020-25, 6-5 this season.
- 18:28 refresh moved WAS +6.5 to MIN -6.5 (52.5%).

## Next
0. The running scheduler daemon (pid 23324, started 12-12) predates today's alert and time-limit changes. The owner runs scripts/stop_capture_scheduler.cmd then scripts/start_capture_scheduler.cmd (session rules allow stopping only processes the session started); then check --health says code current.
1. Thu 12-24: HOU at PHI locks 8:15 PM ET; watch PICK-CHANGE lines and the 19:15 refresh.
2. Try `nfl-ats ingest-player-arrests` each day; restore the member when it completes.
3. Tue 12-29: read the Week 17 board in Chrome at noon; the phone alert now fires at 12:05 if it is missing.

## Open
- None.
