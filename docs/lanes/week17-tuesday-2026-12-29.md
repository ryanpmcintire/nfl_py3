# week17-tuesday-2026-12-29

## Goal
Lock and publish Week 17 on the pool lines the same Tuesday, and bring the pool panel to Week 16. Done = card and site on Week 17, panel reads After Week 16, pushed.

## State (2026-12-29 16:05 ET)
- **Pushed.** 4d42398e at 16:03 ET (fixes, pool panel, lane). Gates: durable tests 1,645 passed; ruff and mypy clean on the edited files (repo-wide ruff and mypy counts are from files this change did not touch).
- **Board.** Measured in Chrome 14:21 ET, two reads agree: data/splash/2026_week17_20261229_1421.json, 16 games, deadline Sun Jan 3 4:00 PM ET, tiebreaker HOU at GB. Entry had 0 of 16 picks; nothing was changed on Splash.
- **Lock.** Second run `--run-job weekly_lock` 15:08-15:52 ET: recorded_and_verified, 16 games; all 16 card lines equal the Splash lines; `card-ledger-check` no disagreements.
- **Picks.** BAL +8.5, LAC +6.5, WAS +6.5, MIA +16.5, DEN -3.5, DET +4.5, CLE -4.5, TB +3.5, LV -5.5, NYJ +4.5, NO -2.5 (Best Pick, 61.8%), NYG +3.5, SF -17.5, PIT -1.5, SEA -3.5, GB -3.5; tiebreaker 40.
- **First lock failed closed 15:03 (measured).** The daemon's `lineups_tue` read the active forecast while it was still Week 16, ran its own `weekly-run --week 16`, and re-pointed artifacts/active_ats_model.json at a Week 16 forecast at 14:46, between the lock's synchronization check and its publish step. The board refused and publish-predictions exited 1 (publishing.py:1427) with its reason swallowed. Paper ledger unchanged. On 12-22 the same job re-forecast finished Week 15.
- **Fixes (verified by running).** `exclusive_run_lock` (src/nfl_ats/io.py) held by `orchestrate_weekly_run` on artifacts/weekly_run.lock: a second non-dry weekly-run exits 2 with a named error. scripts/refresh_lineup_forecast.py refuses a week whose last game day has passed. weekly.py `_cli_runner` names a step that exits nonzero and prints its output.
- **Site.** The daemon's `publish_site_tue_1430` retry pushed the Week 17 card at 15:30 (a48db132), before the lock recorded; the card file is identical to the locked one.
- **Pool after Week 16 (measured, Chrome view only).** 250 of 250 rows; our 8 in Week 16, 124 points, rank T50; leader 136 (2 entries); 46 above, 10 on 124. Sums and the Weeks 1-15 rows match the prior file; Week 16 sum 1902 equals the winning picks. Sims `--weeks 2 --points 124 --rank 50`: first place in none of 1200 paths at either rate; check_pool_standing exit 0; panel reads After Week 16.
- **Blocked Tuesday jobs rerun MANUAL-RUN OK:** served_terms_check, card_fidelity, card_terms, forward_terms, mod25_wfj, mod54, mod27_pool_offset, forward_ledger. The daemon ran lead99, team_hfa and both per13 jobs itself after the lock.
- **Dashboard.** Pool panel gap line adds entries ahead and level (ROADMAP UI-20, 2026-12-29).

## Playoff-stakes question (owner, 2026-12-29)
- No served input reads the standings. The bottom-two fade is a built flag, off under the winning-flags gate at 1-3 since discovery (read, pick_probability metadata).
- Week 17 (measured): locked-seed forward log differs from its base on SEA at CAR (takes SEA) and BUF at MIA (takes MIA); both equal the card. Bottom-two flag marks BUF at MIA (against the card's MIA +16.5) and PIT at TEN (with the card's PIT -1.5).
- The locked-seed log's `served_side` is the raw model's pick, not the published side (6 of 16 differ from the card this week); score it against the published card.
- Playoff-race forward log, Weeks 10-16 without Week 15 (measured): 87 graded, its side 47-40, served 45-42; sides differ on 24, it was right on 13. Not recorded in the registry; no verdict.
- Eliminated and clinched flags have no per-game forward log.

## Tried
- JavaScript results from the Chrome tool are cut near 1,000 characters per string; rows were returned base-17 encoded, 50 per string, and re-checked by sum.

## Next
1. Owner: `scripts\stop_capture_scheduler.cmd` then `scripts\start_capture_scheduler.cmd`; the daemon (pid 23324, started 12-12) lacks the 12:05 missing-board alert, so noon was missed a fourth Tuesday.
2. Thu 12-31: BAL at CIN locks 8:15 PM ET; line movement is 0 of 16 until the first Wednesday capture.
3. Tue 01-05: read the Week 18 board at noon; refresh the pool panel to Week 17 (`--weeks 1`).
4. Arrests member stays held; no complete snapshot since 12-22.

## Open
- None.
