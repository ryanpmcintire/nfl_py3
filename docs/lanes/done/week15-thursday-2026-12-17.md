# Week 15 board · December 17, 2026

## Goal
Publish the current schedule and the paper card on the actual FTPL lines before kickoff.

## State
- **Measured** by `nfl-ats ingest` and the verified December 17 schedule, all 15 Week 14 games are final. Week 15 has 16 games, starting with SF at LAC on Thursday at 8:15 PM ET. Five games lock Sunday at 4 PM ET before kickoff.
- **Measured** in `data/scheduler_log.txt:15130-15148,15801`, Tuesday's five file checks found no Week 15 capture. The missing prerequisite blocked the 12:20 lock through its last check at 14:19 ET. The scheduler never asked Splash for the board.
- **Measured** on FTPL in signed-in Chrome at 07:23 ET Thursday, all 16 matchups and 32 prices were saved in `data/splash/2026_week15_20261217_0723.json`. Each kickoff matched the verified schedule. A second read confirmed every price. No entry was changed.
- **Measured** in `artifacts/scheduled_locks/2026-week-15/weekly_summary.json`, all 23 steps succeeded. The lock recorded and verified 16 pre-deadline paper picks without replacement. All 16 prediction safety checks passed. The decision package manifest in `artifacts/lockday_packages/2026_wk15_20261217T130243Z/` matches its digest.
- **Measured** by `nfl-ats card-ledger-check` and direct comparison with the FTPL capture, all 16 picks agree across the site, card and ledger. Thursday is LAC +11.5, Best Pick IND +1.5, tiebreaker NE 11 at KC 25 (36). The 14 archived weeks are unchanged.

## Tried
- **Measured** by `scripts/scheduled_weekly_lock.py --season 2026 --week 15`, exit 0. The display lineup file was still on Week 14. Rebuilt with `scripts/build_week_lineups.py --season 2026 --output artifacts/lineups/current/lineups.json`. All 32 team panels and projected quarterbacks match the forecast.
- **Measured** in offline Chrome at 1366 and 390 pixels, Week 15 opens in pool order. The schedule shows five early locks. Copy returns every pick, the star and the total. Lineup toggles and Week 14 navigation work without script errors.
- **Measured** by the full durable suite, 1,645 passed. Both edited Python modules pass Ruff and mypy. Repository-wide checks still flag other files. No tests added.

## Next
Use normal pregame refreshes for later news. Do not rerun or replace this verified lock.

## Open
None. The owner confirmed standing permission to visit the Splash board. Use the view-only procedure in `docs/agent_workflow.md` without asking again.
