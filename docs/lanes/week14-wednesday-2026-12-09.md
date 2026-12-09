# week14-wednesday-2026-12-09

## Goal
Week 14 locked on the pool lines (Tuesday's lock was missed), failed and missed scheduler jobs repaired, pool panel on Week 13, one dashboard improvement, site published and pushed. Done except the owner item under Open.

## State (Wed 2026-12-09, 07:40-09:45 ET; every number measured this session unless labelled)
- **Card.** Board read in Chrome 07:41 (data/splash/2026_week14_20261209_0741.json, 15 games, tiebreaker PIT at JAX). Lock run as `scripts\scheduled_weekly_lock.py --season 2026 --week 14`, exit 0 at 08:21, 15 games recorded_and_verified. Refit 09:36 on repaired inputs (`MANUAL-RUN OK lineups_wed`, model 6dd005a2056fdc36): all 15 sides unchanged, probabilities moved 0.4 points at most. Sides: MIN -5.5, ATL +4.5, BUF -2.5, CHI -17.5, DEN -2.5, HOU -2.5, IND +3.5, KC -2.5, LAC +3.5, LA +6.5, NO +5.5 (Best Pick), SEA -7.5, TB +2.5, TEN +8.5, JAX -6.5; tiebreaker total 39. Owner's Splash entry had 0 of 15 picks at 07:41.
- **Refresh outage 12-05..12-07.** weekly-run aborted at step 7 because the held-member path of `ingest-player-arrests` printed no JSON, after a model was already activated. Fixed (cli_commands/data.py `_reuse_fresh_arrest_snapshot`).
- **Arrests member restored** (source back 12-08): removed from OWNER_HELD_MEMBERS; refit at the lock.
- **Input repairs (ROADMAP ENG-64).** (1) nflverse re-released 2009-2025 team_stats EPA on 12-01 and no 2026 row; ingest now carries completed seasons from the previous snapshot (data.py `carry_team_stats_history`; one-time restore snapshot 20261209T140722Z from 20261124T172027Z; drift recorded in the manifest and printed). (2) `_debut_qb_fill` tie-break made stable (players.py:1253). Lanes: epa-scale-mismatch-served, epa-rerelease-exposure, history-depends-on-current-season (all 2026-12-09).
- **Validation v13** enrolled 14:38:13Z (79 games, Weeks 14-18); v11 and v12 frozen (v12 has no captures).
- **Missed Tuesday jobs**: all 13 rerun `MANUAL-RUN OK` by 08:30 (card_terms, card_fidelity, served_terms_check, forward_terms, mod25_wfj, mod54, mod27_pool_offset sides_changed=0, forward_ledger, team_hfa, per13 refresh and log (log skips: outside its Weeks 17-18 window), lead99 read, mkt25 first run).
- **Forward logs on the repaired table** (09:42): arm B back on v1 (frozen sha reproduces exactly; Week 13 unlogged); goal-55 and MOD-25 v1 with digest guards and input-state tags; draft capital v3 for Weeks 14-18. The second enrollments frozen this morning on the mixed-scale table (arm B, goal-55, MOD-25) are withdrawn unscored. Detail: armb-forward-log.md, g55-u7-forward-logger-2026-11-21.md, mod25-pipeline.md, mod23-unit10b-draft-capital-v2.md.
- **Pool** after Week 13: 101 points (8), rank 47 of 250, leader 111, first place 0.2% to 1.0% (pool-standing-refresh.md).
- **Dashboard**: Season to date chip adds the record as first posted Tuesday: 99-94 played, 107-86 Tuesday; side changed on 46 of 193 games, Tuesday side 27-19, exact two-sided p 0.30, one look, no rule (belongs to the MOD-27 audit).
- **Gates**: `pytest -q tests --ignore=tests/scratch` 1,645 passed (twice); ruff and mypy clean on every touched file; repo-wide ruff and mypy fail on untouched files. Live site checked by fetch after the first push. Commits 90276877, af85f507, 075a826c, plus the forward-log commit after this note.

## Tried
- `--run-job splash_board_tue` on a Wednesday checks Week 15 and fails; the no-arg lock finds no game week. Use the explicit season and week.
- Plain `pytest -q` collects tests/scratch bundle copies and fails durable modules (15 minutes lost); docs/agent_workflow.md command fixed.
- Root declared arm B v2 before the cause was isolated; withdrawn the same morning (memory frozen-guard-trip-find-the-input-first).

## Next
1. Thu 12-10: watch PICK-CHANGE lines; MIN at NE locks 8:15 PM ET; first v13 capture is the 12:10 job.
2. Tue 12-15 lock ingest prints a team_stats drift line while upstream keeps the re-release; that is expected, not a failure.
3. MOD-27 audit: the season's 46 changed-side games (Tuesday 27-19) by which refresh term moved each.
4. Not reached: whether nflverse also re-released play-by-play for 2025 and earlier (our loader never re-downloads it); the `wind` drift in the MOD-25 frozen student file; U8 of the goal-55 log.

## Open
- None. The off-site backup's stale lock was the agent's to clear (owner, 12-09): scripts/offsite_backup.py now clears stale locks itself, and the 12:49 run was OK (1 lock removed, snapshot saved, pruned to 10, check passed; commit 2f18ccc9, lane backup-offsite-timeout.md).
