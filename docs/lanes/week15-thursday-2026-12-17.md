# Week 15 board · December 17, 2026

## Goal
Publish the current schedule and the paper card on the actual FTPL lines before kickoff.

## State
- **Measured** by `nfl-ats ingest` and the verified December 17 schedule, all 15 Week 14 games are final. Week 15 has 16 games, starting with SF at LAC on Thursday at 8:15 PM ET. Five games lock Sunday at 4 PM ET before kickoff.
- **Measured** by `check_splash_board.py --season 2026 --week 15`, the required capture is absent. The scheduler is running. Tuesday's board check failed after four retries and the weekly lock was missed. The linked forecast remains Week 14. No Week 15 decisions were recorded.
- **Measured** by `nfl-ats publish-board` and offline Chrome at 1366 and 390 pixels, the pending page shows the schedule, early deadlines and no Week 15 picks. Week 14 opens at 7–8. Returning restores the schedule. The copy button now returns all 15 prior picks, the star and the tiebreaker.

## Tried
- **Measured** by the weekly lock dry run, Week 15 resolves correctly. **Read** in `scripts/scheduled_weekly_lock.py:156` and `scripts/check_splash_board.py:65-83`, the real lock requires a validated Splash capture.
- **Measured** by the full durable suite, 1,645 passed. Both edited Python modules pass Ruff and mypy. Repository-wide checks still flag other files. No tests added.

## Next
Capture the FTPL board from the authorized view or supplied text with `scripts/capture_splash_lines.py --season 2026 --week 15 --text-file <file>`. Check the 16 matchups and lines, then run `.\.tools\uv.exe run --no-sync python scripts\scheduled_weekly_lock.py --season 2026 --week 15`. Verify the ledger and the served card, republish and check Pages. Respect elapsed deadlines.

## Open
The real Week 15 pool lines are needed. The owner was asked for view-only Chrome access or a copy of the board.
