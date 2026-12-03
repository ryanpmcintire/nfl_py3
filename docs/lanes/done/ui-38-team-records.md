# UI-38 team records

## Goal
Owner request (2026-12-03): for every team, show three records. (1) The card's record in every game the team played, whichever side it took. (2) The card's record when it picked that team. (3) The team's own record against the line. All three are graded at the pool line over finished games this season.

## State
2026-12-03 13:54: code done. `board_site_content._team_rows` feeds `SeasonSoFar.team_rows`, and `board_terminal._team_records_html` renders an open fold after the favourite/underdog split on history.html. ruff format, ruff check, and mypy pass on both files. The first publish-board failed closed for an unrelated reason: at 12:17 the Thursday `lineups_thu` weekly-run activated model f7c4d31d4f3464a3, then aborted at step 7 because ingest-player-arrests got HTTP 401 from USA Today. That left the pick-probability fit on the old model. The remaining steps (opener-evaluation, fit-pick-probability, overlay-composition, served-card-archive, served-refresh-card) and then publish-board were launched from the scratchpad script finish_weekly.sh.

2026-12-03 14:05: weekly steps finished by hand, all rc=0: opener-evaluation, fit-pick-probability (new pointer pick_probability/20261203T185635Z on f7c4d31d4f3464a3), overlay-composition, served-card-archive, served-refresh-card, waterfall-feed, then publish-predictions --with-board (no ledger recording). Two failed-pull arrests folders that held only a landing check were moved to data/raw/player_arrests_failed/ because the loader refuses when the newest folder has no manifest. No pick side changed. 10 rows moved by 1 point or less. **Measured** table check: 32 teams and 358 team-games, which is 2 × 179 finished. Card in their games 184-174, which is 2 × the card's 92-87. Picking-them column sums to 92-87. Team ATS totals 179-179.

## Tried
- Retried ingest-player-arrests once: still 401. The landing page answers 200, so the admin-ajax table request is the one rejected.
- publish-board run from a subdirectory reports "no synchronized active model" because artifacts/ resolves from the working directory. Always run it from the repo root.

## Next
- Done 2026-12-03: durable suite 1645 passed; committed and pushed with the republished site.
- Arrests feed: the last complete snapshot is 20261203T015607Z, and its 36-hour limit runs out 2026-12-04 about 13:56 UTC. After that every publish fails closed until the feed works again. Diagnose the 401 before then. Lane `docs/lanes/arrests-feed-401-2026-12-03.md` if it persists.

## Open
- The picks-page per-game cell still shows only record (2). Widening it is a candidate follow-up.
