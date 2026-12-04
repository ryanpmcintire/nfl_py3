# UI-33 pick depends on a status (2026-11-21)

## Goal
One plain line when a starting QB's unresolved status could change the served side: "If <player> sits, the pick would change to <team>." Informational only; the one fitted probability still picks the side. Surfaces: board pill (live since 2026-11-21) and the weekly Markdown card (this unit, 2026-12-04). Prior lanes: `docs/lanes/ui-33-pick-depends-on-status.md`, `docs/lanes/done/injury-scenario-producer.md`.

## State
- Producer `scripts/ui33_scenario_producer.py` (basis `served_qb_input`, via `pick_refresh.plan_refresh`) writes `artifacts/ui33_scenarios/{season}_week{NN}_<UTC>.json`; scheduler jobs `ui33_scenarios_*` run after card refreshes. Research-mixture output lives in `research_mixture/` and is never read. Week 11 and 12 real files flag nothing.
- Board: `_status_scenarios` + `_shown_status` (`src/nfl_ats/board_content.py` ~3951-4027) guard on basis, active model id, pick-probability pointer (model and artifact), linked forecast, `card_from_active_forecast`, and the newest card row's publish time, pick, line, rounded score and strength word; final or locked games show nothing.
- 2026-12-04 card line (uncommitted, root commits): `board_content.py:4030 week_status_scenarios` (scenarios plus open card rows; the board loop at 4666 now calls it) and `:4055 card_status_lines` (same guards, skips locked games via `frozen_picks`, uses `pick_side`/`row_confidence_word` like the board). `publishing.py:348 _status_card_text` renders `**AWAY at HOME:** <sentence>` paragraphs in card order; `publish_active_predictions` puts them right after the table (555, 579). Card only, not the README section.
- Verified (measured): scratch script `<scratchpad>/ui33_card/verify.py` on a scratch artifacts root (Week 12 forecast 2026-week-12-20261129T144508Z, pick probability 20261129T144939Z and its activation pointer, a copy of `clv_ledger/published_picks.parquet`, now 2026-11-29 15:25Z). Real file `2026_week12_20261129T152018Z.json` -> 0 lines; forced copy (TEN at JAX flagged, card time set to the newest card row 17:18:16Z) -> exactly one: "**TEN at JAX:** If Cam Ward sits, the pick would change to JAX." Served frame was replayed from the newest card rows because `resolve_card_view` refused today (arrest snapshot 20261204T171505Z has no manifest). Live ledger unchanged (48673 bytes, 12-03 19:51Z).
- Checks (measured): ruff check and format clean, mypy clean on both files; pytest over test_publishing, test_played_card_lineage, test_source_freshness_policy, test_cli and the four board files: 401 passed, 12 errors, all setup errors in test_board_terminal real-artifact fixtures from the live pointer mismatch (pick probability f7c4d31d4f3464a3 vs active 6e6534164112f7c9), not from this change.

## Tried
- Calling `load_board_content` from the card writer: rejected (heavy, raises on many live states); the card reuses the board's guard functions instead.
- Real served-frame rebuild at a past instant: blocked by the arrest-snapshot manifest check; replay from card rows used instead (makes the row-equality guard pass by construction; the key and freshness guards were still exercised).

## Next
1. Root: review and commit `src/nfl_ats/board_content.py` and `src/nfl_ats/publishing.py`; after the pointer outage is repaired, rerun the four board test files (expect the 12 setup errors gone).
2. 1440 px and 390 px browser check of the board pill: still not recorded; needs a forced scenario file on a scratch site build (the pill reuses the `best-flag` class).

## Open
- Stale scenario files show nothing until the producer reruns after each card refresh (by design).
- Non-QB statuses stay out of scope until a served availability term exists.

ROADMAP update (UI-33): 2026-12-04: the weekly card now carries the line. `publish-predictions` adds one paragraph per open game, "**AWAY at HOME:** If <player> sits, the pick would change to <team>.", exactly when the board shows the pill, through the board's own guard functions (`week_status_scenarios`, `card_status_lines` in board_content.py). Measured on a scratch artifacts root from Week 12 stored files: real scenario file, no line; forced file, exactly one line. Remaining: commit, and the 1440 and 390 board pill check.
