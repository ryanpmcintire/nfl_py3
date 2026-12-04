# W14 hold the player-arrest member (2026-12-04)

## Goal
The owner decided on 2026-12-04 at about 13:40 ET to hold `PLAYER_ARRESTS_BACK_SIDE_POLICY` off the served card through `OWNER_HELD_MEMBERS` until an arrests source returns. Refreshes and publication must resume before the Sunday 4 PM ET lock. No gate may loosen for members that still serve. Do not edit pinned files: `pick_probability.py`, `*_overlay.py`, `clv.py`, or names containing model or margin. The root refits the artifact afterwards.

## State (W18 hit the tool cap before verification steps 2-4 below; all edits done, lint/type clean)
- `four_overlay_composition.py` (W14 + root + W18): arrests in `OWNER_HELD_MEMBERS`; `arrest_member_held()`; held path uses `newest_complete_arrest_snapshot_for_provenance` with empty incidents; `sha256_file` import; `__all__` gains OWNER_HELD_MEMBERS, OWNER_HOLD_STATUS, arrest_member_held, newest_complete_arrest_snapshot_for_provenance; `_held_snapshot_candidate` now requires `fetched_at_utc` to be a str (mypy fix).
- `card_view.py`: `resolve_player_arrests_overlay` returns `_disabled_arrest_overlay` first when held (no snapshot identity, so `publishing.py:518` passes None and `source_freshness_policy.py:766-767` drops `player_arrests`, read); `_arrest_incidents` returns empty when held; fail-closed list skips `OWNER_HELD_MEMBERS`.
- `cli_commands/data.py` `_reuse_fresh_arrest_snapshot`: after own-empty-attempt removal, if held prints `player-arrest member is owner-held; source refused; continuing` and returns.
- `board_content.py` `_build_policy_note`: counts/lists only members whose status is not `OWNER_HOLD_STATUS`; appends "Paused for now: <labels>." `members_text` is the serving list.
- `publishing.py` `_composition_note`: rule count and names derived from serving members (MEMBER_LABELS), "Paused for now: ..." for held; new helper `_plain_list`; "Rules:" list is serving members only.
- `pick_refresh.py:2088` freshness line already omits arrests (no snapshot passed), read.

## Tried
- measured: `ruff format` + `ruff check` + `mypy` on the 5 touched src files: clean ("Success: no issues found in 5 source files").
- measured: `.\.tools\uv.exe run nfl-ats ingest-player-arrests` printed `player-arrest member is owner-held; source refused; continuing`, exit 0.
- Written, NOT yet run: scratch check script `C:\Users\Ryan\AppData\Local\Temp\claude\9054f05809d7697a\4366e6c5-a9c4-429d-ba9c-cc145c683226\scratchpad\w18_check.py` (runs `_publication_context`, else falls back to direct composition; prints member statuses/flips, `_composition_note`, and compares `report_for_publication` with no arrests snapshot vs the stale snapshot, listing any non-arrest row differences). No processes left running.

## Next
1. Run the scratch script: `.\.tools\uv.exe run python <path above>`. Expect arrests status `disabled_owner_hold`, 0 arrest flips, `player_arrests` absent from the held report, no non-arrest row differences. `_publication_context` may fail on the pick-probability artifact `held_members` check (`pick_probability.py:568`) until the root refits; the fallback covers composition.
2. Tests: test_four_overlay_composition, test_card_view, test_card_explanation, test_publishing, test_public_board, test_board_content, test_source_freshness_policy, test_pick_refresh, test_weekly, test_cli, test_player_arrests_ingest, test_capture_scheduler, test_signal_ledger. Edit only tests that pin the served member set / arrests requirement / "switched on" member count; list artifact-keyed failures apart (e.g. `tests/test_cli.py:751-784` pins `held_members`).
3. Kill nothing by image name; this lane started no background processes.

## Open
- Lineage (`lineage.py:441-453`) reads the arrests identity only for members that flipped; a held member never flips, so its identity is never written there.
- ROADMAP row update for the root: player-arrest member owner-held via `OWNER_HELD_MEMBERS` until a source returns; ingest non-fatal while held; pick-probability artifact needs a refit.
