# Frozen logs and the roster re-release (2026-12-23)

## Goal
Find why the g55, draft-capital and MOD-25 q forward logs refuse since 2026-12-12, size it, then apply the orchestrator's decision: accept the current inputs in all three logs without loosening a guard.

## State (2026-12-23 16:28 -0500): all three applied, uncommitted
- g55: v1_inputs_digest.json now accepts a358919f with roster_state roster_ids_refilled; old file verbatim in v1_inputs_digest_superseded_20261209T144143Z.json. New rows carry roster_state; score has a third group, roster_refilled_inputs. frozen.pkl unchanged (9d9c6638).
- MOD-25 q: new state roster_refilled_inputs and command --accept-roster-v1 DIGEST; note accepts 229fd729, old note in v1_rerelease_note_superseded_20261209T144248Z.json. --rebaseline-v1 still refuses. Student files unchanged (53465c34).
- Draftcap: v4 frozen 2026-12-23 16:23 for Weeks 16-18 (frozen_v4.json 4a5d7bfc, its own look, 4 in total). Pre-2026 training rows frozen in training_frame_v4.parquet (9f32d6ff); runs fit on them and log live_history_identical. v3 untouched. allclose unchanged.
- Checked: all three pass on the current table; wrong and superseded digests, a moved coefficient and an altered frame all refuse; ruff clean.

## Cause (measured 16:17)
Roster change (measured, step1.log), first at player snapshot 20261211T141549Z; injuries and snap_counts <=2025 identical:
- pfr_id <=2025: 357,743 rows blank to filled, 231 corrected. 2026 fill 0.753 to 0.995 in the same pull.
- 13 rows of 2019 NYG 00-0035718 removed; 11 GB 2025 rows re-keyed to 00-0040789; 14 HOU/NYJ 2025 rows added; 1 status change.
- read: pfr_id feeds the snap-to-player crosswalk pooled over all seasons (players.py:1156-1183), so 2026 roster rows re-key old snaps.

| Arm (all other inputs current) | g55 digest | MOD-25 guard | draftcap guard |
|---|---|---|---|
| A current (reproduces live) | a358919f | fail, 10 cols | fail |
| B1 old <=2025 rosters, current 2026 | 46a6b7b2 | fail, 7 cols | fail |
| B2 full 12-10 roster file | 4b6f10c2 | pass | pass |
| B4 old <=2025 + current 2026 rows with 12-10 id state | 4b6f10c2 | pass | pass |
| C old rows, new ids / D new rows, old ids | 9ab2b528 / f45f1634 | fail | not run |

- History moved (A v B4): 10 of 90 consumed columns on 8 of 4,630 games (2015: 1, 2022: 1, 2025: 6); 48 of 310,476 snap rows re-keyed.
- Week 16 (A v B4, table lines): g55 frozen 6 of 16 probabilities differ, max 4.9e-6 base / 6.1e-6 arm, 0 sides; MOD-25 q max 1.0e-4, 0 sides; draftcap max 1.6e-4, 0 sides. Draftcap coefs off +0.34%, def -0.01%.
- Do not quote exposure_b2.log Week 16 side changes: B2 has no Week 15-16 roster rows.
- Lost: all 16 Week 15 games in all three logs, and every Week 14 update after 12-10. Not recoverable.

## Tried
- Ruled out by B2/B4 (all held current while the digest returned): raw, pbp, depth, injuries, snaps, first-seen index. Rates move only through the crosswalk. No commit to players/availability/pbp/features.py since 075a826c.
- Carrying completed-season rosters forward, as done for team_stats, would NOT restore the digest (B1).

## Next
1. Orchestrator: commit the three scripts (artifacts are ignored by git).
2. Confirm the first live rows: g55 Wed 19:20, MOD-25 Thu 19:05, draftcap Thu 19:15 ET. Expect the roster tags and runs/v4.
3. If g55 or MOD-25 refuses again, nflverse moved history again: diagnose before accepting.

## Open
- g55 Week 16 used zero deadline terms (no inactives captured yet); draftcap used the before-Week-15 snap file.
- Why nflverse filled the ids, and whether more fills follow, is unknown; the digest was a358919f on all 19 g55 refusals.
- Scratch: tests/scratch/frozen_logs_roster/ (build.py, run_arms.py, exposure.py, logs).
- A later upstream edit no longer stops draftcap; watch live_history_identical in its runs. 2026 rows still come from the live table.
- Draftcap dry checks used the before-Week-15 snap file, because the real run writes data/players/forward_snaps.
