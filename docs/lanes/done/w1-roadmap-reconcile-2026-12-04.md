# w1-roadmap-reconcile-2026-12-04

## Goal
Unit W1 of backlog-all-2026-12-04: make the ROADMAP backlog count true by closing or correcting rows whose declared scope is met (full scope, per ROADMAP "Backlog accounting"). W1 alone owns ROADMAP.md for this unit; rows other agents are measuring were not touched.

## State (2026-12-04, done)
- Inventory before (measured): 138/228 done, 90 remaining, 79 active/planned. After (measured): 144/228 done, 84 remaining, 74 active/planned; parses clean.
- Edited 12 rows (status cell plus one `2026-12-04 reconciled` sentence each; git diff shows only those 12 lines):
  - to done: MOD-58 (v4 landed 11-17, served replay 836-667), MOD-52 (17 cells recorded), MOD-56 (cells recorded; Monday williamhill gap closed by ENG-62), ENG-63 (card rewrite, recorder, check committed), XLG-14 (11 families recorded, candidates spent), XLG-15 (34 looks recorded, extension spent).
  - to in progress: UI-33 (board live; card line and 1440/390 check left), SIM-29, LEAD-108, MOD-30 (forward logs running, scored after Week 18), LEAD-29 (from research: overlay built, waits for a midseason coordinator change).
  - ENG-62 stays in progress with the live proof appended (Mon 11-23: 17 games incl. 16 Week 12; Mon 11-30: 15 incl. 14 Week 13).
- Scratch scripts (not in repo): scratchpad rows.py, lanes.py, eng62_check.py, eng62_b.py, reconcile.py.

## Tried
- Checked and left unchanged: ENG-54 (lane Open: 23 served-label scripts unverified, four flag tables unmeasured), ENG-55 (season-boundary quarter-point anchor check), ENG-51 (unit 3 pinned for season boundary, unit 4 next), ENG-53 (MOD-43 and MOD-40 shrink not in table; no weekly refresh), ENG-58 (rest_diff patch in season-boundary bundle), XLG-13 (served 88-input runs, registry replacement decision), PER-13 (Weeks 17-18 forward log), LEAD-81 (score after first confirmed interruption), MKT-08 and MOD-07 (forward scores after Week 18), MOD-10 (research: QB-receiver edges, coverage matchups or SKY-02).

## Next
- None for this lane. Root may move docs/lanes/v4-landing-2026-11-17.md to done/ (its row MOD-58 is now done).

## Open
- Operational (measured, data/scheduler_log.txt): since 2026-12-03 19:20 ET the pick probability is keyed to a different model than the ATS model; refresh_thu_inactives_primetime, card_terms, card_fidelity, ui33_scenarios, independent_validation and publish_site_fri_0030 (every 15 min to 02:30 ET 12-04) fail. Root owns the fix.
- ENG-62 dry mode: scripts/capture_scheduler.py dry_command (:3779-3798) has no branch for capture_private_sunday_odds.py, so `--run-job odds_private_* --dry` still writes live snapshots (read).
