# History depends on current season (2026-12-09)

## Goal
Isolate why the 2026-11-24 12:20 ET weak_stack rebuild (table 69a3e0dd) changed 2013-2025 rows when no <=2025 input changed. Per changed column: rows, size, seasons; look-ahead vs nondeterminism with file:line; served exposure. Read-only; scratch only; no fix applied.

## State 2026-12-09 08:56 -05:00 (isolation done)
Scratch: C:\Users\Ryan\AppData\Local\Temp\claude\s\655828757133\scratchpad\hist_dep\ (build.py, diff.py, verify.py; A1, A2, B outputs; diff_nondet.csv, diff_weekcut.csv, verify.out). Builds replay build-features -> build-pbp-features -> build-learned-availability-features with repo functions and CLI defaults; snapshots raw 20261124T172027Z, pbp 20261124T172028Z, players 20261124T141619Z, values 20260817T184911Z, depth 20261123T172306Z. A = 2026 week >= 11 cut (122 schedule rows blanked, 26 team_stats rows, 2221 pbp rows); B = uncut.
- Nondeterminism (measured): A1 and A2 in separate processes give byte-identical f3 parquet (sha prefix f78d85f9). None.
- Changed rows <= 2025, A vs B (measured; f1 and f2 identical; the injury_observed_at_basis and projected_qb_id rows that diff.py flagged were NA comparison artifacts, Series.equals True):

| column | rows <=2025 (of 4630) | max abs | median abs | seasons | 2026 wk1-10 rows |
|---|---|---|---|---|---|
| diff_qb_starter_epa_per_dropback (served) | 25 | 0.0153 | 0.0051 | 2010-2025 | 4 |
| diff_qb_expected_epa_per_dropback (served) | 25 | 0.0153 | 0.0051 | 2010-2025 | 4 |
| diff_qb_starter_cpoe (served) | 25 | 0.467 | 0.158 | 2010-2025 | 4 |
| away_qb_starter_epa / expected_epa / starter_cpoe | 16 each | same | | 2010-2025 | 1 |
| home_qb_starter_epa / expected_epa / starter_cpoe | 9 each | same | | 2010-2024 | 3 |

- Cause (measured, verify.py): players.py:1253 `_debut_qb_fill` sorts all QB-games by qb_dropbacks alone with the default unstable quicksort, then players.py:1254 drop_duplicates(["game_id","team"]) keeps the first. 17 team-games <= 2025 have two QBs tied on max dropbacks; appending 27 Week 11 QB-game rows flipped the kept QB in 8 of them (for example 2009_17 IND, 2009_17 CIN, 2013_11 HOU, 2024_09 DAL, 2025_11 PIT, 2025_16 GB). This moved the per-season debut fill for every season 2010-2026 (2010 +0.0153 EPA, +0.467 CPOE; 2025 +0.0036, +0.113), which enters starter values at players.py:2029. With kind="stable" the same A/B pair gives 0 flips and 0 fill seasons moved.
- Class (inferred from the measurements): not run-to-run nondeterminism, and not outcome look-ahead, since the fill for season S uses only debuts before S. It is order instability: a past game's served value depends on how many later rows are in the array. Point-in-time reproducibility fails, so the walk-forward backtest scores past games on values no as-of build would have produced. The size is tiny.
- Served exposure (read: margin.margin_feature_columns, weak_stack, 88 or 90 columns): 3 served columns move, on 25 games in 2010-2025 and 4 in 2026 weeks 1-10. Forward 2026 rows shift by the 2026 fill change (0.0034 EPA, 0.107 CPOE) on debut starters.

## Tried
- Cleared by reading the code as chronology-safe: pbp.py:733-764 league means apply only after a season ends; opponent_adjustment.py:55-61 uses history before the week and before the cutoff; availability.py:319-320 trains on seasons before the target. players.py:1138 uses a two-key lexsort, which is stable. players.py:1459 uses a per-game visible slice that does not depend on later rows (inferred).

## Next
Repair options, none applied; this is an owner or orchestrator decision:
1. At players.py:1253 break ties on a named key, such as sort_values(["qb_dropbacks","player_id"], ascending=[False, True]), or use kind="stable" after the ordered sort.
2. Freeze the debut fill per completed season in an artifact.
3. Add a runtime builder guard: rebuilding with the current season truncated must leave prior-season rows identical.
Any repair changes the table sha, so it needs a validation re-enroll and a check of the pinned-source rule. Run the draftcap guard again after the repair.

## Open
- This replay held players and depth snapshots, the injury first-seen index (it reads every snapshot on disk, cli_common.py:52-57), weather and decision lines constant. The real 11-24 rebuild also changed players 1122->1124 and depth 1122->1123, which were not varied.
- The share of the 12-01 EPA re-release (team_stats 1124 vs 1201) has not been sized.
