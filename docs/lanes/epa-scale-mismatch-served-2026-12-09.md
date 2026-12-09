# EPA scale mismatch on the served pick path (2026-12-09)

## Goal
Measure how far the served Week 13-14 picks move when 2009-2025 team_stats EPA (nflverse re-release) is put back on the scale of the 2026 rows (old model). Measurement only: no code edits, no registry writes, no verdicts, nothing written under artifacts\, data\processed\ or data\raw\. Scratch: C:\Users\Ryan\AppData\Local\Temp\claude\s\655828757133\scratchpad\epa_scale\.

## State (2026-12-09, after 08:46 -05:00; Get-Date blocked by the tool cap at write time)
- Manifest before: artifacts\active_ats_model.json LastWriteTime 2026-12-09T07:54:30.9665183-05:00, sha256 23716036CF7C127AC131AF3F6BB35488D41778556DB9BA5E3D7343F4A5AD8CFB. After: mtime read unchanged (7:54:30 AM) during the scratch run; sha after-check NOT run (cap). Scripts only read artifacts.
- Step 1 (measured, step1.log): newest pull 20261209T124328Z vs 11-24 pull, 2026 team-games matched 326: passing_epa 0 changed, rushing_epa 1 (4e-4), receiving_epa 0. 2009-2025: 9,260/9,260 changed on all three; 12-01 vs 12-09 history identical. Re-release also touched passing_cpoe 31 rows, fg lists, ~2 rows of box stats. Per team-game mean/sd:
  | pull | season | pass mean | pass sd | rush mean | rush sd |
  |---|---|---|---|---|---|
  | 1124 | 2024 | 1.376 | 10.67 | -0.669 | 5.51 |
  | 1124 | 2025 | 0.943 | 10.95 | -0.622 | 5.33 |
  | 1124 | 2026 | 1.448 | 8.40 | -0.566 | 4.18 |
  | 1209 | 2024 | 1.307 | 8.56 | -0.021 | 4.50 |
  | 1209 | 2025 | 0.866 | 8.83 | 0.023 | 4.32 |
  | 1209 | 2026 | 1.353 | 8.27 | -0.568 | 4.16 |
- Step 2 (measured, step23.log, step2_feature_diff.csv): base table S rebuilt from newest pull reproduces data\processed\game_features.parquet on every numeric column except temp/wind (forecast weather not attached; not EPA). C = same pull with 2009-2025 EPA from 11-24. Exactly 18 columns differ, all in the weak_stack model set (home/away/diff off/def epa, pass epa, rush epa per play). Mean abs S-C: 2026 Wk13 0.0007-0.0021, Wk14 0.0006-0.0017, all 2026 0.0035-0.0081, 2025 0.016-0.035 (historical sd 0.07-0.17). Rush level columns shift +0.026 in 2025 (S above C). History feature sd: S 2024 off_epa 0.081 vs C 0.100.
- Step 3 raw (measured): served weak_stack table vs copy with the 18 columns swapped to C; refit market_residual ridge alpha 10, min_train 500, gaussian_median. S reproduces served Wk14 predicted_margin_uncorrected exactly (home_side_offset.json). Smooth home cover probability S-C: Wk14 mean |d| 0.0054, max 0.0129 (TEN_DET); Wk13 mean 0.0061, max 0.0140 (SF_NYG). Margin mean |d| 0.16-0.16 pts, max 0.46. Raw side flips: 0 of 15 (Wk14), 0 of 14 (Wk13). Wk13 refit uses today's tables, not the 12-01 lock inputs.

- Step 3b served (measured by root, step3b.log / step3b_compare.csv; import and center-offset fixes applied to the scratch script): S reproduces the served Week 14 margins and base probabilities to 1e-16. Under consistent EPA, Week 14 served probability moves 0.0017 on average, 0.0038 at most (TEN at DET); served side changes 0 of 15; one raw discrete side change (LA at SF, home 0.5035 -> 0.4950) that leaves the served pick LA +6.5. Week 13: 0.0019 mean, 0.0046 max (BUF at NE); the two flagged flips are HOU at PIT and JAX at CHI, both printed 50.0% on the card, so their sign is a rounding artifact of reading the card. Best Pick NO +5.5 leads by 3.5 points of probability, far outside the shift.
- Manifest after: sha256 23716036CF7C127AC131AF3F6BB35488D41778556DB9BA5E3D7343F4A5AD8CFB, LastWriteTime 07:54:30, both unchanged.
- Implication for the decision: no Week 14 pick depends on the mismatch, so nothing is republished for it. It is still a defect (fit on one EPA scale, scored on another) and is repaired as an input rule, not a constant: see Next.

## State 2026-12-09T09:04:33-05:00 (ingest carry shipped, uncommitted; restore NOT run)
- Shipped (read): src\nfl_ats\data.py:67-216 `carry_team_stats_history` (completed seasons = every season below the newest in the download, carried from the baseline; exact equality, NaN equal; fails closed on completed-row or column set mismatch unless adopting), `team_stats_history_line`; data.py:219-302 `fetch_nflverse` loads baseline (default latest raw snapshot, verified by load_verified_snapshot) and previous, writes via write_snapshot into data\.staging, adds manifest block `team_stats_history`, then moves into data\raw. cli_commands\data.py:98-120 passes options and prints the drift line to stderr; :311-327 `--team-stats-history-from SNAPSHOT_ID`, `--adopt-upstream-team-stats-history`. tests\test_cli.py fake_fetch takes **_options. snapshots.py untouched.
- Scratch proof (measured, epa_restore\proof.log): download 12-09 + baseline 11-24 -> (a) 9,260 completed rows, 0 differing cells vs 11-24; (b) 386 rows 2026, 0 differing vs 12-09; dtypes/columns/row order equal 12-09; (c) upstream differs on 9,260/9,260 rows: passing/rushing/receiving_epa 9,260 each, passing_cpoe 41, ~1-3 rows on 34 box columns; (d) baseline 12-09 itself: 0 drift, no line. Adopt mode = download exactly; missing baseline row -> DataContractError; no baseline -> download as is.
- End to end (measured, epa_restore\e2e\restore.log, chain.log): CLI ingest with nflreadpy patched to the 12-09 frames on a scratch data root: restore snapshot passes load_verified_snapshot; a following default ingest carries it and writes a byte-identical team_stats.parquet (sha C431C813...).
- Current-season record (measured, current.py vs 11-24): 326 compared, 60 new, 35 changed (passing/receiving_epa 13 each at 3.6e-15, rushing_epa 22 with one at 4e-4, passing_cpoe 2 at up to 1.22). Exact equality counts float noise; step 1 above counted only material changes.
- Gates (measured): ruff check pass, ruff format --check pass, mypy 2 files pass, pytest -k "ingest or snapshot or data or weekly" 147 passed.
- Restore for the orchestrator: `.\.tools\uv.exe run --no-sync nfl-ats ingest --start-season 2009 --end-season 2026 --stats-end-season 2026 --team-stats-history-from 20261124T172027Z` (weekly step-1 argv from 20261209T124328Z plus the option). Then rebuild processed tables and refit from the restored snapshot. Every weekly ingest will print the drift line while upstream keeps the re-release.

## Tried
step1.py (team_stats diff, levels), step23.py (build_game_features S and C via library, swap into weak_stack copy, refit, smooth read). Files: base_S/base_C.parquet, team_stats_C.parquet, weak_stack_C.parquet, step3_raw_compare.csv.

## Next
0. Orchestrator: review the diff (data.py, cli_commands\data.py, tests\test_cli.py), run the one restore ingest above, confirm its manifest shows history carried_from_baseline from 20261124T172027Z with 9,260 differing rows, rebuild processed tables, refit, commit.
1. (done by root) Finish step3b.py: offsets dict is loaded; add `center_offset=shift` (shift = offsets[week][game_id]) to the `model.predict` call, then run `python step3b.py <scratch dir>`. It reads the discrete lattice reader (fit_production_discrete_push_reader, read-only), served base check vs predictions.csv, and the served-side shift = model_logit 0.3197 x delta logit(discrete base) on top of published card probabilities (CURRENT_PREDICTIONS.md; Wk13 from git f7598551).
2. Run the manifest sha after-check.
3. Orchestrator decides a repair (none applied): (a) hold 2009-2025 team_stats EPA at the 11-24 values until 2026 rows are re-released; (b) build team EPA metrics from repo play-by-play (unchanged across pulls); (c) feature-table digest guard on team_stats EPA scale.

## Open
- Served-side flips not yet measured (step 3b). HOU_WAS served 50.5% and TB_BAL 50.8% are the nearest to a side change.
- 2026 sd sits on the new-model side for passing while the mean sits on the old; the scale break is mainly a rushing level shift (~0.6 EPA per team-game) plus ~20% sd shrink in history.
