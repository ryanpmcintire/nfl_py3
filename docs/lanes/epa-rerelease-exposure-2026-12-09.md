# EPA re-release exposure audit (2026-12-09)

## Goal
Find frozen-prediction paths that apply numbers fit before the 2026-12-01 22:03 UTC nflverse team_stats EPA re-release to features built after it, with no digest check. Read-only audit; no verdicts, no registry writes.

## State (2026-12-09 08:44 -05:00): play-by-play answer
- measured: repo play-by-play EPA did not change. 2015 and 2025 partitions are byte-identical in 11-24, 12-01, 12-09 (sha b3c3baac / ecad137e) because pbp.py:262-284 hard-links history from the prior snapshot and fetches only 2026. 2026 matched plays 11-24 vs 12-09: n=28,141, epa mean -0.00664 both, corr 1.000000, max abs diff 0.00041 (2 plays, Wk10); 12-01 vs 12-09 6 plays (Wk12, max 0.002). wp, success unchanged; cpoe 2 plays.
- measured: team_stats re-release touched only 2009-2025. 2026 rows: 0/326 passing_epa changed. 2025 rushing_epa mean -0.62 to +0.02, receiving 5.77 to 4.74, every row changed. Repo 2025 pbp agrees with the OLD team_stats (mean abs gap 0.44/0.51 rush/pass) not the new (1.20/2.22). The feature table now mixes re-modelled history with old-model 2026 rows.
- game_features_pbp: no pre-12-01 copy. E: mirror holds 12-06 (source_pbp_snapshot 20261201T220310Z) and Sept copies only.

| Path | Class | Evidence |
|---|---|---|
| Served weekly card | REFIT | weekly.py:359-431; model_id hashes feature_table_sha256 (active_model.py:136). inferred: refit history is re-modelled, 2026 rows old-model |
| mod25_forward_q (frozen 10-02) | EXPOSED | 21 EPA columns in frozen student; frozen real_mu/sd z (mod25_forward_q.py:67-69,257-270); only student hash checked (284-285). Ran 12-03, 12-06 |
| g55_s_all_v2_forward (frozen 11-21) | EXPOSED | pickled ridge (g55_s_all_v2_forward.py:109-188) on current SERVED_FEATURES (713-750); pickle sha only (860). Ran 12-02 to 12-06 |
| armb / draftcap forward logs | GUARDED, failing | armb 12-03, 12-06; draftcap since 11-26 (draftcap_forward_log.py:110-116) |
| independent_validation v10/v11 | REFIT input | independent_validation.py:248-293; FAIL at pick_probability.py:541 since 12-03 |
| mod25_wfj, mod24, mod54, mkt25 | REFIT | as audited 08:36 |
| sky03, sky03_separated (frozen 11-03) | NOT EXPOSED | pbp `epa` latest snapshot (forward_terms_week.py:175-219,317-329; sky03_matchups.py:16); input unchanged (measured above). pbp sha logged (289,374) but not compared |
| sim29_forward | NOT EXPOSED | EPA-unit constants from pinned pbp 20260925 (sim10_drive.py:16, sim12_qb_exit.py:13) via sim29_lineup_sim.py:92-95; 2026 inputs rosters/LLM reads/snaps/line (41-59,98-113,318) |
| per13_forward (frozen 11-03) | NO-EPA | schedules (per13_forward.py:88-90), term d_lock/d_elim (214), pin check (47) |
| nfelo_forward (frozen 11-16) | NO-EPA | nfelo posted margins; game_features schedule columns only (nfelo_forward.py:105-106); offset = served card |
| prediction_market_gap (frozen 11-16) | NO-EPA | prices vs book; spread_line/result residuals (prediction_market_gap.py:104-109); offset published card (484-488) |
| prop_market | NO-EPA | pbp yards_gained only (prop_market.py:265-283); slope mapping (326) |
| mkt24_holiday_forward | NO-EPA | slots from schedule columns (mkt24_slot_residual.py:57-75), opener residual (252-262) |
| pool_relative_move_forward_log | NO-EPA | served move coef from active pick-probability artifact + challenger (11-02) (pool_relative_move_forward_log.py:84-99); quotes (102-134) |
| sky04, env02, sky01/snap/idjoin, surface, mod35, mod41 x3, mod39, xlg09 | NO-EPA | `epa` occurs in forward_terms_week.py only at 157-369 (sky03 family); mod41 reads pbp play counts, 0 `epa` hits in mod41_freeze_residual_load.py |
| pooled_stack, lead108/112, team_hfa, mod27, exchange_move, LLM reads | NO-EPA | as audited 08:36 |

## Tried
Scheduler status; grepped forward scripts; MOD-25 npz; manifests and sha of pbp 20261117-20261209; matched-play diff of 2026 epa/wp/cpoe/success; team_stats 11-24 vs 12-01 by season; pbp-vs-team_stats agreement for 2025/2026. Scratch scripts in the session scratchpad only.

## Next
1. Orchestrator decision on EXPOSED repairs (none applied): tag mod25_forward_q and g55 Week 13 rows (12-02 to 12-06) as scored on re-released history; v2 enrollment from Week 14 refrozen on the 12-01 table alongside v1; feature-table sha guard like armb's.
2. Measure how far 2026 EPA features moved (2025 carryover, offseason_retention 0.67; opponent ridge half-life 16 wk) by rebuilding game_features from raw 20261124T172027Z into scratch and diffing Week 13-14 rows.
3. Decide whether the served card should train on history that is on a different EPA model than its 2026 rows (measured mismatch above).

## Open
- Whether nflverse also re-released play-by-play for <=2025 is not measured: the repo never re-fetches history (pbp.py:262-284). A fresh nflverse 2025 pull would settle it; a forced history refetch would then shift sky03/mod41/sim inputs with no guard.
- When game_features was first rebuilt from the 12-01 pull: by 12-03 19:10 ET (armb guard). g55 rows from 12-02 undetermined.
- independent_validation failure at pick_probability.py:541 is separate from EPA.
- forward_weekly rebuilds the ledger from upstream logs, so it inherits EXPOSED rows (inferred).
