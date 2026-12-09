# armb-forward-log

## Goal
Prospective test of MOD-23 unit 6 arm B (rolling inputs adjusted for the team's own non-established-QB starts) and unit 9 (arm B logit in the four-term card, Tuesday view). Log every 2026 game before its pick deadline, frozen and untuned. Score only after Week 18 is final, paired, week-blocked; no scoring before.

## State
2026-12-09 09:41 -05:00 v1 restored, v2 withdrawn (agent; uncommitted; verified):
- Measured, wrote nothing: refit on raw 20261209T140722Z (snaps forward_snaps week 14) gives arm B digest 90ad74f09a62...2ad8e = v1 frozen sha exactly; 0 metrics differ. Manifest read: team_stats_history baseline 20261124T172027Z, history carried_from_baseline.
- Shipped `scripts/armb_forward_log.py`: v1 is the active enrollment again; `freeze(digest)` only reads `frozen.json` (refuses if missing or digest differs; a digest equal to the withdrawn v2 set gets its own refusal, never written); runs go to `runs/<season>-week-NN-<stamp>.json`, schema `armb_forward_log/1`, v1 payload/rows unchanged; `UNLOGGED_WEEKS = {13: reason}` refused in every mode; `--status` shows v1 frozen sha, weeks logged/unlogged, runs by week, and v2 as withdrawn with run count and sidecar match. ruff format applied; ruff check and format --check pass.
- Sidecar `artifacts/armb_forward/v2_withdrawn.json` written 2026-12-09T14:41:11Z (exclusive create): v2 frozen sha 3015c90c...4b82c5, coefficients 4d47efcf..., run `v2/2026-week-14-v2-20261209T133541Z.json` (15 rows, sha 26b6ac68...), never scored or pooled. frozen_v2.json and runs/v2 untouched.
- Daemon argv, measured: `2026-12-09T09:42:00-05:00 MANUAL-RUN OK armb_forward_log_thu_1910` (exit 0). Wrote `runs/2026-week-14-20261209T144159Z.json`: schema /1, 15 rows, 0 refused, no enrollment tag, coefficients 90ad74f0..., raw 20261209T140722Z, served forecast 2026-week-14-20261209T141757Z.
- Hashes after the run: frozen.json BE52046A...C61086 (unchanged), frozen_v2.json 3015C90C...4B82C5 (unchanged), v2 run 26B6AC68... (unchanged). `--status`: active v1, weeks_logged 7-12 and 14, weeks_unlogged {13: reason}, v2 withdrawn, run_count 1, runs_match_sidecar true. `--dry --week 13` exits 1 with the Week 13 reason. No process of this agent left alive.

2026-12-09 08:36 -05:00 v2 enrollment shipped (orchestrator chose option b; uncommitted):
- `scripts/armb_forward_log.py`: constants `ENROLLMENT_VERSION = "v2"`, `ENROLLMENT_FIRST_WEEK = 14` (:42-57) with `ENROLLMENT_REASON`; `superseded_record()` + `freeze()` write `artifacts/armb_forward/frozen_v2.json` (refuses enrollment once a Week 14 game has kicked off; v1 `frozen.json` untouched); `record()` refuses any week outside 14-18, dry included; runs go to `runs/v2/2026-week-NN-v2-<stamp>.json`, schema `armb_forward_log/2`, payload and every row tagged `enrollment_version`; `--status` groups runs by enrollment and prints both frozen shas; default week starts at 14. Card carried unchanged from v1 (`pick_probability/20261016T221402Z`); the active card at enrollment (`pick_probability/20261209T125849Z`) is recorded as not used. `card_coefficients()` removed (unused). File reformatted by ruff and `# noqa: E402` added to imports (HEAD already failed 15 lint errors).
- Measured: v1 `frozen.json` sha256 BE52046A...C61086 before and after the edit. `frozen_v2.json` sha256 3015C90C...4B82C5; enrolled 2026-12-09T13:35:37Z, first Week 14 kickoff 2026-12-11T01:15Z, raw snapshot for fit 20261209T124328Z, arm B digest 4d47efcf..., 7 metrics changed vs v1 (all EPA-per-play plus off_cpoe); supersedes block: v1 weeks_logged 7-12, weeks_unlogged [13], closed_to_writes.
- scheduler_log: `2026-12-09T08:35:41-05:00 MANUAL-RUN OK armb_forward_log_thu_1910`. Week 14 run `runs/v2/2026-week-14-v2-20261209T133541Z.json`: 15 rows, 0 refused, all tagged v2, served forecast 2026-week-14-20261209T131611Z; arm B side differs from base side on 2 of 15.
- Checks: `--dry --week 14` passes the v2 digest check (15 rows, exit 0); `--dry --week 13` exits 1 "week 13 refused: enrollment v2 covers Weeks 14-18 and v1 is closed to writes"; ruff check and format --check pass.
- Cause of the refit (2026-12-09 diagnosis, measured): nflverse re-released team_stats in raw 20261201T220310Z with re-modelled passing/rushing/receiving EPA on every 2009-2025 team-game; arm B 2026 coefficients moved 90ad74f0 -> 4d47efcf (max abs 0.018, off_pass_epa_per_play). Guard failed from 2026-12-03 19:11 ET.
Earlier: built 2026-10-16 (frozen v1 2026-10-16 22:31 UTC); scheduler jobs `armb_forward_log_thu_1910`, `armb_forward_log_sun_1110`. Canonical row = latest row per game_id recorded before its deadline.

## Tried
- Zero-delta control vs served predictions.csv (Week 6): corr 0.20, max abs diff 0.076; arm B is compared with the same-pipeline base, served shown beside.
- Options (a) pin the fit to raw 20261124 team_stats and (c) store the 2013-2025 team_stats as a frozen input were not taken.

## Next
Scheduler runs Thu/Sun for Weeks 15-18 under v1 (same jobs, no scheduler change). Week 18 scoring rule: one enrollment, v1 = top-level `runs/*.json` only (Weeks 7-12 and 14-18, coefficients 90ad74f0, frozen 2026-10-16); Week 13 is unlogged and never back-filled; v2 (`frozen_v2.json`, `runs/v2/`) is withdrawn per `v2_withdrawn.json` and never scored or pooled. Canonical row per game, arm B vs base and card B vs card base on decisive games, paired, week-block bootstrap, accuracy, Brier, log loss. Record through `weak-signals record`.

## Open
- Composition flags omit the protection/forecast inputs the served card uses; card columns may differ from the served card's flag sum.
- Features parquet vs served forecast mismatch unexplained; not tuned away.
- Inferred, unchecked: any served or research path building EPA state metrics from raw team_stats (features.py:283-300) also moved its 2009-2025 history on 2026-12-01.
- `--dry` still writes data/players/forward_snaps/snap_counts_2026_before_week_NN.parquet (mod24_forward_log.py:346-349).
- Draft-capital log failing since 2026-11-26 has a separate cause (frozen_v2 feature_table_sha256 406f8677 vs live table), undiagnosed.
- Uncommitted: script edit (v1 restore) and this lane; frozen_v2.json, v2_withdrawn.json and runs/ are artifacts (not committed); orchestrator commits the script and lane.
- If a future raw snapshot again moves completed-season team_stats, the v1 guard refuses (and names a match to the withdrawn v2 set); no re-enrollment path exists in the script by design.
