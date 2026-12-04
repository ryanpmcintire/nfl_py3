# W4 pool-field reruns at Week 12 (2026-12-04)

## Goal
Unit W4 of backlog-all-2026-12-04: rerun POOL-08, 09, 10, 05, 02 on the Week 1-12 Splash field captures (read 2026-12-01), run each row's declared next unit, record every cell. POOL-07 untouched. Context for the pool-standing panel only; one fitted cover probability selects every side.

## Declarations (written 2026-12-04 before any Week 12 or contrast outcome was read)
- POOL-08/09/10/05 reruns at `--last-week 12` as each row lane's Next 1 (subsets 1-11 and 12-12 for 08 and 10).
- POOL-09 key-number contrast (family `pool09_hook_value_slope`, 2 looks): every hook game has a whole market line, so the contrast varies the number with the hook fixed. C1 (primary): within-week difference in over-pick, hook games at market 3 minus other whole lines, week-stratified game bootstrap, within-week permutation of the on-3 label. C2: within-week push-mass slope on off-3 hook games.
- POOL-10 matched-line contrast (1 look): same Poisson model with the points term replaced by fixed effects for each side's signed pool line; report coefficient, bootstrap, P+, sides in informative line cells, within-week permutation p.
- POOL-05 combined proxy (1 look, primary): home + line + curved line + POOL-08 hook term (served anchor), leave-one-week-out v line-only, held-out log loss per pick.
- POOL-02: split-half on W1-12 weekly points; line-following not built (per-entrant per-game picks not captured).

## State
Done 2026-12-04 ~12:20 local except POOL-09, POOL-10 matched-line and POOL-02. Scripts edited, no comments: `scripts/pool09_hook_value_slope.py` (`key_contrast`, output `key_number_contrast`), `scripts/pool10_best_pick_hooks.py` (spec `matched_line`, output `favourite_adjusted_model.matched_line`), `scripts/pool05_ownership_v2.py` (`hook_home`, model `M5_home_curve_hook`). New draws run after the existing ones, so existing cells' streams are unchanged. 23 cells recorded with `--replace --season-start 2026 --season-end 2026`, all exit 0, all `unresolved_below_power`; `weak-signals pool --league nfl --effect-units accuracy_points` exit 0 (484 lines). Background job b1fax9zjz finished; nothing left running.
- POOL-08 (`..._w12.json`, `..._w12_first_snapshot.json`): decisive first, hook side covered 36/65 v model p .510, +4.4 pp [-7.3, 16.1] P+ .77. Share minus proxy +5.64 pp [2.04, 9.44] P+ .998, within-week perm p .040, 65 hook games (W11 3, W12 5); W1-11 +5.19 [1.30, 8.98]; W12 alone +11.0 [-2.1, 24.6] P+ .95; coefficient 0.235 [0.084, 0.399] P+ .999; log loss +0.0017 [-0.0015, 0.0049] P+ .86. First snapshot +6.40 [2.54, 10.30] p .027, 61 games. 10 cells, 12 looks.
- POOL-10 (`pool10_best_pick_hooks_w12.json`, ran the pre-edit script, 18 looks): decisive first, hook-side Best Picks won 352/739 (47.6%) v 1039/2168 (47.9%), perm p .97; coefficient 0.283 [0.082, 0.461] P+ .997, week bootstrap [0.124, 0.453], perm p .003; W1-11 0.229 [0.045, 0.385]; W12 alone 0.89 [-0.72, 1.77]. 4 cells; placement share cells stay at W10.
- POOL-05 (`pool05_ownership_v2_w12.json`, 179 games, line-only miss 11.56 share points): declared M5 home+curve+hook +0.0090 [0.0035, 0.0147] P+ .9995 (weeks [0.0028, 0.0156]), gap .0016, 10 of 12 weeks. M4 slot+team+curve +0.0096 [0.0049, 0.0146] P+ 1.00, gap .0059. Primary slot+team +0.0027 P+ .93. Team residual MAE +0.036 [-0.336, 0.420] P+ .58: the W10 wrong_sign closure no longer holds and was re-recorded unresolved. Team split-half r .35 [.08, .61] P+ .99. 9 cells.
- POOL-09 blocked (measured): `load_pick_probability_model` raises PickProbabilitySourceError, pointer `pick_probability/20261203T185635Z` active_model_id f7c4d31d4f3464a3, expected f0cc38e3a1e3586a. Production state, not fixed here.

## ROADMAP update
- POOL-05: **2026-12-04 Week 12 (measured, lane w4):** 179 games; declared home + curve + hook proxy +0.0090 [0.0035, 0.0147] P+ .9995, gap .0016, 10 of 12 weeks; slot+team+curve +0.0096 P+ 1.00 (gap .0059); team-residual MAE +0.04 [-0.34, 0.42], W10 closure withdrawn. Next unit: serve the combined proxy as the pool panel's predicted share for unplayed weeks (challenger v line-only); rerun at Week 13.
- POOL-08: **2026-12-04 Week 12 (measured, lane w4):** +5.64 pp [2.04, 9.44] P+ .998, perm p .040, 65 hook games; W12 alone +11.0; coefficient 0.235 [0.084, 0.399]; hook side covered 36/65; 10 cells. Next unit: rerun at Week 13.
- POOL-09: **2026-12-04 (measured, lane w4):** Week 12 rerun and key-number contrast blocked by a pick-probability pointer model-id mismatch; contrast coded. Next unit: rerun both covariates once the pointer is consistent.
- POOL-10: **2026-12-04 Week 12 (measured, lane w4):** coefficient 0.283 [0.082, 0.461] P+ .997, perm p .003; hook-side Best Picks won 47.6% v 47.9%; 4 cells. Next unit: run the coded matched-line contrast.

## Next
Items 1 and 3 done 2026-12-04 in lane w12-leftovers-2026-12-04.md (matched-line cell and the three placement share cells recorded; POOL-02 W12 cells recorded).
1. (done) POOL-10: `scripts/pool10_best_pick_hooks.py --last-week 12 --subset 1-11 --subset 12-12` (background; matched spec may take minutes); record `pool10_hook_coefficient_matched_line` (logit_coefficient, category market, seasons 2026); refresh the three placement share cells.
2. POOL-09: when `load_pick_probability_model` loads, run both covariates at `--last-week 12` with `--out artifacts/pool_rank_replay/pool09_hook_push_mass_slope_w12.json` / `..._value_slope_w12.json`; record 6 rerun + 2 contrast cells.
3. POOL-02: add `--last-week` to `scripts/pool02_entrant_skill.py`, take games per week from the best-picks parquet (measured 16,16,16,16,15,14,14,14,15,14,13,16, matching the hard-coded W1-8), add W1-6 v W7-12 and W1-8 v W9-12 splits.

## Open
- Record CLI requires `--season-start/--season-end`. No entrant names stored. Zero crossing closes nothing; no side rule.
