# W3 wording-read forward reruns through Week 12 (2026-12-04)

## Goal
Bring stored LLM-read analyses up to date through settled Week 12 (Week 13 in play, not scored): LEAD-106, 109, 110, 104, 107, LEAD-112 health. No LLM calls, no src edits, no commit. Orchestrator lane: backlog-all-2026-12-04.md.

## State (all measured 2026-12-04 11:50-12:10 ET, every command exit 0; positive = read better)
- LEAD-106: `scripts/lead106_forward_score.py --week 11` then `--week 12`. Wk11 310 reads, 273 verified, 13 games; vs tag ladder +.005 [-.028,+.041] P+ .60, vs tag x practice -.002 [-.028,+.024] P+ .42; status-filed 12 games +.011 P+ .72 / +.001 P+ .56; read before filing: CIN@WAS -1.38 nats (read worse). Wk12 267 reads, 230 verified, 12 games; +.030 [-.026,+.093] P+ .83 / +.008 [-.041,+.061] P+ .62; status-filed 11 games +.005 [-.046,+.051] P+ .57 / +.002 P+ .53; before filing CAR@TB +5.84 of +6.8 net nats. Cumulative 9-12 (1110 rows, 108 clusters): +.036 [+.010,+.064] P+ .997 / +.014 [-.004,+.032] P+ .93; status-filed 1018 rows +.017 [-.005,+.042] P+ .93 / +.008 P+ .86; untagged +.085 P+ 1.0, Questionable -.032 P+ .15, Out/Doubtful below zero (read floor). Pooled wk2-12 +.055 [.019,.097] P+ .9995 / +.028 [.002,.058] P+ .985. 204 looks; 68 new cells recorded (`lead106_forward_wk11_*`, `_wk12_*`, `_wk9_11_*`, `_wk9_12_*`, `lead106_pooled_wk2_1{1,2}_*`), unresolved_below_power.
- LEAD-109: `scripts/lead109_position_weights.py --forward-weeks 9 10 11 12` -> forward_report_weeks_9_10_11_12.json; batch built by scratch script -> artifacts/lead109_position_weights/forward_registry_batch_weeks_9_12.json. 1110 rows, 54 games. Decisive first: vs tag 24-17 (p .35), vs tag x practice 13-5 (p .096), QB/OL 3-0 / 2-0. Declared weighted minus unweighted: tag +.043 [+.001,+.096] P+ .977, shuffle null p .020, detectable .068; tag x practice +.039 [+.005,+.087] P+ .993, null p .0025, detectable .059. Filed-only differences +.036 P+ .982 (p .023) / +.033 P+ .982 (p .006). QB 50 rows .165 [.024,.355] P+ .997; Kyler Murray Wk9 (pre-filing) and Wk12 (filed, listed none, read .10, sat) carry 5.6 of 8.3 nats. OL 48 rows all Out, none played (read floor). Group LOWO worse than grand mean -.0023 P+ .027; halves value-weighted .058 vs .099 (tag), .058 vs .047. 10 new cells `lead109_fwd_wk9_12_*`.
- LEAD-110: `scripts/lead110_market_absorption.py`, 54 games Weeks 9-12, LOWO 4 folds; Wk13 Thursday excluded (no scored ladder). a1 move on read +.033 [-.060,+.167] P+ .75 perm p .65; a2 +.096 P+ .85; a3 ladder +.019 P+ .65; c1 -.026 [-.357,+.420] P+ .46; c2 -.059 P+ .40. b1 read term: decisive 6-2, card 25-29 to 29-25, held-out LL +.0019 [-.022,+.026] P+ .58, matched null 78th pct (p .22), in-sample +.0039, gap .002, coef +.125 (folds .085-.167), detectable ~.033. b2 ladder +.0009 P+ .55 (3-2). b0 intercept -.064 [-.131,-.002] P+ .024, gap .080, coef folds -.87 to -.07. 8 cells `lead110_fwd_*` replaced.
- LEAD-104: `--weeks 7 8 9 10 11 12 --first-view earliest tuesday`, 86 games. Changes 21, last view 9-12 (sign p .66); last vs first +.0010 [-.0191,+.0213] P+ .53 (was -.0093 P+ .198); first+residual vs first -.0015 P+ .40; drift -.0029 P+ .08; slope .152 [.131,.173]. Wk11 first 6-7 last 5-8; Wk12 6-10 / 7-9. Tuesday build (72): +.0019 P+ .56; drift -.0053 [-.0099,-.0004]. 66 looks; 18 cells replaced.
- LEAD-107: script unchanged, named arm now 27 games (W9 15 + W11 12, 4 reads): rho -.032 [-.446,+.347] P+ .44, upper p .56; high-D 5 of 13 above median error vs low-D 8 of 14; gap -.008 P+ .42. Blinded unchanged (+.034 P+ .56). Wk13 repeats (3 files written 12-04) not used: no later line yet. 2 cells replaced.
- LEAD-112 forward health: all jobs OK in scheduler_log (Wk11 Thu 12 games, Fri 12; Wk12 Thu 12, Fri 11; Wk13 Thu 13; score_tue 11-24, 12-01). Declaration records only after Week 18: not scored; score.json not opened.
- All cells unresolved_below_power. `weak-signals pool --league nfl --effect-units accuracy_points` exit 0.

## ROADMAP update (orchestrator applies)
- LEAD-106: 2026-12-04 Weeks 11-12 scored: Wk11 +.005 P+ .60 vs tags (status-filed +.011 P+ .72; the one pre-filing game lost), Wk12 +.030 P+ .83 (status-filed +.005 P+ .57; pre-filing CAR@TB +5.8 nats); Weeks 9-12 +.036 [+.010,+.064] P+ .997, status-filed +.017 P+ .93; 68 cells unresolved_below_power.
- LEAD-109: 2026-12-04 Weeks 9-12 (1110 rows): weighted minus unweighted +.043 [+.001,+.096] P+ .977 (null p .02) vs tags, below detectable .068; QB carried by one player twice; OL rows all Out; 10 cells unresolved_below_power.
- LEAD-110: 2026-12-04 Weeks 9-12 (54 games): post-read move slope +.033 P+ .75; read term on the served card +.0019 P+ .58 (decisive 6-2, null 78th pct); 8 cells unresolved_below_power.
- LEAD-104: 2026-12-04 Weeks 7-12 (86 games): last vs first +.0010 P+ .53, changes 9-12; 18 cells unresolved_below_power.
- LEAD-107: 2026-12-04 named arm 27 games (W9, W11): rho -.032 P+ .44; 2 cells unresolved_below_power.

## Tried
No model call, src edit, scheduler action or commit. Scratch: lead109_batch.py, lead110_summary.py in session scratchpad. Processes: foreground runs only, all exited.

## Next
1. After Week 13 settles: LEAD-106 `--week 13`, LEAD-109 `--forward-weeks 9 ... 13` (rerun scratch batch builder with TAG), LEAD-110 and LEAD-104 with `--replace`, LEAD-107 (Week 13 repeats now exist), pool once.
2. LEAD-112: score and record only after Week 18 per declaration.

## Open (orchestrator)
- LEAD-110 b0 intercept control now has the whole interval below zero (-.064, gap .080): fitting cost of an unstable home/away intercept, a control not a read; recorded unresolved.
- LEAD-109 difference intervals exclude zero but sit below detectable size and rest on one QB; 30 looks.
- Uncommitted: this lane, artifacts, registry shards.
