# backlog-all-2026-12-04

## Goal
Owner 2026-12-04: complete every backlog item that can move now, in parallel, and add new ideas to the backlog. Done = every wave unit returned and verified, ROADMAP statuses reconciled, new idea rows added and the top ones started, committed and pushed.

## State (2026-12-04 11:57 ET)
- Backlog 228 items, 138 done, 90 open (scripts/roadmap_inventory.py). Open-row tails: scratchpad open_rows_tail.md (not tracked).
- Machine: 35 GB free, scheduler running (pids 46100/29776). No sims this session; CPU budget 6 cores total.
- Not movable now: forward logs scored only after Week 18 (MKT-08, MKT-21, ENV-02, MOD-07, MOD-23, MOD-24, MOD-25, MOD-27, MOD-39, MOD-57, MOD-60, SIM-29, SIM-31, POL-10, POL-11, LEAD-28, LEAD-65, LEAD-75, LEAD-99, LEAD-105, LEAD-108, MKT-23, MKT-24 after 12-25, SKY-01, SKY-03, SKY-04); season-boundary pinned bundle (ENG-58, MOD-27 repairs, POL-11 guard); owner physical action (OPS-06 approval, PER-03 Sportradar key); blocked (POL-04, SKY-07, LEAD-61); one-term NFL add-on units barred by the 2026-11-14 noise-floor decision (PER-11/12/14/15 next units, MKT-22, MOD-40/42/43).

## Wave 1 (launched 2026-12-04 ~12:00 ET, background, disjoint files)
- W1 reconcile: owns ROADMAP.md alone; close rows whose full scope is met, fix stale statuses. Lane docs/lanes/w1-roadmap-reconcile-2026-12-04.md.
- W2 LLM read battery on the Week 13 packet before Sunday kickoffs: LEAD-100, 102, 103, 104, 107. Lane docs/lanes/w2-llm-read-week13-2026-12-04.md.
- W3 wording-read forward reruns through Week 12: LEAD-106, 109, 110, 112 health. Lane docs/lanes/w3-wording-read-week12-2026-12-04.md.
- W4 pool-field reruns through Week 12: POOL-05, 08, 09, 10, 07. Lane docs/lanes/w4-pool-field-week12-2026-12-04.md.
- W5 market and forward-ledger reruns: MKT-26, MKT-25, forward_ledger weekly-scoreable terms (MOD-35, 41, 49, 54), XLG-12 health. Lane docs/lanes/w5-market-forward-week12-2026-12-04.md.
- W6 new ideas for the goal-55 model-alone target with novelty proof. Lane docs/lanes/w6-new-ideas-2026-12-04.md.

## Wave 1 results (all returned by ~13:00 ET; detail and ROADMAP paragraphs in each W lane)
- W1: 12 rows reconciled, inventory 138/228 -> 144/228 done (MOD-58, MOD-52, MOD-56, ENG-63, XLG-14, XLG-15 done; UI-33, SIM-29, LEAD-108, MOD-30, LEAD-29 status fixed). Found the served chain broken (below).
- W2: Week 13 reads before kickoff: LEAD-102 gap -0.003 [-0.019, +0.012] P+ .385; LEAD-103 only the market block moves the read (4.0x noise, 4 side changes); LEAD-100 pooled n 40 < 45, not recorded.
- W3: LEAD-106 Weeks 9-12 +.036 [+.010, +.064] P+ .997 but filed-status games only +.017 P+ .93 (pre-filing games carry it); LEAD-109 weighted minus unweighted +.043 P+ .977 below detectable .068; LEAD-110, 104, 107 null-like; LEAD-112 not scoreable until after Week 18.
- W4: POOL-08 field over-picks the hook side +5.64 pp [2.04, 9.44] P+ .998; POOL-10 coefficient .283 P+ .997; POOL-05 declared proxy +0.0090 P+ .9995; team-residual closure withdrawn (root verified artifact pool05_ownership_v2_w12.json: +0.036 [-0.336, 0.420] P+ .578); POOL-09 blocked by the pointer fault; POOL-02 and POOL-10 contrast to W12.
- W5: MKT-26 Weeks 1-12 decisive 8-1, +0.0021 P+ .78; forward terms Weeks 9-12 (58 games) all below power; MKT-25 declaration for Weeks 14-18 written, writer to W12; XLG-12 Weeks 12-14 froze on time; v1 Bovada base interval wholly below half on college: NOT a closure (root: no mechanism named; stays unresolved). Flag: Weeks 9-12 Tuesday card v played card differ on 16 of 58 games, Tuesday 31-27 v played 27-31 (inferred: 10-6 for Tuesday sides on the 16; small, no rule; belongs to the MOD-27 audit).
- W6: 9 new ideas with novelty proof (lane w6-new-ideas-2026-12-04.md); none alone clears the 1.5-pt floor; top 3 started in wave 2.

## Served chain outage (root, 2026-12-04)
- Arrests source 401 since 12-03; snapshot expired 08:56 ET 12-04; weekly-runs activate a model then abort at step 7, so the pick probability is keyed to f7c4d31d while active is f0cc38e3 (lineups_thu_pm 17:10 12-03). Owner authorized a browser read in chat ~12:25 ET; W7 repairs (lane arrests-feed-401-2026-12-03.md). After W7: root reruns the lineups weekly chain (`capture_scheduler.py --run-job lineups_fri` or by hand per commit 206305d9), checks card sides, publishes, and reruns POOL-09.

## Wave 2 (launched ~13:05 ET)
- W7 arrests repair (Chrome). W8 ROADMAP fold-in of W2-W5 paragraphs + W6 rows (owns ROADMAP.md). W9 G55-X1 2012-19 extension. W10 G55-X2 usage v3 build. W11 G55-X3 weather-stripped college screen. W12 POOL-10 contrast, POOL-02 rerun, MKT-25 forward logger.
- W8 DONE: W2-W5 paragraphs folded into ROADMAP; W6 ideas added as MOD-61..MOD-69 (X1-X3 = MOD-61..63 in progress); inventory 144/237 done, 93 open. W13 (UI-33 weekly-card line, this session's dashboard improvement) launched ~13:20 ET. XLG-10 served look not launched: short week already read slightly negative on the served probability 2026-11-14 (add-one-noise-floor memory), so no look is owed.
- Queued after W7 frees Chrome: Splash capture of all entrants' picks and tiebreak guesses Weeks 1-12 (POOL-02 line-following, POOL-06, UI-29 leader Weeks 11-12). Then a dashboard improvement once publish works.

## Wave 2 results (~13:45 ET)
- W7: the owner's own Chrome also stalls on the arrests table (admin-ajax no response; landing 200); no snapshot. Fallback in src/nfl_ats/cli_commands/data.py:43-85 (uncommitted) reuses only a snapshot inside the 36 h gate.
- OWNER DECISION 2026-12-04 ~13:40 ET (chat): hold the player-arrest member via OWNER_HELD_MEMBERS until a source returns. W14 implements; then root: pick-probability refit on the active model (now 6e6534164112f7c9 after lineups_fri), weekly chain, report any Week 13 side change before publishing, re-enroll independent validation, publish, commit, push.
- W9 X1 (MOD-61): coverage fails the declared rule (no gameday inactives 2012-18; one-score participation only 2016+); no grade, nothing recorded. Side finding: U1 live-capture step now fails with KeyError gsis_id.
- W10 X2 (MOD-62): usage v3 frozen (sha 1dd27d51...), build MAE .1188 v .1197; grade declared; W15 grades.
- W11 X3 (MOD-63): Open-Meteo source entry added (config/source_policies.json), pull 2/107; W16 resumes.
- W12: POOL-10 matched-line coefficient 0.313 [0.128, 0.499] P+ .9995; POOL-02 Weeks 1-8 v 9-12 -0.045 P+ .38 (no entrant skill); MKT-25 writer built (scripts/mkt25_forward_log.py). ROOT TODO before Tue 12-08 18:30 ET: add the MKT-25 Tuesday job (argv in docs/lanes/mkt-25-opener-revision-size.md Next 1) and restart the daemon once.
- W13 UI-33: weekly-card status line in board_content.py and publishing.py (uncommitted); 12 board test setup errors only from the pointer mismatch; rerun after the refit.
- Wave 3 running: W14 hold, W15 X2 grade, W16 X3 pull+screen, W17 Splash entrant capture (Weeks 1-12, no names).

## Wave 3 and served-chain repair (to 18:50 ET)
- Arrests member held (W14+W18; four_overlay_composition.py OWNER_HELD_MEMBERS, card_view.py, cli_commands/data.py, board_content.py, publishing.py). Root reran opener-evaluation, fit-pick-probability (artifact 20261204T203332Z), overlay-composition, served-card-archive, served-refresh-card, waterfall-feed (all exit 0). Owner approved publishing; refresh_last_call_fri_1515 manual run 18:29 recorded two flips (DET at ATL -> DET -4.5; HOU at PIT -> PIT +2.5), NOTIFY-OK Wk142lampYCD; publish-predictions --with-board + publish-board under model 6e6534164112f7c9; pushed f7598551.
- W15 X2 (MOD-62): S_ALL_v3 803-700 v base 802-701 v S_ALL_v2 812-691; serving test fails all legs; root re-recorded the moved cell unresolved (null pct 26).
- W16 X3 (MOD-63): no college survivor (null pct 32.0 and 4.5; halves disagree); 6 cells unresolved.
- W17: all 250 entries' picks and tiebreak guesses Weeks 1-12 captured (data/splash/field/2026_entrant_picks_w01-12.parquet, 44,750 rows; counts match the page every game; Weeks 8-11 not hash-checked); leader file w01-12. Open: weekly points do not equal correct picks + Best Pick on 86-157 entries a week (scoring rule unknown).
- Code gates on touched files: ruff and mypy clean on src; scripts/pool_entrant_picks_parse.py lint being fixed by a sonnet unit; full pytest running.

## Closed out (19:00 ET)
- Full pytest 1,645 passed after three publication tests were set to run with the arrests member serving (fixture arrests_member_serving in tests/conftest.py), so the stale-source fail-closed path stays covered. Validation v11 enrolled 23:49 UTC (Weeks 13-18, 92 games, registry/studies/combined_vs_raw_2026_v11.json); dry capture 13 games. Pushed f7598551 (card+site) and 4b15a479 (code, research, lanes, ROADMAP 146/237 done).
- MKT-25 job mkt25_forward_tue (Tue 18:30, hourly retries) added to scripts/capture_scheduler.py; loads at the next daemon restart.

## Owner-only blockers (checked 2026-12-04 against ROADMAP rows)
- PER-03 needs a Sportradar API key or written NFL.com consent (credential/permission; ROADMAP.md:577, tracked RED source policy forbids NFL.com fetches without consent).
- OPS-06 needs explicit external-deployment/live-sync approval and administrator-enabled lingering on the second host (permission and admin credential; ROADMAP.md:859). Everything else in OPS-06 is done.

## Next (fresh session)
1. Before Tue 12-08 18:30 ET: restart the scheduler daemon once (check the process list first; scheduler-restart-race memory) so mkt25_forward_tue loads; commit capture_scheduler.py if not yet committed.
2. Restore the player-arrest member (remove it from OWNER_HELD_MEMBERS in four_overlay_composition.py, refit pick probability, re-enroll validation) only when a source returns a fresh complete snapshot; lane arrests-feed-401-2026-12-03.md.
3. Research next units: POOL-02 line-following and POOL-06 tiebreak field model from data/splash/field/2026_entrant_picks_w01-12.parquet; MOD-61 needs historical gameday inactives (2012-18); rerun the W2-W5 forward reads after Week 13 settles; MOD-64..69 unstarted.

## Tried
- 2026-12-04 12:15 ET root Chrome read (view only): contests.app.splashsports.com/team-pickem/contests/contest_01KZKRMEGF4NNVRFG54TN5P5RH/standings > Picks by Week shows every entrant's side per game, Best Pick and a TIE DIFF (GUESS) column once games start (Week 13: only the played KC at LA game shown; field 112-124). So POOL-06's open question is answered (entrant tiebreak guesses are visible after the games) and POOL-02's per-entrant picks are readable. List is virtualised (about 25 rows rendered). Capture deferred to a wave-2 Chrome agent (root context too costly): all 250 entries Weeks 1-12, entrant handles never stored, rank index only.
- PER-03 (measured `capture_scheduler.py --status`): the Friday 20:00 ET snapshot job `nflverse_injuries_fri_2000` already exists and last ran OK 2026-11-27; a duplicate I added was reverted. PER-03's only remaining blocker is the owner's Sportradar key or NFL.com written consent.

## Next
1. On W7 return: rerun the lineups weekly chain for Week 13, confirm pick probability keyed to the active model, check no locked game changed, publish, verify scheduler jobs recover; launch the Splash capture agent.
2. On W8 return: inventory count; on W9-W12 returns: verify gating numbers from artifacts, fold their lane ROADMAP blocks in (one more fold-in unit), launch the X2 grade after W10 freezes v3, POOL-09 after the pointer is fixed.
3. Close out: one dashboard improvement, gates, handoff, commit, push.

## Open
- None.
