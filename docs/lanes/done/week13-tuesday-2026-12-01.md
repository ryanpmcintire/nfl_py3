# week13-tuesday-2026-12-01

## Goal
Week 13 locked on the pool lines, pool-standing panel on Week 12, site published and pushed. Picks lock Sun Dec 6 4:00 PM ET (Thursday KC at LA locks at its 8:15 PM kickoff).

## State (Tue 2026-12-01 ET)
- 12:05 `splash_board_tue` FAILED (no capture), so `weekly_lock` MISSED at 14:20 and every Tuesday forward job behind it was BLOCKED/MISSED.
- 17:02 board read in Chrome (view only), 14 games, unchanged since the noon lock by construction (spreads lock Tue noon). Captured data/splash/2026_week13_20261201_1702.json; `splash_board_tue` MANUAL-RUN OK. Tiebreaker game DAL at SEA (Mon).
- Pool lines: KC -2.5 at LA; WAS -5.5 at TEN; CIN -7.5 at CLE; GB -6.5 at NO; LAC +6.5 at TB; DET -4.5 at ATL; SF -5.5 at NYG; JAX +3.5 at CHI; MIA +15.5 at DEN; PHI -4.5 at ARI; BUF -9.5 at NE; CAR +6.5 at MIN; HOU -2.5 at PIT; DAL +6.5 at SEA.
- 17:03 `weekly_lock` MANUAL-RUN started in background (log in session scratchpad).
- Pool standing after Week 12 (measured, Reports read view-only): rank 43 of 250, 93 points (10 in Week 12), leader 105, 38 entries above, 19 on 93. All 12 weekly column sums recomputed; Weeks 1-11 rows equal the prior file as a multiset; Week 12 picks-correct total 1928 equals the Week 12 column sum. Files: data/splash/field/2026_weekly_points_w01-12_raw.txt, 2026_week03-12_pick_distribution_raw.txt; pool01_field_best_pick and pool01_weekly_points --points 93 ran (w01-12 parquets written).
- Week 12 card (served, graded at pool lines): 8-8, Best Pick SEA +3.5 won. Entry scored 10.
- 17:43 weekly_lock MANUAL-RUN OK: 14 games recorded_and_verified, new weekly model 6c512687bac8d7d0 (was 875a31226dc75f15), card published to CURRENT_PREDICTIONS.md. Best Pick DEN -15.5 61.8%; tiebreaker DAL at SEA total 50.
- Missed jobs rerun OK: served_terms_check, forward_terms, mod25_wfj_forward, mod54_forward, mod27_pool_offset_forward (sides_changed=0), forward_ledger. The daemon itself picked up the still-open waiting jobs (lead99 read, team_hfa, per13) once the manual lock was OK; do not rerun those by hand.
- card_terms Week 13 recorded (data/card_terms/2026_week_13). Served terms carry the side against the raw model on BUF (model NE 67.3%), MIN (model CAR 56.2%), GB (model NO 56.0%), PHI (model ARI 59.6%), SF (model NYG 52.8%).
- Dashboard: pool rank tile adds last week's field average and best score (board_content.py last_week_text, board_terminal.py rank_foot). ruff and mypy clean on both files.

- Pool sims (measured, --weeks 6 --points 93 --rank 43): first place 1.3% at the stated chance (55%), 0.7% at the realised rate (93 of 179). The backtest no longer runs high from every start, so the replay sentence drops off the panel by its own rule. check_pool_standing exit 0 (files on Week 12).
- publish-board exit 0; rendered panel reads After Week 12, 43 of 250, with the new last-week line. test_public_board.py 134 passed; ruff format/check clean on src.

## Final state (2026-12-09)
- Week 13 settled: card as played 7-7, pool entry scored 8 (101 points, rank 47 of 250). Saturday to Monday refreshes failed (arrests step printed no JSON; fixed 12-09, lane week14-wednesday-2026-12-09.md). Closed.

## Next
1. Wednesday onward: watch PICK-CHANGE lines from the refresh jobs; Thursday KC at LA locks at 8:15 PM ET kickoff.
2. Owner's entry has no Week 13 picks yet (14 missing); the card is in CURRENT_PREDICTIONS.md and on the site.
3. After Sunday's 4:00 PM lock and Monday's game: move this lane to done/ and start the Week 14 Tuesday lane.

## Open
- None.
