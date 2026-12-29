# Lanes

A lane file is the state a fresh session needs to continue a task after the
previous session was cleared. One file per task, named by a short slug. The
session that works a lane updates it whenever a unit of work completes, and
every final response ends with a one-line clear verdict (AGENTS.md, Lanes and
clearing). The status line shows the most recently touched lane.

A lane file has five short sections and stays under one page:

- **Goal**: one or two sentences, including what done looks like.
- **State**: what is shipped, committed or pushed; exact file paths.
- **Tried**: what was attempted and the measured result, so it is not redone.
- **Next**: the exact next step, with the command or file to open.
- **Open**: questions only the owner can answer, and decisions deferred.

Lanes that are finished move to `done/` with a final State section. A fresh
session reads this index, then the lane the prompt names, or the most recently
modified lane when the prompt just says to continue.

## Active

- [week17-tuesday-2026-12-29](week17-tuesday-2026-12-29.md) - START HERE 2026-12-29: Week 17 locked Tuesday on the pool lines after a first lock failed closed (the lineup job re-pointed the active forecast mid-run; guarded now); pool panel on Week 16; playoff-stakes reads for Week 17; daemon restart still owed.
- [week16-wednesday-2026-12-23](week16-wednesday-2026-12-23.md) - 2026-12-23: Week 16 locked Wednesday on the pool lines after a third missed Tuesday; causes of the 12-12..12-23 job failures, their fixes, and the held arrests member with its restore steps.
- [frozen-logs-roster-rerelease-2026-12-23](frozen-logs-roster-rerelease-2026-12-23.md) - 2026-12-23: why the g55, MOD-25 and draft-capital forward logs refused since 12-12, and the repair.
- [week15-thursday-2026-12-17](done/week15-thursday-2026-12-17.md) - DONE 2026-12-17. All 16 FTPL lines and paper picks verified. The card, tiebreaker, lineups and deadlines are published.
- [week14-wednesday-2026-12-09](week14-wednesday-2026-12-09.md) - START HERE 2026-12-09: Week 14 locked Wednesday after the Tuesday capture failed; refresh outage of 12-05..12-07 traced to the arrests step printing no JSON and fixed; player-arrest member restored; validation v12 enrolled; pool panel on Week 13; open: arm B and draft-capital forward logs refuse to write since 12-03, off-site backup stale lock (owner).
- [ats-form-and-team-record-2026-11-23](done/ats-form-and-team-record-2026-11-23.md) - DONE 2026-11-23: hot/cold ATS streaks backtested 2011-25 (momentum refuted; early-season fade of the hot road team is real but adds nothing to the model, same as mod57-p2r); per-team model records (NYJ 14-24 picked 2020-25, not usable for picks); board column "Model on this team" shows this season's record.
- [goal-55-backwards-2026-11-21](goal-55-backwards-2026-11-21.md) - START HERE for the owner's 55% model goal (2026-11-21): model alone at the opener 802-701; best servable arm, gameday who-plays (S_ALL_v2), 812-691, serving test failed, frozen forward log built for Weeks 12-18; who-plays and market ceilings both 823 of 827 needed; Tuesday 11-24 go-live steps in its Next.
- [full-steam-2026-11-14](full-steam-2026-11-14.md) - START HERE 2026-11-14: simulator final run finished and graded 20:10 ET (SIM-08 and SIM-30 closed, nothing served); Sunday and Tuesday lists in its Next; roadmap reconcile of 100 stale rows in four groups; dashboard unit; pool-standing alarm; refill queue in its Next.
- [pool-standing-refresh](pool-standing-refresh.md) - 2026-11-12: weekly refresh of the dashboard's pool-standing panel (Splash standings read, three scripts, publish); Week 9 done (rank 65 of 250, 70 points); scheduler staleness check still to add.
- [sim-finish-2026-11-11](done/sim-finish-2026-11-11.md) - DONE 2026-11-14 20:10 ET: final forecaster run graded and recorded; SIM-08 and SIM-30 closed, the simulator serves nothing; summary in docs/sim_engine_summary.md. Only SIM-29 remains for the simulator (lane sim-29-simulated-lineup-from-the-wording-read.md, forward weeks from about Week 12, also carries the push-mass forward log).
- [mod57-sixty-percent](mod57-sixty-percent.md) - START HERE 2026-11-11: owner goal 60% held out at the pool line; read its RESUME HERE block, then the UPDATE block under it. Held out 55.2% (59.4% in weeks 2-6, 52.8% in weeks 13-18); the pool copies FanDuel's Tuesday line. The afternoon's early-season inputs (coach, roster, quarterback and draft-class change; 16 looks) show no tell and a later-market label proved unusable; no base-model unit is queued. Leads alive: early-season overreaction term for 2027, deadline juice on quiet games. Scheduler checks due Thursday 11-12 and Sunday 11-15.
- [fix-picks-2026-11-10](fix-picks-2026-11-10.md) - START HERE 2026-11-10: season audit (card 70-66, current structure replays 80-56), pool-line offset term had gone silent on a single-book anchor and is fixed, Week 10 locked and refreshed (HOU, DAL, NYG flipped), at-market conversion removed, validation v9 enrolled; silent-term alarm jobs live; unit lanes fix-picks-u1..u8 and eng-served-terms-liveness-check.
- [backlog-all-2026-11-02](backlog-all-2026-11-02.md) - 2026-11-02: owner asked to finish all 57 open rows; triage in backlog-triage-g1..g6-2026-11-02.md; wave 1 running (reconcile, SIM-11 ST latent, LEAD-28/PER-07, SKY-01, LEAD-76, LEAD-89).
- [week9-lock-2026-11-03](week9-lock-2026-11-03.md) - START HERE 2026-11-03: Tuesday board read (Chrome), weekly_lock with the pool hook term live, post-lock checks, tell the owner Week 9 and Week 8 final.
- [mod27-better-picks](mod27-better-picks.md) - 2026-11-02: owner asked for better picks after Week 8 (4-9 Tuesday card); whole-chain audit, pool hook served two-stage (fd1d0278), pool line off the market 36-22 tracked weekly, many units measured and not served.
- [sim11-strength-transmission](done/sim11-strength-transmission.md) - 2026-11-02: AR(1) form arm --form 3 rejected (10/14 gates v 13/14; late-season R2 no gain); default unchanged; next mechanism per the lane.
- [week8-saturday-checks-2026-10-31](week8-saturday-checks-2026-10-31.md) - 2026-10-31: overnight crash recovered (F: NTFS repair, scheduler state lost); line moves, injury roundup, Saturday refresh; validation v5 enrolled.
- [week8-lock-2026-10-27](week8-lock-2026-10-27.md) - 2026-10-27: Week 8 board read by agent after the noon capture failed; locked, published, pushed; Best Pick CHI +3.5.
- [pool-leader-romana](pool-leader-romana.md) - 2026-10-27: pool leader's edge is entirely the 24 games our card played against the line move (8-16; theirs 14-3); history says following the move does not beat the card; Best Pick backtests recorded.
- [pool-hook-term](pool-hook-term.md) - 2026-10-27: half-point pool hook over whole-number market lines as a fitted term, graded at simulated pool lines.
- [mod23-unit10b-draft-capital-v2](mod23-unit10b-draft-capital-v2.md) - 2026-10-27: starter draft capital with the combine match bug fixed via nflverse draft picks.
- [mod25-v3-sim11-distill](mod25-v3-sim11-distill.md) - 2026-10-28: synthetic-data student on the SIM-11 engine; v3/v4 proxy gains were contaminated by the drive library; clean walk-forward 2020-25 794-709 / 802-701 v base 802-701; 2026 forward read was in-sample, redo from locked predictions.
- [public-ticket-term](public-ticket-term.md) - 2026-10-27: public ticket share and money-minus-tickets as fitted fifth terms (the pool's crowd side went 45-62 in 2026).
- [mod23-unit10r-robust-wide](mod23-unit10r-robust-wide.md) - 2026-10-27: winsorized/Huber base target on the untested 0.4-0.8 grid plus a garbage-time/non-offensive-TD label.
- [pick-chain-audit-2026](pick-chain-audit-2026.md) - 2026-10-25: whole-chain audit of the degraded 2026 card; flags were all found Aug-Sep 2026 so their history is in-sample; served stack now counts only flags with a winning post-discovery record (protection); GB@DET moved to DET before the lock.
- [sim11-strength-transmission](done/sim11-strength-transmission.md) - 2026-10-28: new default 13/14 on the 6-seed mean (era-aligned latent 2009-25, leader clock-kill drives, Q4 score-state FG fit); only weeks 10-18 R2 .129 v floor .131 remains; drift, defence and QB shocks ruled out.
- [sim10-drive-resampler](done/sim10-drive-resampler.md) - LOCKED 2026-10-24: drive-level resampler, quarter strata default; 12/14 gates on the 3-seed mean; strength variance and late R2 still fail. The mod25e-* lanes below are superseded.
- [lead99-llm-read](lead99-llm-read.md) - 2026-10-20: blind sharp-style LLM read logged forward as a future fitted term; Week 7 Tuesday view recorded; 5 scheduled runs a week.
- [week7-lock-2026-10-20](week7-lock-2026-10-20.md) - 2026-10-20: Week 7 board read by agent after the noon capture failed; locked and published; Best Pick NYJ -4.5 carried by situational adjustments; validation v4 enrolled.
- [mod23-unit6-availability-history](mod23-unit6-availability-history.md) - 2026-10-16: own backup-QB games discounted: +0.40 pts both eras, pooled P+ 0.93; unit 6b (dose, non-QB) adds nothing; unresolved.
- [armb-forward-log](armb-forward-log.md) - 2026-10-16: unit 6 arm B logged beside the served card Weeks 7-18 (Thu 19:10, Sun 11:10); score after Week 18 only.
- [lead98-price-skew](lead98-price-skew.md) - 2026-10-16: opener price skew as a fifth term: Tuesday +0.41 (P+ 0.91), full -0.20, Brier worse; not served.
- [per-flag-weights](per-flag-weights.md) - 2026-10-16: Tuesday-fit coefficients same picks, Brier P+ 0.66, not served; card now quotes Tuesday and late-week landing rates.
- [mod25e-e129-reach](mod25e-e129-reach.md) - superseded by SIM-10 (2026-10-24).
- [mod25e-e131-sdgap](mod25e-e131-sdgap.md) - superseded by SIM-10 (2026-10-24).
- [backup-offsite-timeout](backup-offsite-timeout.md) - 2026-10-16: restic job timed out 10-04 and 10-11; fix in progress.
- [backlog execution](backlog-execution-2026-09-28.md) - 2026-09-28: operations fixes and truthful scheduler status verified; special-teams season-lagged builder produced 7,413 ratings across four declared fits; host verification awaits explicit approval.
- [backlog research checkpoint](done/backlog-research-2026-09-28.md) - 2026-09-28: corrected frozen scorecard and pool chronology; completed four-cell precision replay and simulator terminal-rule repair/regrade.
- [independent-combination-validation](independent-combination-validation.md) - 2026-10-20: v3 stopped by the source guard after 10-18 pinned edits; v4 enrolled for Weeks 7-18 (179 games), Week 7 captured.
- [backlog-batch-2026-09-26](backlog-batch-2026-09-26.md) - 2026-09-26: 16 finished research lanes closed to done/; see State for what each closed on.
- [sim08-simulator-rebuild](done/sim08-simulator-rebuild.md) - 2026-09-28: historical overtime terminal rules repaired and regraded; 30,006 simulations retained, four unresolved records; simulator remains unserved.
- [lead53-sunday-renomination](lead53-sunday-renomination.md) - 2026-09-24: ranks on the served four-term probability; after Sun 10:00 ET grep BEST-PICK-LEDGER in data/scheduler_log.txt for the Week 3 pairing.
- [lead64-friday-designations](lead64-friday-designations.md) - 2026-09-24: headline designations lead the official file but only n=3 checkable; not wired; rerun the join after more weeks now that inactives capture works.
- [pol10-prospective-2026](pol10-prospective-2026.md) - 2026-09-28: frozen card 28-19, one pending; exact proof supports 24 raw baselines (23 decisive) and three market pairs; unavailable rows retained.
- [positive-control-power](positive-control-power.md) - 2026-09-28: full original 16-cell precision curve completed; all 96 diagnostics retained; no natural signal closed.
- [free-odds-sources](free-odds-sources.md) - 2026-09-28: completed-capture freshness, provider/UTC guards, explicit public team identities and response-completion hashes verified; new Tuesday/Thursday jobs active.
- [news-trigger-refresh](news-trigger-refresh.md) - MKT-08 dispatch implemented and verified; prospective comparison awaits new events.
- [gh-window-incident](gh-window-incident.md) - prior runaway CLI windows remain a separate investigation; no gh commands used for this deployment.

- [confidence-best-pick-unification](confidence-best-pick-unification.md) - 2026-09-28: immutable full contender snapshots, interrupted-write recovery and integrity-gated readiness verified; future observations required.


- [pool-rank-card](pool-rank-card.md) - 2026-09-28: all 32 games retained; 31 public captures lack completion-time proof and one is missing; fit fails closed, future capture repaired.
- [token-diet](token-diet.md) — session-startup token cost cut about 80%; remaining: trim the three 15 KB+ open ROADMAP rows (owner text) and decide whether `.claude/` hooks should be tracked
- [sunday-market-probability](sunday-market-probability.md) — activated 2026-09-20 as `leader_median_through_sunday_prekick_v1`; six unresolved metric/protocol cells recorded under `sunday_market_probability_fixed_v1`.

## Done

- [week13-tuesday-2026-12-01](done/week13-tuesday-2026-12-01.md) - 2026-12-01: Week 13 board read by agent after the noon capture failed; locked, pool panel on Week 12, published; card finished 7-7, entry scored 8 (rank 47 of 250).
- [week11-lock-2026-11-17](done/week11-lock-2026-11-17.md) - 2026-11-17: invalid source-policy risk broke source jobs from 11-16; fixed; board read, v4 bundle landed, weekly_lock verified, validation v10 enrolled, pool panel After Week 10; pushed 62d554ea.
- [why-this-pick-flipback](done/why-this-pick-flipback.md) - 2026-10-31: board explanation follows the explanation's own side after a flip back; prefix wording true before lock.
- [registry-split](done/registry-split.md) - 2026-10-20: registry/weak_signals.json split into 392 per-family shards under registry/weak_signals/.
- [card-table-ledger-sync](done/card-table-ledger-sync.md) - 2026-10-16: card table rewrites from the refresh ledger rows; card, board and alerts share the held Tuesday Best Pick until the Sunday re-nomination.
- [one backlog](done/backlog-accounting.md) - 2026-09-28: one canonical list and count; unknown statuses fail visibly; selected-batch completion wording corrected.
- [seven-category implementation batch](done/seven-backlog-completion.md) - 2026-09-28: selected implementation work completed; remaining work stays in the single backlog in ROADMAP.md.

- [current-week-pressure-inputs](done/current-week-pressure-inputs.md) - 2026-09-28: Week 3 updated; current-season PBP ingestion and publication coverage repaired; locked decisions and enrolled model preserved.
- [backlog-batch-2026-09-25](done/backlog-batch-2026-09-25.md) - 2026-09-25: standing backlog lane; batch 1 = queued registry records + one UI-20 improvement.
- [inactives-capture-empty](done/inactives-capture-empty.md) - 2026-09-24: RotoWire fallback now parses (150 rows on an archived page); closed 2026-09-26: live Thursday T-90 capture returned 11 real rows.
- [lead59-archive-battery](done/lead59-archive-battery.md) - 2026-09-26: referee type-trait bins recorded and committed (93ba72d); ROADMAP LEAD-59 reflects the finding.
- [line-move-regrade-legacy](done/line-move-regrade-legacy.md) - 2026-09-26: batches 2-4 all recorded; division-revenge and special-teams-return resolved wrong-sign, rest unresolved_below_power.
- [market-move-decomposition](done/market-move-decomposition.md) - 2026-09-26: all 6 market_move_decomposition_v1 cells recorded, all unresolved_below_power.
- [mod18-spread-regime](done/mod18-spread-regime.md) - 2026-09-26: served and extended-window spread-regime cells recorded unresolved_below_power; served card unchanged.
- [total-conditioned-lattice](done/total-conditioned-lattice.md) - 2026-09-26: total-banded key-number lattice log-loss and accuracy cells recorded unresolved_below_power.
- [opener-population-backfill](done/opener-population-backfill.md) - 2026-09-26: 2011-2025 discrete-read population built as a challenger/sanity artifact; no record commands were ever drafted (looks only).
- [pooled-signal-model](done/pooled-signal-model.md) - 2026-09-26: MOD-20 units 1-6 all recorded; served four-term base beats every structural variant tried.
- [conditional-signal-atlas](done/conditional-signal-atlas.md) - 2026-09-26: MOD-19 atlas committed, ROADMAP updated, published to the live site in a prior session.
- [scheduler-once-timeout](done/scheduler-once-timeout.md) - 2026-09-26: fixed and committed `786a569`; scheduler suites green.
- [lane-replay-dream-rsi](done/lane-replay-dream-rsi.md) - 2026-09-26: ENG-45 units 1-2 measured (unresolved); unit 3 not recommended.
- [prospective-leads-2026-09-23](done/prospective-leads-2026-09-23.md) - 2026-09-26: total-conditioned-lattice challenger fully wired and verified; nothing blocks it.
- [opener-error-transfer](done/opener-error-transfer.md) - 2026-09-26: XLG-09 unit 5 recorded; pooling mechanism refuted on line movement, CFB-only term stays unresolved.
- [surface-switch-fitted-term](done/surface-switch-fitted-term.md) - 2026-09-26: six ENV-02 cells recorded unresolved_below_power; not served.
- [lead65-protection-window-split](done/lead65-protection-window-split.md) - 2026-09-26: served flag sum kept unchanged; week-gated variant stays a tracked prospective challenger.
- [clv-metric-everywhere](done/clv-metric-everywhere.md) - 2026-09-26: ENG-47 line-move-toward-pick yardstick live everywhere; paired eval (5 cells) unresolved_below_power.
- [every-metric-every-experiment](done/every-metric-every-experiment.md) - 2026-09-26: ENG-46 implementation and backfill complete; backfilled-look accounting policy question carried to backlog-batch-2026-09-26.
- [week3-research-recorders](done/week3-research-recorders.md) - 2026-09-25: all Week 3 challengers recorded (59 recorded, 4 skipped, 0 missing); the tiebreaker shade skips by design.
- [card-freshness-and-log-labels](done/card-freshness-and-log-labels.md) - 2026-09-24: refresh passes rewrite the card's freshness line; no follow-rule log label.
- [four-term-nonlinear-check](done/four-term-nonlinear-check.md) - 2026-09-24: trees on the four served terms resolved worse (-1.26 pts, wrong sign); interactions unresolved.
- [four-term-extended-training](done/four-term-extended-training.md) - 2026-09-24: 2011-2025 training does not beat served 2020-2025 training (-0.27 pts, P+ 0.25); recorded.
- [publish-predictions-preservation](done/publish-predictions-preservation.md) - 2026-09-24: same-week republish keeps the late-week refresh block; inactive challengers skip by name.
- [ui20-2026-09-24](done/ui20-2026-09-24.md) - 2026-09-24: Cover chance tooltip states distance from a coin flip.
- [lead61-second-half-channel](done/lead61-second-half-channel.md) - 2026-09-24: no free second-half source; challenger skips by name.
- [mod17-unified-served-numbers](done/mod17-unified-served-numbers.md) - 2026-09-24: tiebreaker lattice centres on the served side.
- [coordinator-adjudication-2026](done/coordinator-adjudication-2026.md) - 2026-09-24: in-season scan covers 2026; weekly coordinators_tue re-run adjudicates any 2026 edit.
- [statistical-audit-2026-09-15](done/statistical-audit-2026-09-15.md) - closed 2026-09-24: flip-chain and lookup findings superseded by the four-term probability and served-probability display; decisive-record rule lives in AGENTS.md.
- [injury-scenario-producer](done/injury-scenario-producer.md) - PER-10 closed 2026-09-24: margin mapping fit and scenario mixture graded; both cells recorded unresolved_below_power; kernel stays out of src/.
- [odds-api-key-deactivated](done/odds-api-key-deactivated.md) - closed: owner cancelled The Odds API on purpose (2026-09-19); paid jobs disabled; current odds come from free sources (free-odds-sources lane). Never raise it as an owner action.
- [base-model-recency](done/base-model-recency.md) - 2026-09-23: recent-season weighting flat in the pick model; standalone margins resolved worse.
- [extended-population-regrade](done/extended-population-regrade.md) - 2026-09-23: three Tuesday terms on 2011-2025, all unresolved.
- [fit-ridge-derivation](done/fit-ridge-derivation.md) - 2026-09-23: fit constants traced; nested ridge picks the same games; Strong beats Slight on 2011-2025.
- [tuesday-terms-line-move](done/tuesday-terms-line-move.md) - 2026-09-23: five Tuesday terms on line movement; fan-forum variant a resolved wrong sign.
- [players-on-field-rating](done/players-on-field-rating.md) - MOD-22 units 1-3, 2026-09-23: four fitted terms unresolved, Tuesday availability change not reconstructible; family open, cached construct exhausted.
- [ui20-confidence-column-guide](done/ui20-confidence-column-guide.md) - 2026-09-23: Confidence column hover help and Column guide entry published.
- Superseded 2026-09-23 when the four-term fitted probability became the served side selector (2026-09-20); their open questions were about flip rules that no longer serve: [four-term-probability](done/four-term-probability.md), [joint-probability-model](done/joint-probability-model.md), [market-updated-model](done/market-updated-model.md), [served-flip-rules-hold](done/served-flip-rules-hold.md), [leader-median-model-confidence](done/leader-median-model-confidence.md), [handle-follow-override-defect](done/handle-follow-override-defect.md), [best-pick-served-score-ranker](done/best-pick-served-score-ranker.md).
- [ui20-books-now-count](done/ui20-books-now-count.md) - 2026-09-23: Books now shows the book count, never a sportsbook name.
- [displayed-confidence-served-probability](done/displayed-confidence-served-probability.md) - 2026-09-23: in-sample lookup removed; the card shows the served fitted probability.
- [spread-explorer-discrete](done/spread-explorer-discrete.md) - 2026-09-23: spread explorer serves the discrete margin read.
- [small-maintenance-2026-09-23.md](done/small-maintenance-2026-09-23.md) — roadmap scheduler guidance now matches the conditional workflow; lane-index and root README links verified.
- [week3-lines-2026-09-22](done/week3-lines-2026-09-22.md) - genuine pool lines, all 16 Week 3 picks, paper decisions, and generated dashboard completed.
- [week-card-consistency](done/week-card-consistency.md) - Weeks 1-3 share seven columns and interactive game details, verified on desktop and mobile.
- [agent-harness-hygiene](done/agent-harness-hygiene.md) - shared policy and conditional workflow consolidated; repeated local prompt injection removed.
- [dashboard-week-filter-repair](done/dashboard-week-filter-repair.md) - 2026-09-22: filter only the weekly card; preserve the dashboard and interactive game details, verified on desktop and mobile.
- [injury-current-season-capture](done/injury-current-season-capture.md) - 2026-09-22: failed current-season requests preserve existing data and leave no empty capture directory; broader Friday/Sunday acquisition remains open.
- [Backlog triage and deployment](done/backlog-triage-2026-09-22.md) - completed batch deployed; scoped blockers and next-work pointers saved.

- [weekly-card-readiness](done/weekly-card-readiness.md) - 2026-09-22: current-week selector, original archived picks, readiness, and parallel dashboard fixes verified; Week 3 input acquisition remains active.
- [dashboard-lineup-toggle-state](done/dashboard-lineup-toggle-state.md) - 2026-09-22: initial lineup toggle state agrees with visible content.
- [dashboard-formation-selection-state](done/dashboard-formation-selection-state.md) - 2026-09-22: formation controls expose the selected player.
- [dashboard-column-guide](done/dashboard-column-guide.md) - 2026-09-22: accessible plain-language guide to card columns.
- [dashboard-ticker-keyboard](done/dashboard-ticker-keyboard.md) - 2026-09-22: each ticker matchup appears once in keyboard navigation.
- [lead64-card-designations](done/lead64-card-designations.md) - 2026-09-22: current injury designations and names appear on the card; wider acquisition workflow remains open.

- [windows-linux-recovery](done/windows-linux-recovery.md) - 2026-09-20: restored Windows dependencies and scheduler, isolated Linux environment instructions, repaired Shopify skill YAML, verified all gates and regenerated dashboard locally

- [halves-ledger-lockday](done/halves-ledger-lockday.md) — 2026-09-12
- [dashboard-2026-09-12-evening](done/dashboard-2026-09-12-evening.md) — 2026-09-12, Books-now market-move line
