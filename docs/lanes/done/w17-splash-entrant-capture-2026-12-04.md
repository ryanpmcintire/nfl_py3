# w17-splash-entrant-capture-2026-12-04

## Goal
Every entry's picks for Weeks 1-12 from Splash Standings > Picks by Week (view only, no handles or names stored), as per-week text files plus one parquet, checked against the page's "Picked by entries" counts; rank-1 entry's season lines rebuilt.

## State (2026-12-04 ~16:30 ET, backlog unit W17)
- Read in Chrome 15:38 ET with "Show season pts" on: 250 entries on all 12 week pages. Row order is the season standings and was identical on every week page (rank, season pts, entry no, highlighted row compared in page: 0 differences). Our entry is the highlighted row, idx 51 (rank 51, 93 pts).
- Measured: on every game of every week the counted picks equal the page's Picked by entries; one spread and one result per team (checked in page and again by the parser, exit 0).
- Files: data/splash/field/2026_entrant_picks_w01.txt .. w12.txt (format in each header), data/splash/field/2026_entrant_picks_w01-12.parquet (44,750 rows = entry x game; 250 entries, 12 weeks), data/splash/field/2026_leader_rank1_picks_w01-12_raw.txt (idx 1, rank 1, 105 pts; its W1-W10 lines are identical to the w01-11 file, so the same entry; W11 now full slate, W12 added).
- Script: scripts/pool_entrant_picks_parse.py (`--dump` splits compact page dumps into week files, then parses; `--leader-out`).
- Transcription check: page text reached disk by retyping get_page_text output. Dump hashes compared with the in-page hash: Weeks 1-6, 7 and 12 match exactly (W7 had one line fixed by hash, idx 71). Weeks 8-11 pass every count check but were not hash-checked.

## Tried
- javascript_tool output truncates near 1.3k characters; clipboard writeText hangs and execCommand copy returns false; get_page_text returns up to 50k characters inline (not to a file). Working path: replace the page body with a <pre> of compact text, get_page_text, Write, then compare a 31-multiplier string hash computed in page and in Python.
- Week switching: Radix combobox option needs pointerdown + pointerup + click. Scrolling the virtual table works with scrollIntoView on the last rendered row; the scroll-container search failed on some weeks.
- Season pts are blank in the files where the rank shows a tie (T); entry number blank for some single-entry rows.

## Next
1. Optional check of Weeks 8-11: page section hashes were W11 352828993 (5791 chars), W10 4070443516 (6126), W9 3536124508 (6402), W8 4264975485 (6072), computed on the compact section "@@W N ..." through its last E line; the compact dumps were in the session scratchpad, so rebuild the section from the week file (G lines + "wpts picks bp guess") to compare.
2. POOL-02 entrant skill can use the parquet directly (cover rate per idx, split-half by week).

## Open
- Week points do not equal correct picks + 1 for a correct Best Pick on 86-157 of 250 entries per week, so the scoring rule is something else (inferred, not measured). Fields are stored as shown; the parser only reports the gap.
- ROADMAP update (orchestrator places these; the row texts were not read in this unit):
  - POOL-02 (2026-12-04): Field pick capture now covers all 250 entries for Weeks 1-12 with each entry's side on every game, Best Pick game and tiebreak guess, keyed by an anonymous row index that is stable across weeks (data/splash/field/2026_entrant_picks_w01-12.parquet). Per-game counts match the page exactly. Entrant skill can now be measured from picks rather than weekly points.
  - POOL-06 (2026-12-04): Week-by-week field picks and Best Pick choices for Weeks 1-12 are on disk for every entry; the page's highlighted row (ours) is idx 51.
  - UI-29 (2026-12-04): The leader's full season pick lines (rank 1, 105 pts, Weeks 1-12) are in data/splash/field/2026_leader_rank1_picks_w01-12_raw.txt for any panel that compares our picks with the leader's.
