import argparse
import re
import sys
from pathlib import Path

import pandas as pd

HEADER = [
    "# source: Splash FTPL Standings > Picks by Week > Week {week}, All entries (250), Show "
    "season pts on; "
    "read view-only in Chrome {read_time} by the agent (backlog unit W17)",
    "# entrant handles and names deliberately not stored; idx is the row order on the page, "
    "which follows the "
    "season standings at read time and was identical on all 12 week pages (checked in page)",
    "# checked in page: per-game pick counts equal the page's Picked by entries on every game; "
    "one spread and one "
    "result per team; 250 entries",
    "# G <game> <AWAY@HOME> <away_score> <home_score> <away_spread> <away_picked_by_entries> "
    "<home_picked_by_entries> <side_marked_correct a|h|p> [TB = tiebreak game]",
    "# E <idx> <season_rank_shown> <season_pts_at_read|-> <week_pts> <entry_no|-> <picks> "
    "<best_pick_game> "
    "<tb_guess|-> <is_ours>",
    "# picks: one character per game in G order, a = away team, h = home team, - = no pick "
    "shown; a capital letter "
    "is a pick the page says the commissioner made; best_pick_game 0 = none shown; season_pts "
    "is - where the rank "
    "is tied (T) because the reader did not parse it there",
]


def split_dumps(dumps, out_dir, season, read_time):
    standings, weeks, current = {}, {}, None
    for dump in dumps:
        for line in Path(dump).read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("@@END"):
                continue
            if line == "@@S":
                current = "S"
                continue
            if line.startswith("@@W "):
                current = int(line.split()[1])
                weeks[current] = {"games": [], "entries": []}
                continue
            if current == "S":
                idx, rank, pts, entry_no, ours = line.split(" ")
                standings[int(idx)] = (rank, pts, entry_no, ours)
            elif line.startswith("G "):
                weeks[current]["games"].append(line)
            else:
                weeks[current]["entries"].append(line)
    written = []
    for week, data in sorted(weeks.items()):
        lines = [h.format(week=week, read_time=read_time) for h in HEADER] + data["games"]
        for i, row in enumerate(data["entries"], start=1):
            wpts, picks, bp, guess = row.split(" ")
            rank, pts, entry_no, ours = standings[i]
            lines.append(f"E {i} {rank} {pts} {wpts} {entry_no} {picks} {bp} {guess} {ours}")
        path = Path(out_dir) / f"{season}_entrant_picks_w{week:02d}.txt"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(path)
    return written


def negate(spread):
    if spread.startswith("-"):
        return "+" + spread[1:]
    if spread.startswith("+"):
        return "-" + spread[1:]
    return spread


def to_float(spread):
    return 0.0 if spread.upper() in ("PK", "EVEN") else float(spread)


def to_int(value):
    return int(value) if re.fullmatch(r"-?\d+", value) else None


def parse_week(path, week, expected):
    games, entries = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        t = line.split(" ")
        if t[0] == "G":
            away, home = t[2].split("@")
            games.append(
                {
                    "game": int(t[1]),
                    "away": away,
                    "home": home,
                    "away_score": int(t[3]),
                    "home_score": int(t[4]),
                    "away_spread": t[5],
                    "home_spread": negate(t[5]),
                    "page_away": int(t[6]),
                    "page_home": int(t[7]),
                    "correct": t[8],
                    "tiebreak": len(t) > 9 and t[9] == "TB",
                }
            )
        elif t[0] == "E":
            entries.append(t[1:])
    problems = []
    if len(entries) != expected:
        problems.append(f"entries {len(entries)} != {expected}")
    tb_games = [g for g in games if g["tiebreak"]]
    tb_total = tb_games[0]["away_score"] + tb_games[0]["home_score"] if tb_games else None
    counts = {g["game"]: [0, 0] for g in games}
    rows, pts_mismatch = [], 0
    for idx, rank, season_pts, wpts, entry_no, picks, bp, guess, ours in entries:
        if len(picks) != len(games):
            problems.append(f"idx {idx} has {len(picks)} picks for {len(games)} games")
            continue
        correct_n, bp_correct = 0, False
        for g, ch in zip(games, picks, strict=True):
            side = {"a": "away", "h": "home"}.get(ch.lower())
            if side:
                counts[g["game"]][0 if side == "away" else 1] += 1
            result = None
            if side:
                result = (
                    "push"
                    if g["correct"] == "p"
                    else ("correct" if g["correct"] == ch.lower() else "incorrect")
                )
            is_bp = int(bp) == g["game"]
            if result == "correct":
                correct_n += 1
                bp_correct = bp_correct or is_bp
            g_guess = to_int(guess)
            rows.append(
                {
                    "week": week,
                    "idx": int(idx),
                    "season_rank_shown": rank,
                    "season_pts_at_read": to_int(season_pts),
                    "week_pts": to_int(wpts),
                    "entry_no": to_int(entry_no),
                    "is_ours": ours == "1",
                    "game": g["game"],
                    "away": g["away"],
                    "home": g["home"],
                    "away_score": g["away_score"],
                    "home_score": g["home_score"],
                    "tiebreak_game": g["tiebreak"],
                    "side": side,
                    "picked_team": g[side] if side else None,
                    "picked_spread": to_float(g[f"{side}_spread"]) if side else None,
                    "picked_spread_text": g[f"{side}_spread"] if side else None,
                    "commissioner_pick": ch in "AH",
                    "best_pick": is_bp,
                    "pick_result": result,
                    "tb_guess": g_guess,
                    "tb_diff": abs(g_guess - tb_total)
                    if g_guess is not None and tb_total is not None
                    else None,
                }
            )
        if to_int(wpts) is not None and to_int(wpts) != correct_n + (1 if bp_correct else 0):
            pts_mismatch += 1
    for g in games:
        got = counts[g["game"]]
        if got != [g["page_away"], g["page_home"]]:
            problems.append(
                f"game {g['game']} {g['away']}@{g['home']} counted {got} page "
                f"{[g['page_away'], g['page_home']]}"
            )
    return games, rows, problems, pts_mismatch


def leader_line(week, games, rows):
    parts = []
    for g in games:
        r = next(x for x in rows if x["game"] == g["game"])
        if r["side"] is None:
            parts.append("-")
            continue
        bp = " Best Pick" if r["best_pick"] else ""
        parts.append(f"{r['picked_team']} {r['picked_spread_text']}{bp} {r['pick_result']}")
    r0 = rows[0]
    tail = f"{r0['tb_diff']} ({r0['tb_guess']})" if r0["tb_guess"] is not None else "-"
    return f"W{week}: " + " ".join(parts) + f" {tail}"


def main():
    ap = argparse.ArgumentParser(
        description="Split and parse Splash Picks by Week entrant captures into one parquet."
    )
    ap.add_argument("--dir", default="data/splash/field")
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--weeks", default="1-12")
    ap.add_argument("--expected-entries", type=int, default=250)
    ap.add_argument("--dump", nargs="*", default=[])
    ap.add_argument("--read-time", default="")
    ap.add_argument("--out", default=None)
    ap.add_argument("--leader-out", default=None)
    ap.add_argument("--leader-idx", type=int, default=1)
    args = ap.parse_args()
    base = Path(args.dir)
    if args.dump:
        for p in split_dumps(args.dump, base, args.season, args.read_time):
            print(f"wrote {p}")
    lo, hi = (int(x) for x in args.weeks.split("-"))
    all_rows, leader, failed = [], [], False
    for week in range(lo, hi + 1):
        path = base / f"{args.season}_entrant_picks_w{week:02d}.txt"
        if not path.exists():
            print(f"W{week}: missing {path}")
            failed = True
            continue
        games, rows, problems, pts_mismatch = parse_week(path, week, args.expected_entries)
        print(
            f"W{week}: entries {len({r['idx'] for r in rows})} games {len(games)} "
            f"count_problems {len(problems)} "
            f"week_pts_vs_correct_plus_best_pick_mismatch {pts_mismatch}"
        )
        for p in problems:
            print(f"  {p}")
        failed = failed or bool(problems)
        all_rows.extend(rows)
        lrows = [r for r in rows if r["idx"] == args.leader_idx]
        if lrows:
            leader.append((week, leader_line(week, games, lrows), lrows[0]))
    df = pd.DataFrame(all_rows)
    out = (
        Path(args.out)
        if args.out
        else base / f"{args.season}_entrant_picks_w{lo:02d}-{hi:02d}.parquet"
    )
    df.to_parquet(out, index=False)
    print(f"wrote {out} rows {len(df)} entries {df['idx'].nunique()} weeks {df['week'].nunique()}")
    if args.leader_out and leader:
        r0 = leader[-1][2]
        header = [
            f"# source: Splash FTPL Standings > Picks by Week, the entry at season rank "
            f"{r0['season_rank_shown']} "
            f"({r0['season_pts_at_read']} points) read view-only in Chrome {args.read_time} by "
            "the agent; "
            f"lines rebuilt from {args.season}_entrant_picks_wNN.txt",
            "# entrant handle deliberately not stored",
            '# one line per week: picks in page order as "TEAM spread[ Best Pick] '
            'correct|incorrect", '
            'trailing "<tiebreak diff> (<guess>)"',
        ]
        Path(args.leader_out).write_text(
            "\n".join(header + [x[1] for x in leader]) + "\n", encoding="utf-8"
        )
        print(f"wrote {args.leader_out} weeks {len(leader)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
