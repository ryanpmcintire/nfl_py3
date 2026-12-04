import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nfl_ats.splash_lines import read_splash_capture, splash_capture_paths

WINDOW_WEEKS = 17
WEEK_SLOTS = 18
FAMILY = "mkt25_opener_revision_forward2026"
DECLARATION = "docs/lanes/w5-market-forward-week12-2026-12-04.md"
GAME_FEATURES = Path("data/processed/game_features.parquet")
DATA_ROOT = Path("data")
OUT_DIR = Path("artifacts/mkt25_forward")
SCRATCH = Path("tests/scratch").resolve()


def slot(season, week):
    return (season - 2000) * WEEK_SLOTS + week


def fit_ratings(win):
    teams = sorted(set(win.home_team) | set(win.away_team))
    ix = {t: i for i, t in enumerate(teams)}
    X = np.zeros((len(win), len(teams) + 1))
    X[:, 0] = 1.0
    for k, (h, a) in enumerate(zip(win.home_team, win.away_team, strict=True)):
        X[k, 1 + ix[h]] += 1.0
        X[k, 1 + ix[a]] -= 1.0
    beta = np.linalg.lstsq(X, win.spread_line.to_numpy(float), rcond=None)[0]
    resid = win.spread_line.to_numpy(float) - X @ beta
    return beta[0], {t: beta[1 + i] for t, i in ix.items()}, resid


def refuse(message):
    print(f"refused: {message}", file=sys.stderr)
    sys.exit(2)


def opener_capture(season, week):
    paths = splash_capture_paths(DATA_ROOT, season, week)
    if not paths:
        refuse(f"no Splash capture for {season} week {week}")
    caps = [read_splash_capture(p, expected_season=season, expected_week=week) for p in paths]
    caps.sort(key=lambda c: (c.captured_at_et, str(c.path)))
    return caps[0]


def main():
    parser = argparse.ArgumentParser(
        description="Write the MKT-25 opener-revision forward rows for one week from the Tuesday "
        "Splash opener and closing-line ratings through the prior week."
    )
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument(
        "--week",
        type=int,
        default=None,
        help="default: the earliest regular-season week whose first game has not kicked off",
    )
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="allow a week already kicked off; the output folder must sit under tests/scratch",
    )
    args = parser.parse_args()
    now = pd.Timestamp.now(tz="UTC")
    out_dir = args.out_dir.resolve()
    if args.dry_run and not out_dir.is_relative_to(SCRATCH):
        refuse(f"--dry-run writes only under {SCRATCH}")
    if not args.dry_run and out_dir.is_relative_to(SCRATCH):
        refuse("a scratch folder is only for --dry-run")

    g = pd.read_parquet(GAME_FEATURES)
    g = g[g.game_type == "REG"].copy()
    if args.week is None:
        firsts = g[g.season == args.season].groupby("week").kickoff.min()
        upcoming = firsts[firsts > now]
        if upcoming.empty:
            refuse(f"no {args.season} regular-season week left to write")
        args.week = int(upcoming.index.min())
    cap = opener_capture(args.season, args.week)
    opened = pd.Timestamp(cap.captured_at_et).tz_convert("UTC")

    g["slot"] = [slot(s, w) for s, w in zip(g.season, g.week, strict=True)]
    here = slot(args.season, args.week)
    wk = g[g.slot == here].set_index("game_id")
    kick = {x.game_id: pd.Timestamp(x.kickoff_et).tz_convert("UTC") for x in cap.games}
    for gid in wk.index:
        kick.setdefault(gid, wk.loc[gid, "kickoff"])
    first_kick = min(kick.values())
    if now >= first_kick and not args.dry_run:
        refuse(f"week {args.week} first kickoff {first_kick.isoformat()} has passed")
    if opened >= first_kick:
        refuse(
            f"opener capture {opened.isoformat()} is not before "
            f"first kickoff {first_kick.isoformat()}"
        )

    win_all = g[(g.slot < here) & (g.slot >= here - WINDOW_WEEKS)]
    incomplete = win_all[win_all.spread_line.isna() | win_all.result.isna()]
    if len(incomplete):
        refuse(
            f"rating window has {len(incomplete)} games without a close or result: "
            f"{sorted(incomplete.game_id)[:5]}"
        )
    win = win_all.copy()
    prior_week = g[g.slot == win.slot.max()]
    stamps = {
        "window_closing_lines_latest_kickoff_utc": win.kickoff.max(),
        "opener_capture_utc": opened,
    }
    assert win.kickoff.max() < opened, (
        f"closing line of a game kicking off {win.kickoff.max()} is not available at {opened}"
    )
    assert (win.kickoff < opened).all()
    hfa, r, resid = fit_ratings(win)

    rows, zero, missing = [], [], []
    for x in cap.games:
        gk = kick[x.game_id]
        assert opened < gk, f"{x.game_id} opener captured {opened} after kickoff {gk}"
        if x.game_id not in wk.index or x.home not in r or x.away not in r:
            missing.append(x.game_id)
            continue
        assert wk.loc[x.game_id, "home_team"] == x.home and wk.loc[x.game_id, "away_team"] == x.away
        implied = hfa + r[x.home] - r[x.away]
        R = float(x.home_spread) - implied
        if R == 0:
            zero.append(x.game_id)
            continue
        follow = "HOME" if R > 0 else "AWAY"
        rows.append(
            {
                "game_id": x.game_id,
                "home": x.home,
                "away": x.away,
                "kickoff_utc": gk.isoformat(),
                "pool_home_spread": float(x.home_spread),
                "rating_home": float(r[x.home]),
                "rating_away": float(r[x.away]),
                "implied_home_margin": float(implied),
                "R": R,
                "follow_side": follow,
                "follow_team": x.home if follow == "HOME" else x.away,
            }
        )

    written = pd.Timestamp.now(tz="UTC")
    assert max(stamps.values()) <= opened <= written
    payload = {
        "family": FAMILY,
        "declaration": DECLARATION,
        "season": args.season,
        "week": args.week,
        "dry_run": args.dry_run,
        "written_at_utc": written.isoformat(),
        "first_kickoff_utc": first_kick.isoformat(),
        "written_before_first_kickoff": bool(written < first_kick),
        "opener_capture": str(cap.path).replace("\\", "/"),
        "opener_capture_utc": opened.isoformat(),
        "input_timestamps_utc": {k: v.isoformat() for k, v in stamps.items()},
        "rating_window": {
            "weeks": WINDOW_WEEKS,
            "first": [
                int(win.loc[win.slot.idxmin(), "season"]),
                int(win.loc[win.slot.idxmin(), "week"]),
            ],
            "last": [int(prior_week.season.iloc[0]), int(prior_week.week.iloc[0])],
            "games": len(win),
            "home_field": float(hfa),
            "fit_sd": float(resid.std()),
        },
        "games_on_board": len(cap.games),
        "games_without_rating": missing,
        "games_with_zero_revision": zero,
        "rows": rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    prior = sorted(out_dir.glob(f"{args.season}_week{args.week:02d}_*.json"))
    if prior:
        refuse(f"week {args.week} already written at {prior[0]}; the earliest record is kept")
    path = out_dir / f"{args.season}_week{args.week:02d}_{written.strftime('%Y%m%dT%H%M%SZ')}.json"
    with path.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, indent=1) + "\n")
    print(json.dumps({k: v for k, v in payload.items() if k != "rows"}, indent=1))
    for row in rows:
        print(
            row["game_id"],
            f"pool {row['pool_home_spread']:+.1f}",
            f"implied {row['implied_home_margin']:+.2f}",
            f"R {row['R']:+.2f}",
            row["follow_team"],
        )
    print(path)


main()
