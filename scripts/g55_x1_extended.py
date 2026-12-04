from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import g55_u1_deadline_actives as u1
from g55_u4_neutral_usage_ceiling import PARTICIPATION
from mod57_p2c_uncorrected_error_model import SBR

from nfl_ats.players import (
    attach_snap_player_ids,
    canonicalize_rosters,
    canonicalize_snaps,
    load_player_snapshot,
    player_snapshot_from_root,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/g55_x1"
REPRO = OUT / "repro_default_seasons"
FROZEN_U1 = ROOT / "artifacts/g55_u1"
DEFAULT_SEASONS = u1.SEASONS
GAMEDAY_STATUS = ("ACT", "INA")


def parse_seasons(text):
    seasons = []
    for part in text.split(","):
        if "-" in part:
            low, high = part.split("-")
            seasons.extend(range(int(low), int(high) + 1))
        else:
            seasons.append(int(part))
    return tuple(sorted(set(seasons)))


def run_actives(seasons, out):
    original = {
        name: getattr(u1, name) for name in ("SEASONS", "GRADE_SEASONS", "OUT", "live_captures")
    }
    u1.SEASONS = tuple(seasons)
    u1.GRADE_SEASONS = tuple(s for s in seasons if s != u1.LIVE_SEASON)
    u1.OUT = out
    u1.live_captures = lambda rows, tg: {"skipped": "2026 capture summary not part of the table"}
    try:
        u1.main()
    finally:
        for name, value in original.items():
            setattr(u1, name, value)


def compare_frames(left, right):
    if list(left.columns) != list(right.columns) or len(left) != len(right):
        return {
            "equal": False,
            "columns_left": list(left.columns),
            "columns_right": list(right.columns),
            "rows": [len(left), len(right)],
        }
    report = {"equal": True, "rows": len(left), "columns": {}}
    for column in left.columns:
        a, b = left[column], right[column]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            diff = np.nanmax(np.abs(a.to_numpy(float) - b.to_numpy(float))) if len(a) else 0.0
            same = bool(a.isna().eq(b.isna()).all()) and float(np.nan_to_num(diff)) == 0.0
            report["columns"][column] = {"max_abs_diff": float(np.nan_to_num(diff)), "same": same}
        else:
            same = bool((a.astype(str) == b.astype(str)).all())
            report["columns"][column] = {"same": same}
        report["equal"] = report["equal"] and report["columns"][column]["same"]
    return report


def reproduce():
    run_actives(DEFAULT_SEASONS, REPRO)
    result = {"default_seasons": list(DEFAULT_SEASONS)}
    for name in ("deadline_actives.parquet", "starter_qb_team_games.parquet"):
        result[name] = compare_frames(
            pd.read_parquet(REPRO / name), pd.read_parquet(FROZEN_U1 / name)
        )
    (OUT / "reproduce.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(
        json.dumps({k: v.get("equal", v) if isinstance(v, dict) else v for k, v in result.items()})
    )


def coverage(seasons):
    table = pd.read_parquet(OUT / "deadline_actives.parquet")
    table = table.loc[table["season"].isin(seasons)]
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    agreement = summary.get("status_agreement", {})
    games, tg, _order = load_with(seasons)
    injuries_raw, rosters_raw, snaps_raw = load_player_snapshot(
        player_snapshot_from_root(u1.PLAYER_SNAPSHOT)
    )
    rosters = canonicalize_rosters(rosters_raw)
    snaps = attach_snap_player_ids(canonicalize_snaps(snaps_raw), rosters)
    snaps["team"] = snaps["team"].astype(str)
    snap_tg = snaps.drop_duplicates(["game_id", "team"]).groupby("season").size()
    injuries = injuries_raw.loc[injuries_raw["game_type"].eq("REG")].copy()
    deadlines = tg.drop_duplicates(["season", "week", "team"])[
        ["season", "week", "team", "deadline_utc"]
    ]
    injuries["team"] = injuries["team"].astype(str)
    injuries = injuries.merge(deadlines, on=["season", "week", "team"], how="inner")
    stamp = pd.to_datetime(injuries["date_modified"], utc=True, errors="coerce")
    injuries["before_deadline"] = stamp <= injuries["deadline_utc"]
    manifest = json.loads((PARTICIPATION / "manifest.json").read_text(encoding="utf-8"))
    participation = {int(p["season"]): int(p["rows"]) for p in manifest["partitions"]}
    depth = pd.read_parquet(u1.DEPTH, columns=["season"]).groupby("season").size()
    sbr = pd.read_parquet(SBR, columns=["game_id", "open_home_spread"]).dropna()
    sbr_ids = set(sbr["game_id"].astype(str))
    rows = {}
    for season in seasons:
        g = games.loc[games["season"].eq(season)]
        part = table.loc[table["season"].eq(season)]
        team_games = part.drop_duplicates(["game_id", "team"])
        known_tg = team_games.loc[team_games["known_at_deadline"]]
        ina_tg = part.loc[part["status"].eq("INA")].drop_duplicates(["game_id", "team"])
        act = part["status"].eq("ACT").sum()
        known_rows = part.loc[part["known_at_deadline"] & part["prior_role"]]
        inj = injuries.loc[injuries["season"].eq(season)]
        stat = agreement.get(str(season), {})
        rows[int(season)] = {
            "reg_games": len(g),
            "games_deadline_after_inactives": int(g["deadline_after_inactives"].sum()),
            "sbr_proxy_opener_games": int(g["game_id"].astype(str).isin(sbr_ids).sum()),
            "team_games_on_roster": len(team_games),
            "team_games_known_at_deadline": len(known_tg),
            "team_games_with_gameday_ina_list": len(ina_tg),
            "act_per_team_game": round(float(act) / max(len(team_games), 1), 2),
            "ina_per_team_game": round(
                float(part["status"].eq("INA").sum()) / max(len(team_games), 1), 2
            ),
            "status_values_outside_gameday": int((~part["status"].isin(GAMEDAY_STATUS)).sum()),
            "ina_rows_with_snaps": stat.get("ina_with_snaps"),
            "act_rows_without_snaps": stat.get("act_without_snaps"),
            "known_prior_role_candidates": len(known_rows),
            "known_prior_role_marked_inactive": int(known_rows["active"].eq(False).sum()),
            "team_games_with_snap_counts": int(snap_tg.get(season, 0)),
            "participation_rows_for_one_score_share": participation.get(int(season), 0),
            "injury_final_reports": len(inj),
            "injury_reports_stamped_before_deadline": int(inj["before_deadline"].sum()),
            "depth_chart_rows": int(depth.get(season, 0)),
        }
    (OUT / "coverage.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(pd.DataFrame(rows).to_string())


def load_with(seasons):
    original = u1.SEASONS
    u1.SEASONS = tuple(seasons)
    try:
        return u1.load_games()
    finally:
        u1.SEASONS = original


def main():
    parser = argparse.ArgumentParser(
        description="G55-X1 S_ALL_v2 inputs on other seasons: U1 actives stage and coverage."
    )
    parser.add_argument("mode", choices=["actives", "reproduce", "coverage"])
    parser.add_argument("--seasons", default="2012-2019", help="seasons, e.g. 2012-2019")
    args = parser.parse_args()
    seasons = parse_seasons(args.seasons)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "actives":
        run_actives(seasons, OUT)
    elif args.mode == "reproduce":
        reproduce()
    else:
        coverage(seasons)


if __name__ == "__main__":
    main()
