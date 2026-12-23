from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from nfl_ats.cli_common import (
    _add_features_arg,
    _add_include_postseason_arg,
    _add_season_range_args,
    _data_root,
    _injury_first_seen_index,
    _load_features,
    _print_json,
    _repo_root_on_path,
    _season_range,
)
from nfl_ats.data import check_nflverse_contract, fetch_nflverse, team_stats_history_line
from nfl_ats.participation import fetch_participation_snapshot
from nfl_ats.pbp import fetch_pbp_snapshot
from nfl_ats.players import fetch_player_snapshot, fetch_player_value_snapshot
from nfl_ats.quarterbacks import fetch_depth_snapshot, fetch_historical_depth_snapshot
from nfl_ats.role_actions import fetch_role_actions_snapshot
from nfl_ats.snapshots import describe_snapshot


def _cmd_ingest_player_arrests(args: argparse.Namespace) -> None:

    _repo_root_on_path()
    from scripts.ingest_player_arrests import (
        DEFAULT_DELAY_SECONDS,
        PlayerArrestsIngestError,
        ingest,
        new_snapshot_dir,
    )

    delay = args.delay_seconds if args.delay_seconds is not None else DEFAULT_DELAY_SECONDS
    if args.max_pages is not None and args.max_pages < 1:
        raise ValueError("--max-pages must be >= 1")
    if delay < 0:
        raise ValueError("--delay-seconds must be >= 0")
    snapshot_root = _data_root() / "raw" / "player_arrests"
    existing = {path.name for path in snapshot_root.iterdir()} if snapshot_root.is_dir() else set()
    snapshot_dir = new_snapshot_dir(snapshot_root, args.snapshot)
    try:
        manifest = ingest(
            snapshot_dir,
            max_pages=args.max_pages,
            delay_seconds=delay,
        )
    except PlayerArrestsIngestError as error:
        _reuse_fresh_arrest_snapshot(snapshot_dir, existing, error)
        return
    _print_json(manifest)


def _reuse_fresh_arrest_snapshot(snapshot_dir: Path, existing: set[str], error: Exception) -> None:
    import pandas as pd

    from nfl_ats.data import DataContractError
    from nfl_ats.four_overlay_composition import arrest_member_held
    from nfl_ats.player_arrests_back_side_overlay import (
        MAX_SNAPSHOT_AGE,
        load_latest_complete_arrest_snapshot,
    )

    own_failed_attempt = (
        snapshot_dir.name not in existing
        and snapshot_dir.is_dir()
        and not (snapshot_dir / "manifest.json").exists()
    )
    if own_failed_attempt and any((snapshot_dir / "pages").glob("page-*.json")):
        failed_root = snapshot_dir.parent.with_name("player_arrests_failed")
        failed_root.mkdir(parents=True, exist_ok=True)
        shutil.move(str(snapshot_dir), str(failed_root / snapshot_dir.name))
    elif own_failed_attempt:
        shutil.rmtree(snapshot_dir)
    if arrest_member_held():
        _print_json(
            {
                "status": "source_refused_member_owner_held",
                "source_error": str(error),
            }
        )
        return
    try:
        reused = load_latest_complete_arrest_snapshot(_data_root())
    except (FileNotFoundError, DataContractError) as gate_error:
        raise ValueError(f"{error}; no fallback: {gate_error}") from error
    _print_json(
        {
            "status": "source_refused_reused_complete_snapshot",
            "source_error": str(error),
            "snapshot_id": reused.snapshot_id,
            "age_hours": round(float(reused.age_hours), 1),
            "gate_hours": float(MAX_SNAPSHOT_AGE / pd.Timedelta(hours=1)),
        }
    )


def _cmd_ingest(args: argparse.Namespace) -> None:
    seasons = _season_range(args.start_season, args.end_season)
    stats_end_season = args.stats_end_season or args.end_season
    if stats_end_season < args.start_season or stats_end_season > args.end_season:
        raise ValueError("stats-end-season must be within the requested schedule seasons")
    team_stat_seasons = list(range(args.start_season, stats_end_season + 1))
    snapshot = fetch_nflverse(
        seasons,
        _data_root() / "raw",
        team_stat_seasons=team_stat_seasons,
        team_stats_history_from=args.team_stats_history_from,
        adopt_upstream_team_stats_history=args.adopt_upstream_team_stats_history,
    )
    description = describe_snapshot(snapshot)
    history = description["manifest"].get("team_stats_history")
    line = team_stats_history_line(history) if isinstance(history, dict) else None
    if line is not None:
        print(line, file=sys.stderr)
    _print_json(description)


def _cmd_smoke_source(args: argparse.Namespace) -> None:
    _print_json(check_nflverse_contract(args.schedule_season, args.stats_season))


def _cmd_pbp_ingest(args: argparse.Namespace) -> None:
    snapshot = fetch_pbp_snapshot(
        _season_range(args.start_season, args.end_season),
        _data_root() / "pbp" / "raw",
        include_postseason=args.include_postseason,
        reuse_history=args.reuse_history,
    )
    manifest = json.loads(snapshot.manifest_path.read_text(encoding="utf-8"))
    _print_json(
        {
            "snapshot_id": snapshot.snapshot_id,
            "directory": str(snapshot.root),
            "seasons": list(snapshot.seasons),
            "rows": manifest["rows"],
            "include_postseason": manifest["include_postseason"],
            "filter_version": manifest["filter_version"],
        }
    )


def _cmd_depth_ingest(args: argparse.Namespace) -> None:
    snapshot = fetch_depth_snapshot(
        _season_range(args.start_season, args.end_season),
        _data_root() / "quarterbacks" / "depth" / "raw",
    )
    manifest = json.loads(snapshot.manifest_path.read_text(encoding="utf-8"))
    _print_json(
        {
            "snapshot_id": snapshot.snapshot_id,
            "directory": str(snapshot.root),
            "rows": manifest["rows"],
            "teams": manifest["teams"],
            "first_observation": manifest["first_observation"],
            "last_observation": manifest["last_observation"],
            "contract_version": manifest["contract_version"],
        }
    )


def _cmd_depth_history_ingest(args: argparse.Namespace) -> None:
    snapshot = fetch_historical_depth_snapshot(
        _season_range(args.start_season, args.end_season),
        _load_features(args.features),
        _data_root() / "quarterbacks" / "depth" / "historical",
        games_source=args.features,
    )
    manifest = json.loads(snapshot.manifest_path.read_text(encoding="utf-8"))
    _print_json(
        {
            "snapshot_id": snapshot.snapshot_id,
            "directory": str(snapshot.root),
            "rows": manifest["rows"],
            "teams": manifest["teams"],
            "first_effective": manifest["first_effective"],
            "last_effective": manifest["last_effective"],
            "contract_version": manifest["contract_version"],
            "coverage_by_season": manifest["coverage_by_season"],
        }
    )


def _cmd_player_ingest(args: argparse.Namespace) -> None:
    ranges = {
        "injury": (args.injury_start_season, args.injury_end_season),
        "roster": (args.roster_start_season, args.roster_end_season),
        "snap": (args.snap_start_season, args.snap_end_season),
    }
    for label, (start, end) in ranges.items():
        if end < start:
            raise ValueError(f"{label}-end-season cannot be earlier than {label}-start-season")
    injury_seasons = list(range(args.injury_start_season, args.injury_end_season + 1))
    first_seen = (
        _injury_first_seen_index(injury_seasons)
        if args.timestamp_fallback == "week_proxy"
        else None
    )
    snapshot = fetch_player_snapshot(
        injury_seasons,
        list(range(args.roster_start_season, args.roster_end_season + 1)),
        list(range(args.snap_start_season, args.snap_end_season + 1)),
        _data_root() / "players" / "raw",
        include_postseason=args.include_postseason,
        injury_timestamp_fallback=args.timestamp_fallback,
        injury_first_seen=first_seen,
    )
    manifest = json.loads(snapshot.manifest_path.read_text(encoding="utf-8"))
    _print_json(
        {
            "snapshot_id": snapshot.snapshot_id,
            "directory": str(snapshot.root),
            "contract_version": manifest["contract_version"],
            "include_postseason": manifest["include_postseason"],
            "files": manifest["files"],
            "availability_contract": manifest["availability_contract"],
            "injury_timestamp_fallback": manifest["injury_timestamp_fallback"],
            "injury_proxy_hours_before_kickoff": manifest["injury_proxy_hours_before_kickoff"],
            "n_proxy_rows_per_season": manifest["n_proxy_rows_per_season"],
            "n_first_seen_rows_per_season": manifest["n_first_seen_rows_per_season"],
        }
    )


def _cmd_player_value_ingest(args: argparse.Namespace) -> None:
    snapshot = fetch_player_value_snapshot(
        _season_range(args.start_season, args.end_season),
        _data_root() / "players" / "values" / "raw",
        include_postseason=args.include_postseason,
    )
    manifest = json.loads(snapshot.manifest_path.read_text(encoding="utf-8"))
    _print_json(
        {
            "snapshot_id": snapshot.snapshot_id,
            "directory": str(snapshot.root),
            "contract_version": manifest["contract_version"],
            "include_postseason": manifest["include_postseason"],
            "file": manifest["file"],
            "availability_contract": manifest["availability_contract"],
        }
    )


def _cmd_role_actions_fetch(args: argparse.Namespace) -> None:
    snapshot = fetch_role_actions_snapshot(
        _data_root() / "players" / "role_actions" / "raw",
        args.seasons,
        include_postseason=args.include_postseason,
    )
    manifest = json.loads(snapshot.manifest_path.read_text(encoding="utf-8"))
    _print_json(
        {
            "snapshot_id": snapshot.snapshot_id,
            "directory": str(snapshot.root),
            "seasons": manifest["seasons"],
            "include_postseason": manifest["include_postseason"],
            "rows": manifest["rows"],
            "sha256": manifest["sha256"],
            "source": manifest["source"],
        }
    )


def _cmd_participation_ingest(args: argparse.Namespace) -> None:
    snapshot = fetch_participation_snapshot(
        _season_range(args.start_season, args.end_season),
        _data_root() / "players" / "participation" / "raw",
    )
    manifest = json.loads(snapshot.manifest_path.read_text(encoding="utf-8"))
    _print_json(
        {
            "snapshot_id": snapshot.snapshot_id,
            "directory": str(snapshot.root),
            "contract_version": manifest["contract_version"],
            "seasons": manifest["seasons"],
            "rows": manifest["rows"],
            "partitions": manifest["partitions"],
            "availability_contract": manifest["availability_contract"],
        }
    )


def register_player_arrests(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
    current_year: int,
) -> None:

    arrests_ingest = subparsers.add_parser(
        "ingest-player-arrests",
        help="build a fresh, complete point-in-time player-arrests snapshot",
    )
    arrests_ingest.add_argument("--snapshot", type=str, default=None)
    arrests_ingest.add_argument("--max-pages", type=int, default=None)
    arrests_ingest.add_argument("--delay-seconds", type=float, default=None)
    arrests_ingest.set_defaults(handler=_cmd_ingest_player_arrests)


def register(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
    current_year: int,
) -> None:

    ingest = subparsers.add_parser("ingest", help="download an immutable nflverse snapshot")
    _add_season_range_args(ingest, 2009, current_year)
    ingest.add_argument(
        "--stats-end-season",
        type=int,
        help="last team-stat season; use the prior year before current-season stats exist",
    )
    ingest.add_argument(
        "--team-stats-history-from",
        metavar="SNAPSHOT_ID",
        default=None,
        help=(
            "raw snapshot whose completed-season team stats are carried into the new snapshot; "
            "defaults to the latest raw snapshot"
        ),
    )
    ingest.add_argument(
        "--adopt-upstream-team-stats-history",
        action="store_true",
        help=(
            "take completed-season team stats from the download instead of carrying them, "
            "for a deliberate offseason migration"
        ),
    )
    ingest.set_defaults(handler=_cmd_ingest)

    smoke = subparsers.add_parser(
        "smoke-source", help="check current nflverse source availability and schemas"
    )
    smoke.add_argument("--schedule-season", type=int, default=current_year)
    smoke.add_argument("--stats-season", type=int, default=current_year - 1)
    smoke.set_defaults(handler=_cmd_smoke_source)

    pbp_ingest = subparsers.add_parser(
        "pbp-ingest", help="download a versioned, season-partitioned nflverse PBP snapshot"
    )
    _add_season_range_args(pbp_ingest, 2009, current_year - 1)
    _add_include_postseason_arg(pbp_ingest)
    pbp_ingest.add_argument(
        "--reuse-history",
        action="store_true",
        help="reuse verified historical partitions and download only the end season",
    )
    pbp_ingest.set_defaults(handler=_cmd_pbp_ingest)

    depth_ingest = subparsers.add_parser(
        "depth-ingest", help="archive timestamped nflverse quarterback depth charts"
    )
    _add_season_range_args(depth_ingest, current_year - 1, current_year - 1)
    depth_ingest.set_defaults(handler=_cmd_depth_ingest)

    depth_history_ingest = subparsers.add_parser(
        "depth-history-ingest",
        help="archive legacy weekly depth identities with conservative effective times",
    )
    _add_season_range_args(depth_history_ingest, 2009, 2024)
    _add_features_arg(depth_history_ingest)
    depth_history_ingest.set_defaults(handler=_cmd_depth_history_ingest)

    player_ingest = subparsers.add_parser(
        "player-ingest",
        help="archive injuries, earlier-week rosters, and lagged player snaps",
    )
    player_ingest.add_argument("--injury-start-season", type=int, default=2009)
    player_ingest.add_argument("--injury-end-season", type=int, default=2024)
    player_ingest.add_argument("--roster-start-season", type=int, default=2009)
    player_ingest.add_argument("--roster-end-season", type=int, default=current_year - 1)
    player_ingest.add_argument("--snap-start-season", type=int, default=2013)
    player_ingest.add_argument("--snap-end-season", type=int, default=current_year - 1)
    _add_include_postseason_arg(player_ingest)
    player_ingest.add_argument(
        "--timestamp-fallback",
        choices=("drop", "week_proxy"),
        default="drop",
        help=(
            "How to resolve an injury revision with no usable date_modified. "
            "'drop' (default) discards it, unchanged from before ENG-39. "
            "'week_proxy' substitutes a leakage-safe proxy derived from that "
            "team's own kickoff -- see docs/injury_timestamp_fallback.md."
        ),
    )
    player_ingest.set_defaults(handler=_cmd_player_ingest)

    player_value_ingest = subparsers.add_parser(
        "player-value-ingest",
        help="archive weekly nflverse player production for lagged value estimates",
    )
    _add_season_range_args(player_value_ingest, 2009, current_year - 1)
    _add_include_postseason_arg(player_value_ingest)
    player_value_ingest.set_defaults(handler=_cmd_player_value_ingest)

    participation_ingest = subparsers.add_parser(
        "participation-ingest",
        help="archive season-partitioned nflverse player participation",
    )
    _add_season_range_args(participation_ingest, 2016, current_year - 1)
    participation_ingest.set_defaults(handler=_cmd_participation_ingest)

    role_actions_fetch = subparsers.add_parser(
        "role-actions-fetch",
        help="archive nflverse weekly player action counts for the XLG-04 replication",
    )
    role_actions_fetch.add_argument(
        "--seasons", type=int, nargs="+", default=list(range(2013, 2026))
    )
    _add_include_postseason_arg(role_actions_fetch)
    role_actions_fetch.set_defaults(handler=_cmd_role_actions_fetch)
