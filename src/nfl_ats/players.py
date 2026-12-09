from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nfl_ats.availability import (
    availability_rate_lookup,
    canonicalize_availability_rates,
    learned_unavailability,
    resolve_unavailability,
)
from nfl_ats.constants import (
    PLAYER_ALL_STATE_METRICS,
    PLAYER_INJURY_STATE_METRICS,
    PLAYER_PARTICIPATION_STATE_METRICS,
    PLAYER_VALUE_STATE_METRICS,
    ROSTER_RETURNING_SNAP_STATE_METRICS,
    TEAM_ABBREVIATION_ALIASES,
)
from nfl_ats.data import DataContractError, require_columns
from nfl_ats.io import atomic_json, atomic_parquet, run_id
from nfl_ats.nfl_week import week_cycle_sunday
from nfl_ats.nflverse_current_season import load_season_frame
from nfl_ats.participation import canonicalize_participation_ratings
from nfl_ats.pbp import PBP_SNAPSHOT_COLUMNS, season_scope_mask
from nfl_ats.quarterbacks import build_qb_game_metrics, build_qb_states

PLAYER_DATA_VERSION = "v1"
PLAYER_FEATURE_VERSION = "v2"
PLAYER_PARTICIPATION_FEATURE_VERSION = "v3-participation-v1"
PLAYER_AVAILABILITY_FEATURE_VERSION = "v3-availability-v1"
PLAYER_VALUE_DATA_VERSION = "v1"

INJURY_REQUIRED_COLUMNS = (
    "season",
    "game_type",
    "team",
    "week",
    "gsis_id",
    "position",
    "report_status",
    "practice_status",
    "date_modified",
)
INJURY_PROXY_HOURS_BEFORE_KICKOFF = 24
INJURY_FIRST_SEEN_KEY = (
    "season",
    "week",
    "team",
    "gsis_id",
    "report_status",
    "practice_status",
)
INJURY_FIRST_SEEN_COLUMN = "first_seen_at"
_EASTERN = ZoneInfo("America/New_York")
ROSTER_REQUIRED_COLUMNS = (
    "season",
    "team",
    "position",
    "status",
    "full_name",
    "gsis_id",
    "pfr_id",
    "years_exp",
    "week",
    "game_type",
)
SNAP_REQUIRED_COLUMNS = (
    "game_id",
    "season",
    "game_type",
    "week",
    "player",
    "pfr_player_id",
    "position",
    "team",
    "offense_snaps",
    "offense_pct",
    "defense_snaps",
    "defense_pct",
    "st_snaps",
    "st_pct",
)
PLAYER_STATS_REQUIRED_COLUMNS = (
    "player_id",
    "season",
    "week",
    "season_type",
    "game_id",
    "team",
    "position",
    "rushing_epa",
    "receiving_epa",
    "def_tackles_for_loss",
    "def_fumbles_forced",
    "def_sacks",
    "def_qb_hits",
    "def_interceptions",
    "def_pass_defended",
)

PLAYER_IDENTITY_GLOB = "*/players.parquet"
PLAYER_IDENTITY_COLUMNS = ("pfr_id", "gsis_id")
_IDENTITY_CROSSWALK_CACHE: dict[tuple[str, int, int], dict[str, str]] = {}

_ACTIVE_ROSTER_STATUSES = frozenset(("ACT", "INA"))
_OFFENSIVE_LINE = frozenset(("C", "G", "OG", "OL", "OT", "T"))
_SKILL = frozenset(("FB", "HB", "QB", "RB", "TE", "WR"))
_FRONT = frozenset(("DE", "DL", "DT", "EDGE", "ILB", "LB", "NT", "OLB"))
_SECONDARY = frozenset(("CB", "DB", "FS", "S", "SAF", "SS"))
_REPLACEMENT_QB_EPA = -0.123
_REPORT_STATUS_OUT = "out"

_DEFENSE_DISRUPTION_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("def_tackles_for_loss", 0.5),
    ("def_fumbles_forced", 2.0),
    ("def_sacks", 1.5),
    ("def_qb_hits", 0.25),
    ("def_interceptions", 4.0),
    ("def_pass_defended", 0.5),
)


@dataclass(frozen=True)
class PlayerSnapshot:
    snapshot_id: str
    root: Path
    injury_seasons: tuple[int, ...]
    roster_seasons: tuple[int, ...]
    snap_seasons: tuple[int, ...]

    @property
    def injuries_path(self) -> Path:
        return self.root / "injuries.parquet"

    @property
    def rosters_path(self) -> Path:
        return self.root / "weekly_rosters.parquet"

    @property
    def snaps_path(self) -> Path:
        return self.root / "snap_counts.parquet"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"


@dataclass(frozen=True)
class PlayerValueSnapshot:
    snapshot_id: str
    root: Path
    seasons: tuple[int, ...]

    @property
    def stats_path(self) -> Path:
        return self.root / "player_stats.parquet"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"


@dataclass(frozen=True)
class _PlayerLineup:
    shares: dict[str, dict[str, float]]
    roles: tuple[tuple[str | None, float, float, float, str], ...]


def _to_pandas(frame: Any) -> pd.DataFrame:
    if isinstance(frame, pd.DataFrame):
        return frame.copy()
    if hasattr(frame, "to_pandas"):
        converted = frame.to_pandas()
        if isinstance(converted, pd.DataFrame):
            return converted
    raise TypeError(f"Unsupported dataframe type: {type(frame)!r}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _valid_seasons(seasons: list[int], label: str) -> None:
    if not seasons or seasons != sorted(set(seasons)):
        raise ValueError(f"{label} seasons must be non-empty, unique, and sorted")


def _injury_week_tuesday_floor_utc(kickoff_utc: pd.Timestamp) -> pd.Timestamp:

    kickoff_eastern = kickoff_utc.tz_convert(_EASTERN)
    sunday = week_cycle_sunday(kickoff_eastern.date())
    tuesday = sunday - timedelta(days=5)
    tuesday_midnight = datetime.combine(tuesday, time(0), tzinfo=_EASTERN)
    return pd.Timestamp(tuesday_midnight).tz_convert("UTC")


def _injury_proxy_times(schedule: pd.DataFrame) -> pd.DataFrame:

    required = {"season", "week", "home_team", "away_team", "kickoff"}
    missing = sorted(required.difference(schedule.columns))
    if missing:
        raise DataContractError(f"Injury proxy schedule is missing columns: {', '.join(missing)}")
    frame = schedule.loc[:, ["season", "week", "home_team", "away_team", "kickoff"]].copy()
    frame["season"] = pd.to_numeric(frame["season"], errors="coerce")
    frame["week"] = pd.to_numeric(frame["week"], errors="coerce")
    frame["kickoff"] = pd.to_datetime(frame["kickoff"], errors="coerce", utc=True)
    frame = frame.loc[
        frame["season"].notna() & frame["week"].notna() & frame["kickoff"].notna()
    ].copy()
    frame["season"] = frame["season"].astype(int)
    frame["week"] = frame["week"].astype(int)
    long = pd.concat(
        [
            frame.rename(columns={"home_team": "team"})[["season", "week", "team", "kickoff"]],
            frame.rename(columns={"away_team": "team"})[["season", "week", "team", "kickoff"]],
        ],
        ignore_index=True,
    )
    long = long.loc[long["team"].notna()].copy()
    long["team"] = long["team"].replace(TEAM_ABBREVIATION_ALIASES).astype("string")
    long = long.drop_duplicates(["season", "week", "team"]).reset_index(drop=True)
    proxy_at: list[pd.Timestamp] = []
    for kickoff in long["kickoff"]:
        kickoff_ts = pd.Timestamp(kickoff)
        floor_utc = _injury_week_tuesday_floor_utc(kickoff_ts)
        candidate = kickoff_ts - pd.Timedelta(hours=INJURY_PROXY_HOURS_BEFORE_KICKOFF)
        candidate = max(candidate, floor_utc)
        candidate = min(candidate, kickoff_ts - pd.Timedelta(minutes=1))
        proxy_at.append(candidate)
    long["injury_proxy_at"] = proxy_at
    return long[["season", "week", "team", "injury_proxy_at", "kickoff"]]


def _injury_first_seen_keys(frame: pd.DataFrame) -> pd.DataFrame:

    keyed = frame.loc[:, list(INJURY_FIRST_SEEN_KEY)].copy()
    keyed["season"] = pd.to_numeric(keyed["season"], errors="coerce").astype("Int64")
    keyed["week"] = pd.to_numeric(keyed["week"], errors="coerce").astype("Int64")
    keyed["team"] = keyed["team"].replace(TEAM_ABBREVIATION_ALIASES).astype("string")
    keyed["gsis_id"] = keyed["gsis_id"].astype("string")
    for column in ("report_status", "practice_status"):
        keyed[column] = (
            keyed[column].astype("string").fillna("").str.strip().str.upper().astype("string")
        )
    return keyed


def _capture_instant(directory: Path) -> pd.Timestamp | None:

    candidates: list[Any] = []
    manifest_path = directory / "manifest.json"
    if manifest_path.is_file():
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = {}
        candidates = [
            payload.get(key)
            for key in ("fetched_utc", "created_at_utc", "captured_at_utc", "captured_at")
        ]
    stamped = pd.to_datetime(directory.name, format="%Y%m%dT%H%M%SZ", errors="coerce", utc=True)
    candidates.append(None if pd.isna(stamped) else stamped)
    for candidate in candidates:
        if candidate is None:
            continue
        instant = pd.to_datetime(candidate, errors="coerce", utc=True)
        if not pd.isna(instant):
            return pd.Timestamp(instant)
    return None


def injury_first_seen_index(
    roots: Sequence[Path], *, seasons: Sequence[int] | None = None
) -> pd.DataFrame:

    wanted = None if seasons is None else {int(season) for season in seasons}
    columns = [*INJURY_FIRST_SEEN_KEY, "date_modified"]
    compact = pd.DataFrame(columns=[*INJURY_FIRST_SEEN_KEY, INJURY_FIRST_SEEN_COLUMN])
    for root in roots:
        directory_root = Path(root)
        if not directory_root.is_dir():
            continue
        for directory in sorted(entry for entry in directory_root.iterdir() if entry.is_dir()):
            parquet = directory / "injuries.parquet"
            if not parquet.is_file():
                continue
            captured_at = _capture_instant(directory)
            if captured_at is None:
                continue
            try:
                rows = pd.read_parquet(parquet, columns=columns)
            except (OSError, ValueError, KeyError, IndexError):
                try:
                    rows = pd.read_parquet(parquet)
                except (OSError, ValueError):
                    continue
                if not set(INJURY_FIRST_SEEN_KEY).issubset(rows.columns):
                    continue
                if "date_modified" not in rows.columns:
                    rows["date_modified"] = pd.Series(
                        pd.NaT, index=rows.index, dtype="datetime64[ns, UTC]"
                    )
                rows = rows.loc[:, columns]
            undated = pd.to_datetime(rows["date_modified"], errors="coerce", utc=True).isna()
            rows = rows.loc[undated]
            if wanted is not None:
                rows = rows.loc[pd.to_numeric(rows["season"], errors="coerce").isin(wanted)]
            if rows.empty:
                continue
            keyed = _injury_first_seen_keys(rows)
            keyed[INJURY_FIRST_SEEN_COLUMN] = captured_at
            keyed = keyed.drop_duplicates(list(INJURY_FIRST_SEEN_KEY))
            compact = (
                pd.concat([compact, keyed], ignore_index=True)
                .groupby(list(INJURY_FIRST_SEEN_KEY), dropna=False, as_index=False)
                .agg({INJURY_FIRST_SEEN_COLUMN: "min"})
            )
    if compact.empty:
        return compact
    return (
        compact.groupby(list(INJURY_FIRST_SEEN_KEY), dropna=False, as_index=False)
        .agg({INJURY_FIRST_SEEN_COLUMN: "min"})
        .reset_index(drop=True)
    )


def _injury_first_seen_at(frame: pd.DataFrame, first_seen: pd.DataFrame | None) -> pd.Series:

    empty = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
    if first_seen is None or first_seen.empty:
        return empty
    if INJURY_FIRST_SEEN_COLUMN not in first_seen.columns:
        raise DataContractError(
            f"Injury first-seen index is missing columns: {INJURY_FIRST_SEEN_COLUMN}"
        )
    missing = sorted(set(INJURY_FIRST_SEEN_KEY).difference(first_seen.columns))
    if missing:
        raise DataContractError(f"Injury first-seen index is missing columns: {', '.join(missing)}")
    index = _injury_first_seen_keys(first_seen)
    index[INJURY_FIRST_SEEN_COLUMN] = pd.to_datetime(
        first_seen[INJURY_FIRST_SEEN_COLUMN].to_numpy(), errors="coerce", utc=True
    )
    index = index.loc[index[INJURY_FIRST_SEEN_COLUMN].notna()]
    if index.empty:
        return empty
    index = index.groupby(list(INJURY_FIRST_SEEN_KEY), dropna=False, as_index=False).agg(
        {INJURY_FIRST_SEEN_COLUMN: "min"}
    )
    keyed = _injury_first_seen_keys(frame)
    keyed["_first_seen_row"] = np.arange(len(keyed))
    merged = keyed.merge(
        index, on=list(INJURY_FIRST_SEEN_KEY), how="left", validate="many_to_one"
    ).sort_values("_first_seen_row")
    return pd.Series(
        pd.to_datetime(merged[INJURY_FIRST_SEEN_COLUMN].to_numpy(), utc=True), index=frame.index
    )


def _injury_kickoff_at(frame: pd.DataFrame, schedule: pd.DataFrame | None) -> pd.Series:

    empty = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
    if schedule is None:
        return empty
    lookup = _injury_proxy_times(schedule)[["season", "week", "team", "kickoff"]]
    keyed = frame.loc[:, ["season", "week", "team"]].copy()
    keyed["season"] = pd.to_numeric(keyed["season"], errors="coerce")
    keyed["week"] = pd.to_numeric(keyed["week"], errors="coerce")
    keyed["team"] = keyed["team"].replace(TEAM_ABBREVIATION_ALIASES).astype("string")
    keyed["_kickoff_row"] = np.arange(len(keyed))
    merged = keyed.merge(
        lookup, on=["season", "week", "team"], how="left", validate="many_to_one"
    ).sort_values("_kickoff_row")
    return pd.Series(pd.to_datetime(merged["kickoff"].to_numpy(), utc=True), index=frame.index)


def canonicalize_injuries(
    frame: pd.DataFrame,
    *,
    include_postseason: bool = False,
    timestamp_fallback: Literal["drop", "week_proxy"] = "drop",
    schedule: pd.DataFrame | None = None,
    first_seen: pd.DataFrame | None = None,
) -> pd.DataFrame:

    if timestamp_fallback not in ("drop", "week_proxy"):
        raise ValueError("timestamp_fallback must be 'drop' or 'week_proxy'")

    already_has_basis = (
        "effective_observed_at" in frame.columns and "observed_at_basis" in frame.columns
    )
    if not already_has_basis and timestamp_fallback == "week_proxy" and schedule is None:
        raise ValueError("timestamp_fallback='week_proxy' requires a schedule frame")

    if already_has_basis:
        required = (*INJURY_REQUIRED_COLUMNS, "effective_observed_at", "observed_at_basis")
        require_columns(frame, required, "injuries")
        result = frame.loc[:, list(required)].copy()
        result = result.loc[
            season_scope_mask(
                result["game_type"],
                include_postseason=include_postseason,
                dataset="injuries",
                column="game_type",
            )
        ].copy()
        result["season"] = pd.to_numeric(result["season"], errors="coerce")
        result["week"] = pd.to_numeric(result["week"], errors="coerce")
        result["date_modified"] = pd.to_datetime(result["date_modified"], errors="coerce", utc=True)
        result["effective_observed_at"] = pd.to_datetime(
            result["effective_observed_at"], errors="coerce", utc=True
        )
        real_revision = result["date_modified"].notna()
        result.loc[real_revision, "effective_observed_at"] = result.loc[
            real_revision, "date_modified"
        ]
        result.loc[real_revision, "observed_at_basis"] = "date_modified"
        captured_at = _injury_first_seen_at(result, first_seen)
        if schedule is None:
            evidenced = (
                ~real_revision
                & captured_at.notna()
                & (
                    result["effective_observed_at"].isna()
                    | captured_at.lt(result["effective_observed_at"])
                )
            )
        else:
            kickoff_at = _injury_kickoff_at(result, schedule)
            evidenced = (
                ~real_revision
                & captured_at.notna()
                & kickoff_at.notna()
                & captured_at.lt(kickoff_at)
            )
        result.loc[evidenced, "effective_observed_at"] = captured_at.loc[evidenced]
        result.loc[evidenced, "observed_at_basis"] = "first_seen_capture"
        result["observed_at_is_proxy"] = result["observed_at_basis"].eq("week_proxy")
        result["team"] = result["team"].replace(TEAM_ABBREVIATION_ALIASES).astype("string")
        result["gsis_id"] = result["gsis_id"].astype("string")
        result["position"] = result["position"].astype("string").str.upper()
        result = result.loc[
            result["season"].notna()
            & result["week"].notna()
            & result["team"].notna()
            & result["gsis_id"].notna()
            & result["effective_observed_at"].notna()
        ].copy()
        result["season"] = result["season"].astype(int)
        result["week"] = result["week"].astype(int)
        result = result.drop_duplicates().sort_values(
            ["season", "week", "team", "gsis_id", "effective_observed_at"]
        )
        result = result.reset_index(drop=True)
        result.attrs["injury_timestamp_basis_provenance"] = {
            "source": "snapshot",
            "requested_timestamp_fallback": timestamp_fallback,
        }
        return result

    working = frame
    if timestamp_fallback == "week_proxy" and "date_modified" not in frame.columns:
        working = frame.copy()
        working["date_modified"] = pd.NaT

    require_columns(working, INJURY_REQUIRED_COLUMNS, "injuries")
    result = working.loc[:, list(INJURY_REQUIRED_COLUMNS)].copy()
    result = result.loc[
        season_scope_mask(
            result["game_type"],
            include_postseason=include_postseason,
            dataset="injuries",
            column="game_type",
        )
    ].copy()
    result["season"] = pd.to_numeric(result["season"], errors="coerce")
    result["week"] = pd.to_numeric(result["week"], errors="coerce")
    result["date_modified"] = pd.to_datetime(result["date_modified"], errors="coerce", utc=True)
    result["team"] = result["team"].replace(TEAM_ABBREVIATION_ALIASES).astype("string")
    result["gsis_id"] = result["gsis_id"].astype("string")
    result["position"] = result["position"].astype("string").str.upper()

    if timestamp_fallback == "drop":
        result = result.loc[
            result["season"].notna()
            & result["week"].notna()
            & result["team"].notna()
            & result["gsis_id"].notna()
            & result["date_modified"].notna()
        ].copy()
        result["season"] = result["season"].astype(int)
        result["week"] = result["week"].astype(int)
        result = result.drop_duplicates().sort_values(
            ["season", "week", "team", "gsis_id", "date_modified"]
        )
        return result.reset_index(drop=True)

    assert schedule is not None
    result = result.loc[
        result["season"].notna()
        & result["week"].notna()
        & result["team"].notna()
        & result["gsis_id"].notna()
    ].copy()
    result["season"] = result["season"].astype(int)
    result["week"] = result["week"].astype(int)
    proxy_lookup = _injury_proxy_times(schedule)
    result = result.merge(proxy_lookup, on=["season", "week", "team"], how="left")
    result[INJURY_FIRST_SEEN_COLUMN] = _injury_first_seen_at(result, first_seen)
    evidenced = (
        result[INJURY_FIRST_SEEN_COLUMN].notna()
        & result["kickoff"].notna()
        & result[INJURY_FIRST_SEEN_COLUMN].lt(result["kickoff"])
    )
    visible_at = result["injury_proxy_at"].where(~evidenced, result[INJURY_FIRST_SEEN_COLUMN])
    result["effective_observed_at"] = result["date_modified"].where(
        result["date_modified"].notna(), visible_at
    )
    result["observed_at_basis"] = np.where(
        result["date_modified"].notna(),
        "date_modified",
        np.where(evidenced, "first_seen_capture", "week_proxy"),
    )
    result["observed_at_is_proxy"] = result["observed_at_basis"].eq("week_proxy")
    result = result.loc[result["effective_observed_at"].notna()].copy()
    result = result.drop(columns=["injury_proxy_at", "kickoff", INJURY_FIRST_SEEN_COLUMN])
    result = result.drop_duplicates().sort_values(
        ["season", "week", "team", "gsis_id", "effective_observed_at"]
    )
    return result.reset_index(drop=True)


def canonicalize_rosters(frame: pd.DataFrame, *, include_postseason: bool = False) -> pd.DataFrame:

    require_columns(frame, ROSTER_REQUIRED_COLUMNS, "weekly_rosters")
    result = frame.loc[:, list(ROSTER_REQUIRED_COLUMNS)].copy()
    result = result.loc[
        season_scope_mask(
            result["game_type"],
            include_postseason=include_postseason,
            dataset="weekly_rosters",
            column="game_type",
        )
    ].copy()
    result["season"] = pd.to_numeric(result["season"], errors="coerce")
    result["week"] = pd.to_numeric(result["week"], errors="coerce")
    result["years_exp"] = pd.to_numeric(result["years_exp"], errors="coerce")
    result["team"] = result["team"].replace(TEAM_ABBREVIATION_ALIASES).astype("string")
    for column in ("position", "status"):
        result[column] = result[column].astype("string").str.upper()
    for column in ("gsis_id", "pfr_id"):
        result[column] = result[column].astype("string")
    result = result.loc[
        result["season"].notna()
        & result["week"].notna()
        & result["team"].notna()
        & result["gsis_id"].notna()
    ].copy()
    result["season"] = result["season"].astype(int)
    result["week"] = result["week"].astype(int)
    result = result.drop_duplicates().sort_values(["season", "week", "team", "gsis_id", "status"])
    return result.drop_duplicates(["season", "week", "team", "gsis_id"], keep="first").reset_index(
        drop=True
    )


def canonicalize_snaps(frame: pd.DataFrame, *, include_postseason: bool = False) -> pd.DataFrame:

    require_columns(frame, SNAP_REQUIRED_COLUMNS, "snap_counts")
    result = frame.loc[:, list(SNAP_REQUIRED_COLUMNS)].copy()
    result = result.loc[
        season_scope_mask(
            result["game_type"],
            include_postseason=include_postseason,
            dataset="snap_counts",
            column="game_type",
        )
    ].copy()
    for column in ("season", "week", *SNAP_REQUIRED_COLUMNS[8:]):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result["team"] = result["team"].replace(TEAM_ABBREVIATION_ALIASES).astype("string")
    result["pfr_player_id"] = result["pfr_player_id"].astype("string")
    result["position"] = result["position"].astype("string").str.upper()
    result = result.loc[
        result["game_id"].notna()
        & result["season"].notna()
        & result["week"].notna()
        & result["team"].notna()
        & result["pfr_player_id"].notna()
    ].copy()
    result["season"] = result["season"].astype(int)
    result["week"] = result["week"].astype(int)
    for column in ("offense_pct", "defense_pct", "st_pct"):
        values = result[column].where(result[column].le(1.5), result[column] / 100.0)
        result[column] = values.clip(lower=0.0, upper=1.0)
    result = result.drop_duplicates().sort_values(
        ["season", "week", "game_id", "team", "pfr_player_id"]
    )
    duplicated = result.duplicated(["game_id", "team", "pfr_player_id"])
    if duplicated.any():
        raise DataContractError("snap_counts contains duplicate game/team/player rows")
    return result.reset_index(drop=True)


def canonicalize_player_stats(
    frame: pd.DataFrame, *, include_postseason: bool = False
) -> pd.DataFrame:

    require_columns(frame, PLAYER_STATS_REQUIRED_COLUMNS, "player_stats")
    result = frame.loc[:, list(PLAYER_STATS_REQUIRED_COLUMNS)].copy()
    result = result.loc[
        season_scope_mask(
            result["season_type"],
            include_postseason=include_postseason,
            dataset="player_stats",
            column="season_type",
        )
    ].copy()
    numeric = (
        "season",
        "week",
        "rushing_epa",
        "receiving_epa",
        "def_tackles_for_loss",
        "def_fumbles_forced",
        "def_sacks",
        "def_qb_hits",
        "def_interceptions",
        "def_pass_defended",
    )
    for column in numeric:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result["team"] = result["team"].replace(TEAM_ABBREVIATION_ALIASES).astype("string")
    result["player_id"] = result["player_id"].astype("string")
    result["position"] = result["position"].astype("string").str.upper()
    result = result.loc[
        result["season"].notna()
        & result["week"].notna()
        & result["game_id"].notna()
        & result["team"].notna()
        & result["player_id"].notna()
    ].copy()
    result["season"] = result["season"].astype(int)
    result["week"] = result["week"].astype(int)
    result[list(numeric[2:])] = result.loc[:, list(numeric[2:])].fillna(0.0)
    result = result.drop_duplicates().sort_values(
        ["season", "week", "game_id", "team", "player_id"]
    )
    duplicated = result.duplicated(["game_id", "team", "player_id"])
    if duplicated.any():
        raise DataContractError("player_stats contains duplicate game/team/player rows")
    return result.reset_index(drop=True)


def _schedule_kickoff_utc(schedules: pd.DataFrame) -> pd.Series:

    if "gametime" not in schedules:
        return pd.Series(pd.NaT, index=schedules.index, dtype="datetime64[ns, UTC]")
    date_text = pd.to_datetime(schedules["gameday"], errors="coerce").dt.strftime("%Y-%m-%d")
    time_text = schedules["gametime"].astype("string")
    local = pd.to_datetime(date_text + " " + time_text, errors="coerce")
    return local.dt.tz_localize(
        "America/New_York", ambiguous="NaT", nonexistent="shift_forward"
    ).dt.tz_convert("UTC")


def _injury_basis_counts(injuries: pd.DataFrame, basis: str) -> dict[str, int]:

    return {
        str(season): int(count)
        for season, count in injuries.loc[injuries["observed_at_basis"].eq(basis), "season"]
        .value_counts()
        .sort_index()
        .items()
    }


def _load_canonical_player_seasons(
    dataset: Literal["injuries", "rosters_weekly", "snap_counts"],
    seasons: list[int],
    canonicalize: Callable[[pd.DataFrame], pd.DataFrame],
) -> pd.DataFrame:

    chunks = [canonicalize(load_season_frame(dataset, season)) for season in seasons]
    if len(chunks) == 1:
        return chunks[0]
    combined = pd.concat(chunks, ignore_index=True)
    del chunks
    return canonicalize(combined)


def _player_snapshot_file(path: Path, frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "path": path.name,
        "rows": len(frame),
        "columns": frame.columns.tolist(),
        "sha256": _sha256(path),
    }


def _write_player_snapshot_manifest(
    snapshot: PlayerSnapshot,
    *,
    include_postseason: bool,
    injury_timestamp_fallback: Literal["drop", "week_proxy"],
    files: dict[str, dict[str, Any]],
    n_proxy_rows_per_season: dict[str, int],
    n_first_seen_rows_per_season: dict[str, int],
) -> None:

    manifest = {
        "snapshot_id": snapshot.snapshot_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "source": "nflverse injuries, weekly rosters, and snap counts via nflreadpy",
        "contract_version": PLAYER_DATA_VERSION,
        "include_postseason": bool(include_postseason),
        "availability_contract": {
            "injuries": "latest revision with date_modified <= decision timestamp",
            "weekly_rosters": "strictly earlier season/week only",
            "snap_counts": "strictly earlier completed games only",
        },
        "injury_seasons": list(snapshot.injury_seasons),
        "roster_seasons": list(snapshot.roster_seasons),
        "snap_seasons": list(snapshot.snap_seasons),
        "injury_timestamp_fallback": injury_timestamp_fallback,
        "injury_proxy_hours_before_kickoff": INJURY_PROXY_HOURS_BEFORE_KICKOFF,
        "n_proxy_rows_per_season": n_proxy_rows_per_season,
        "n_first_seen_rows_per_season": n_first_seen_rows_per_season,
        "files": files,
    }
    atomic_json(manifest, snapshot.manifest_path)


def _write_canonical_player_snapshot(
    injury_loader: Callable[[], pd.DataFrame],
    roster_loader: Callable[[], pd.DataFrame],
    snap_loader: Callable[[], pd.DataFrame],
    raw_root: Path,
    injury_seasons: list[int],
    roster_seasons: list[int],
    snap_seasons: list[int],
    snapshot_id: str | None,
    *,
    include_postseason: bool,
    injury_timestamp_fallback: Literal["drop", "week_proxy"],
) -> PlayerSnapshot:

    _valid_seasons(injury_seasons, "Injury")
    _valid_seasons(roster_seasons, "Roster")
    _valid_seasons(snap_seasons, "Snap")
    identifier = snapshot_id or run_id()
    destination = raw_root / identifier
    if destination.exists():
        raise FileExistsError(f"Player snapshot already exists: {destination}")
    raw_root.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix=f".{identifier}.", suffix=".tmp", dir=raw_root))
    snapshot = PlayerSnapshot(
        identifier,
        staging_root,
        tuple(injury_seasons),
        tuple(roster_seasons),
        tuple(snap_seasons),
    )
    try:
        files: dict[str, dict[str, Any]] = {}

        canonical_injuries = injury_loader()
        atomic_parquet(canonical_injuries, snapshot.injuries_path)
        files["injuries"] = _player_snapshot_file(snapshot.injuries_path, canonical_injuries)
        if "observed_at_basis" in canonical_injuries.columns:
            n_proxy_rows_per_season = _injury_basis_counts(canonical_injuries, "week_proxy")
            n_first_seen_rows_per_season = _injury_basis_counts(
                canonical_injuries, "first_seen_capture"
            )
        else:
            n_proxy_rows_per_season = {}
            n_first_seen_rows_per_season = {}
        del canonical_injuries
        del injury_loader

        canonical_rosters = roster_loader()
        atomic_parquet(canonical_rosters, snapshot.rosters_path)
        files["weekly_rosters"] = _player_snapshot_file(snapshot.rosters_path, canonical_rosters)
        del canonical_rosters
        del roster_loader

        canonical_snaps = snap_loader()
        atomic_parquet(canonical_snaps, snapshot.snaps_path)
        files["snap_counts"] = _player_snapshot_file(snapshot.snaps_path, canonical_snaps)
        del canonical_snaps
        del snap_loader

        _write_player_snapshot_manifest(
            snapshot,
            include_postseason=include_postseason,
            injury_timestamp_fallback=injury_timestamp_fallback,
            files=files,
            n_proxy_rows_per_season=n_proxy_rows_per_season,
            n_first_seen_rows_per_season=n_first_seen_rows_per_season,
        )
        staging_root.rename(destination)
    except BaseException:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise
    return PlayerSnapshot(
        identifier,
        destination,
        tuple(injury_seasons),
        tuple(roster_seasons),
        tuple(snap_seasons),
    )


def write_player_snapshot(
    injuries: pd.DataFrame,
    rosters: pd.DataFrame,
    snaps: pd.DataFrame,
    raw_root: Path,
    injury_seasons: list[int],
    roster_seasons: list[int],
    snap_seasons: list[int],
    snapshot_id: str | None = None,
    *,
    include_postseason: bool = False,
    injury_timestamp_fallback: Literal["drop", "week_proxy"] = "drop",
    injury_schedule: pd.DataFrame | None = None,
    injury_first_seen: pd.DataFrame | None = None,
) -> PlayerSnapshot:

    return _write_canonical_player_snapshot(
        lambda: canonicalize_injuries(
            injuries,
            include_postseason=include_postseason,
            timestamp_fallback=injury_timestamp_fallback,
            schedule=injury_schedule,
            first_seen=injury_first_seen,
        ),
        lambda: canonicalize_rosters(rosters, include_postseason=include_postseason),
        lambda: canonicalize_snaps(snaps, include_postseason=include_postseason),
        raw_root,
        injury_seasons,
        roster_seasons,
        snap_seasons,
        snapshot_id,
        include_postseason=include_postseason,
        injury_timestamp_fallback=injury_timestamp_fallback,
    )


def fetch_player_snapshot(
    injury_seasons: list[int],
    roster_seasons: list[int],
    snap_seasons: list[int],
    raw_root: Path,
    *,
    include_postseason: bool = False,
    injury_timestamp_fallback: Literal["drop", "week_proxy"] = "drop",
    injury_first_seen: pd.DataFrame | None = None,
) -> PlayerSnapshot:

    _valid_seasons(injury_seasons, "Injury")
    _valid_seasons(roster_seasons, "Roster")
    _valid_seasons(snap_seasons, "Snap")
    from nflreadpy.config import CacheMode, get_config, update_config

    previous_cache_mode = get_config().cache_mode
    update_config(cache_mode=CacheMode.OFF)
    try:
        injury_schedule = None
        if injury_timestamp_fallback == "week_proxy":
            import nflreadpy as nfl

            schedules = _to_pandas(nfl.load_schedules(seasons=injury_seasons))
            schedules["kickoff"] = _schedule_kickoff_utc(schedules)
            injury_schedule = schedules.loc[
                :, ["season", "week", "home_team", "away_team", "kickoff"]
            ].copy()
            del schedules
        return _write_canonical_player_snapshot(
            lambda: _load_canonical_player_seasons(
                "injuries",
                injury_seasons,
                lambda frame: canonicalize_injuries(
                    frame,
                    include_postseason=include_postseason,
                    timestamp_fallback=injury_timestamp_fallback,
                    schedule=injury_schedule,
                    first_seen=injury_first_seen,
                ),
            ),
            lambda: _load_canonical_player_seasons(
                "rosters_weekly",
                roster_seasons,
                lambda frame: canonicalize_rosters(frame, include_postseason=include_postseason),
            ),
            lambda: _load_canonical_player_seasons(
                "snap_counts",
                snap_seasons,
                lambda frame: canonicalize_snaps(frame, include_postseason=include_postseason),
            ),
            raw_root,
            injury_seasons,
            roster_seasons,
            snap_seasons,
            None,
            include_postseason=include_postseason,
            injury_timestamp_fallback=injury_timestamp_fallback,
        )
    finally:
        update_config(cache_mode=previous_cache_mode)


def player_snapshot_from_root(root: Path) -> PlayerSnapshot:
    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Player manifest not found: {manifest}")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    return PlayerSnapshot(
        str(payload["snapshot_id"]),
        root,
        tuple(int(value) for value in payload["injury_seasons"]),
        tuple(int(value) for value in payload["roster_seasons"]),
        tuple(int(value) for value in payload["snap_seasons"]),
    )


def injury_reports_absent_reason(raw_root: Path, *, season: int, week: int) -> str | None:

    try:
        snapshot = latest_player_snapshot(raw_root)
        injuries = pd.read_parquet(snapshot.injuries_path, columns=["season", "week"])
    except (FileNotFoundError, OSError, ValueError, KeyError):
        return None
    matching = injuries.loc[injuries["season"].eq(season) & injuries["week"].eq(week)]
    if not matching.empty:
        return None
    captured = snapshot.snapshot_id
    return (
        f"no injury report rows exist yet for {season} week {week} in the newest player "
        f"snapshot ({captured}); the week's injury reports had not been published when it "
        "was captured, so the block is empty by absence of reports, not by defect"
    )


def latest_player_snapshot(raw_root: Path) -> PlayerSnapshot:
    manifests = sorted(raw_root.glob("*/manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"No player snapshots found in {raw_root}")
    return player_snapshot_from_root(manifests[-1].parent)


def _scoped(
    frame: pd.DataFrame, dataset: str, column: str, *, include_postseason: bool
) -> pd.DataFrame:
    if column not in frame.columns:
        return frame
    keep = season_scope_mask(
        frame[column],
        include_postseason=include_postseason,
        dataset=dataset,
        column=column,
    )
    return frame.loc[keep].reset_index(drop=True)


def load_player_snapshot(
    snapshot: PlayerSnapshot,
    *,
    include_postseason: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    for path in (snapshot.injuries_path, snapshot.rosters_path, snapshot.snaps_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing player snapshot data: {path}")
    return (
        _scoped(
            pd.read_parquet(snapshot.injuries_path),
            "injuries snapshot",
            "game_type",
            include_postseason=include_postseason,
        ),
        _scoped(
            pd.read_parquet(snapshot.rosters_path),
            "weekly_rosters snapshot",
            "game_type",
            include_postseason=include_postseason,
        ),
        _scoped(
            pd.read_parquet(snapshot.snaps_path),
            "snap_counts snapshot",
            "game_type",
            include_postseason=include_postseason,
        ),
    )


def write_player_value_snapshot(
    stats: pd.DataFrame,
    raw_root: Path,
    seasons: list[int],
    snapshot_id: str | None = None,
    *,
    include_postseason: bool = False,
) -> PlayerValueSnapshot:

    _valid_seasons(seasons, "Player-stat")
    identifier = snapshot_id or run_id()
    destination = raw_root / identifier
    if destination.exists():
        raise FileExistsError(f"Player-value snapshot already exists: {destination}")
    canonical = canonicalize_player_stats(stats, include_postseason=include_postseason)
    snapshot = PlayerValueSnapshot(identifier, destination, tuple(seasons))
    atomic_parquet(canonical, snapshot.stats_path)
    manifest = {
        "snapshot_id": identifier,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "source": "nflverse weekly player stats via nflreadpy",
        "contract_version": PLAYER_VALUE_DATA_VERSION,
        "include_postseason": bool(include_postseason),
        "availability_contract": "strictly earlier completed games only",
        "seasons": seasons,
        "file": {
            "path": snapshot.stats_path.name,
            "rows": len(canonical),
            "columns": canonical.columns.tolist(),
            "sha256": _sha256(snapshot.stats_path),
        },
    }
    atomic_json(manifest, snapshot.manifest_path)
    return snapshot


def fetch_player_value_snapshot(
    seasons: list[int],
    raw_root: Path,
    *,
    include_postseason: bool = False,
) -> PlayerValueSnapshot:

    _valid_seasons(seasons, "Player-stat")
    import nflreadpy as nfl

    stats = _to_pandas(nfl.load_player_stats(seasons=seasons, summary_level="week"))
    return write_player_value_snapshot(
        stats, raw_root, seasons, include_postseason=include_postseason
    )


def player_value_snapshot_from_root(root: Path) -> PlayerValueSnapshot:
    import json

    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Player-value manifest not found: {manifest}")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    return PlayerValueSnapshot(
        str(payload["snapshot_id"]),
        root,
        tuple(int(value) for value in payload["seasons"]),
    )


def latest_player_value_snapshot(raw_root: Path) -> PlayerValueSnapshot:
    manifests = sorted(raw_root.glob("*/manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"No player-value snapshots found in {raw_root}")
    return player_value_snapshot_from_root(manifests[-1].parent)


def load_player_value_snapshot(
    snapshot: PlayerValueSnapshot,
    *,
    include_postseason: bool = False,
) -> pd.DataFrame:
    if not snapshot.stats_path.is_file():
        raise FileNotFoundError(f"Missing player-value snapshot data: {snapshot.stats_path}")
    return _scoped(
        pd.read_parquet(snapshot.stats_path),
        "player_stats snapshot",
        "season_type",
        include_postseason=include_postseason,
    )


def _player_identity_root() -> Path:
    return Path(os.environ.get("NFL_ATS_DATA_DIR", "data")) / "players" / "raw"


def latest_player_identity_path(root: Path | None = None) -> Path | None:
    directory = _player_identity_root() if root is None else Path(root)
    if not directory.is_dir():
        return None
    candidates = sorted(directory.glob(PLAYER_IDENTITY_GLOB))
    return candidates[-1] if candidates else None


def load_player_identity(root: Path | None = None) -> pd.DataFrame:
    path = latest_player_identity_path(root)
    if path is None:
        return pd.DataFrame(
            {
                "pfr_id": pd.Series(dtype="string"),
                "gsis_id": pd.Series(dtype="string"),
            }
        )
    return pd.read_parquet(path, columns=list(PLAYER_IDENTITY_COLUMNS))


def _identity_crosswalk(players: pd.DataFrame) -> dict[str, str]:
    if players.empty or not set(PLAYER_IDENTITY_COLUMNS).issubset(players.columns):
        return {}
    links = players.loc[
        players["pfr_id"].notna() & players["gsis_id"].notna(), list(PLAYER_IDENTITY_COLUMNS)
    ].copy()
    links["pfr_id"] = links["pfr_id"].astype(str)
    links["gsis_id"] = links["gsis_id"].astype(str)
    if links.empty:
        return {}
    selected = links.drop_duplicates().sort_values(["pfr_id", "gsis_id"]).drop_duplicates("pfr_id")
    return dict(zip(selected["pfr_id"], selected["gsis_id"], strict=True))


def _cached_identity_crosswalk() -> dict[str, str]:
    path = latest_player_identity_path()
    if path is None:
        return {}
    stats = path.stat()
    key = (str(path), int(stats.st_mtime_ns), int(stats.st_size))
    cached = _IDENTITY_CROSSWALK_CACHE.get(key)
    if cached is None:
        cached = _identity_crosswalk(pd.read_parquet(path, columns=list(PLAYER_IDENTITY_COLUMNS)))
        _IDENTITY_CROSSWALK_CACHE.clear()
        _IDENTITY_CROSSWALK_CACHE[key] = cached
    return cached


def _roster_crosswalk(rosters: pd.DataFrame) -> dict[str, str]:
    links = rosters.loc[
        rosters["gsis_id"].notna() & rosters["pfr_id"].notna(), ["pfr_id", "gsis_id"]
    ].copy()
    links["pfr_id"] = links["pfr_id"].astype(str)
    links["gsis_id"] = links["gsis_id"].astype(str)
    if links.empty:
        return {}
    counts = links.value_counts().rename("appearances").reset_index()
    selected = counts.sort_values(
        ["pfr_id", "appearances", "gsis_id"], ascending=[True, False, True]
    ).drop_duplicates("pfr_id")
    return dict(zip(selected["pfr_id"], selected["gsis_id"], strict=True))


def _stable_crosswalk(rosters: pd.DataFrame, players: pd.DataFrame | None = None) -> dict[str, str]:
    merged = _roster_crosswalk(rosters)
    identity = _cached_identity_crosswalk() if players is None else _identity_crosswalk(players)
    if not identity:
        return merged
    known = set(rosters.loc[rosters["gsis_id"].notna(), "gsis_id"].astype(str))
    merged.update({pfr_id: gsis_id for pfr_id, gsis_id in identity.items() if gsis_id in known})
    return merged


def _normalized_player_name(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    return "".join(character for character in text.lower() if character.isalnum())


def attach_snap_player_ids(
    snaps: pd.DataFrame, rosters: pd.DataFrame, players: pd.DataFrame | None = None
) -> pd.DataFrame:

    result = snaps.copy()
    result["gsis_id"] = result["pfr_player_id"].astype(str).map(_stable_crosswalk(rosters, players))
    result["normalized_name"] = result["player"].map(_normalized_player_name)
    names = rosters.loc[rosters["full_name"].notna() & rosters["gsis_id"].notna()].copy()
    names["normalized_name"] = names["full_name"].map(_normalized_player_name)
    counts = (
        names.groupby(
            ["season", "team", "normalized_name", "gsis_id"],
            sort=False,
            observed=True,
        )
        .size()
        .rename("appearances")
        .reset_index()
    )
    season_team_names = counts.sort_values(
        ["season", "team", "normalized_name", "appearances", "gsis_id"],
        ascending=[True, True, True, False, True],
    ).drop_duplicates(["season", "team", "normalized_name"])
    result = result.merge(
        season_team_names[["season", "team", "normalized_name", "gsis_id"]],
        on=["season", "team", "normalized_name"],
        how="left",
        validate="many_to_one",
        suffixes=("", "_name_match"),
    )
    result["gsis_id"] = result["gsis_id"].fillna(result.pop("gsis_id_name_match"))

    unique_names = names.groupby("normalized_name", observed=True)["gsis_id"].agg(
        ["nunique", "first"]
    )
    global_map = unique_names.loc[unique_names["nunique"].eq(1), "first"].to_dict()
    result["gsis_id"] = result["gsis_id"].fillna(result["normalized_name"].map(global_map))
    return result.drop(columns="normalized_name")


def _injury_unavailability(injury: pd.Series) -> float:
    learned = injury.get("_unavailability")
    if learned is not None and pd.notna(learned):
        return float(learned)
    unavailable, _ = resolve_unavailability(
        None,
        target_season=None,
        report_status=injury.get("report_status"),
        practice_status=injury.get("practice_status"),
        position=injury.get("position"),
    )
    return unavailable


def _qb_ids_listed_out(visible: pd.DataFrame | None) -> frozenset[str]:
    if visible is None or visible.empty:
        return frozenset()
    status = visible["report_status"].astype("string").str.strip().str.casefold()
    listed = visible.loc[status.eq(_REPORT_STATUS_OUT).fillna(False), "gsis_id"]
    return frozenset(listed.astype(str))


def _debut_qb_fill(qb_states: pd.DataFrame, seasons: list[int]) -> dict[int, tuple[float, float]]:
    ordered = qb_states.sort_values(["player_id", "gameday", "game_id"])
    prior_state = ordered.groupby("player_id", sort=False)["state_qb_epa_per_dropback"].shift(1)
    primary = (
        ordered.assign(_prior_state=prior_state)
        .sort_values(["qb_dropbacks", "player_id"], ascending=[False, True], kind="stable")
        .drop_duplicates(["game_id", "team"])
    )
    debuts = primary.loc[primary["_prior_state"].isna()]
    fill: dict[int, tuple[float, float]] = {}
    for season in seasons:
        prior = debuts.loc[debuts["season"].astype(int) < season]
        graded = prior.loc[prior["qb_cpoe"].notna()]
        dropbacks = float(prior["qb_dropbacks"].sum())
        graded_dropbacks = float(graded["qb_dropbacks"].sum())
        fill[season] = (
            float((prior["qb_epa_per_dropback"] * prior["qb_dropbacks"]).sum() / dropbacks)
            if dropbacks > 0.0
            else math.nan,
            float((graded["qb_cpoe"] * graded["qb_dropbacks"]).sum() / graded_dropbacks)
            if graded_dropbacks > 0.0
            else math.nan,
        )
    return fill


def _position_group(position: object) -> str:
    normalized = str(position).strip().upper()
    if normalized in _OFFENSIVE_LINE:
        return "offensive_line"
    if normalized in _SKILL:
        return "skill"
    if normalized in _FRONT:
        return "front"
    if normalized in _SECONDARY:
        return "secondary"
    return "other"


def _compile_lineup(frame: pd.DataFrame) -> _PlayerLineup:
    shares: dict[str, dict[str, float]] = {
        name: {}
        for name in (
            "offense",
            "offensive_line",
            "skill",
            "defense",
            "front",
            "secondary",
            "special_teams",
        )
    }
    roles: list[tuple[str | None, float, float, float, str]] = []
    for row in frame.itertuples(index=False):
        player_key = str(row.player_key)
        group = str(row.position_group)
        offense_value: Any = row.offense_pct
        defense_value: Any = row.defense_pct
        special_value: Any = row.st_pct
        offense = float(offense_value)
        defense = float(defense_value)
        special = float(special_value)
        shares["offense"][player_key] = offense
        shares["defense"][player_key] = defense
        shares["special_teams"][player_key] = special
        if group in ("offensive_line", "skill"):
            shares[group][player_key] = offense
        elif group in ("front", "secondary"):
            shares[group][player_key] = defense
        gsis_id = None if pd.isna(row.gsis_id) else str(row.gsis_id)
        roles.append((gsis_id, offense, defense, special, group))
    return _PlayerLineup(shares, tuple(roles))


def _lineup_overlap(latest: _PlayerLineup, previous: _PlayerLineup, category: str) -> float:
    latest_shares = latest.shares[category]
    previous_shares = previous.shares[category]
    denominator = sum(latest_shares.values())
    if denominator <= 0:
        return math.nan
    overlap = sum(
        min(share, previous_shares.get(player, 0.0)) for player, share in latest_shares.items()
    )
    return float(np.clip(overlap / denominator, 0.0, 1.0))


def _roster_history(rosters: pd.DataFrame) -> dict[str, list[tuple[tuple[int, int], pd.DataFrame]]]:
    output: dict[str, list[tuple[tuple[int, int], pd.DataFrame]]] = defaultdict(list)
    for (team, season, week), group in rosters.groupby(
        ["team", "season", "week"], sort=True, observed=True
    ):
        output[str(team)].append(((int(str(season)), int(str(week))), group.reset_index(drop=True)))
    return dict(output)


def _prior_rosters(
    history: list[tuple[tuple[int, int], pd.DataFrame]],
    game_key: tuple[int, int],
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    eligible = [frame for key, frame in history if key < game_key]
    if not eligible:
        return None, None
    latest = eligible[-1]
    previous = eligible[-2] if len(eligible) >= 2 else None
    return latest, previous


def _active_roster_features(
    latest: pd.DataFrame | None, previous: pd.DataFrame | None
) -> tuple[float, float]:
    if latest is None:
        return math.nan, math.nan
    latest_active = latest.loc[latest["status"].isin(_ACTIVE_ROSTER_STATUSES)].copy()
    experience = float(latest_active["years_exp"].mean()) if not latest_active.empty else math.nan
    if previous is None or latest_active.empty:
        return math.nan, experience
    previous_active = previous.loc[previous["status"].isin(_ACTIVE_ROSTER_STATUSES)]
    prior_ids = set(previous_active["gsis_id"].dropna().astype(str))
    current_ids = set(latest_active["gsis_id"].dropna().astype(str))
    continuity = len(prior_ids & current_ids) / len(prior_ids) if prior_ids else math.nan
    return float(continuity), experience


def _prior_season_snap_weights(
    snaps: pd.DataFrame,
) -> dict[tuple[int, str], dict[str, tuple[float, float, float]]]:

    linked = snaps.loc[snaps["gsis_id"].notna()].copy()
    if linked.empty:
        return {}
    grouped = (
        linked.groupby(["season", "team", "gsis_id"], observed=True)[
            ["offense_snaps", "defense_snaps", "st_snaps"]
        ]
        .sum()
        .reset_index()
    )
    output: dict[tuple[int, str], dict[str, tuple[float, float, float]]] = defaultdict(dict)
    for row in grouped.itertuples(index=False):
        output[(int(str(row.season)) + 1, str(row.team))][str(row.gsis_id)] = (
            float(str(row.offense_snaps)),
            float(str(row.defense_snaps)),
            float(str(row.st_snaps)),
        )
    return dict(output)


def _returning_snap_features(
    latest_roster: pd.DataFrame | None,
    prior_weights: dict[str, tuple[float, float, float]] | None,
    target_season: int,
) -> dict[str, float]:

    missing = dict.fromkeys(ROSTER_RETURNING_SNAP_STATE_METRICS, math.nan)
    if latest_roster is None or not prior_weights:
        return missing
    if (
        latest_roster["season"].nunique() != 1
        or int(latest_roster["season"].iloc[0]) != target_season
    ):
        return missing
    active_ids = set(
        latest_roster.loc[latest_roster["status"].isin(_ACTIVE_ROSTER_STATUSES), "gsis_id"]
        .dropna()
        .astype(str)
    )
    if not active_ids:
        return missing
    totals = np.asarray(list(prior_weights.values()), dtype=float).sum(axis=0)
    retained = np.asarray(
        [weights for player_id, weights in prior_weights.items() if player_id in active_ids],
        dtype=float,
    )
    retained_totals = retained.sum(axis=0) if retained.size else np.zeros(3)
    values = [
        math.nan if total <= 0.0 else float(np.clip(kept / total, 0.0, 1.0))
        for kept, total in zip(retained_totals, totals, strict=True)
    ]
    return dict(zip(ROSTER_RETURNING_SNAP_STATE_METRICS, values, strict=True))


def _latest_qb_state(
    histories: dict[str, pd.DataFrame], player_id: str, gameday: pd.Timestamp
) -> pd.Series | None:
    history = histories.get(player_id)
    if history is None or history.empty:
        return None
    dates = history["gameday"].to_numpy(dtype="datetime64[ns]")
    position = int(np.searchsorted(dates, np.datetime64(gameday, "ns"), side="left")) - 1
    return None if position < 0 else history.iloc[position]


def _injury_rows_asof(
    injuries_by_game: dict[tuple[int, int, str], pd.DataFrame],
    covered_seasons: set[int],
    season: int,
    week: int,
    team: str,
    decision_at: pd.Timestamp,
) -> pd.DataFrame | None:
    if season not in covered_seasons:
        return None
    rows = injuries_by_game.get((season, week, team))
    if rows is None:
        return pd.DataFrame(columns=INJURY_REQUIRED_COLUMNS)
    timestamp_column = (
        "effective_observed_at" if "effective_observed_at" in rows.columns else "date_modified"
    )
    visible = rows.loc[rows[timestamp_column].le(decision_at)].copy()
    if visible.empty:
        return None
    return visible.sort_values(timestamp_column).drop_duplicates("gsis_id", keep="last")


def _injury_features(
    visible: pd.DataFrame | None,
    roles: dict[str, dict[str, float | str]],
) -> dict[str, float]:
    if visible is None:
        return dict.fromkeys(PLAYER_INJURY_STATE_METRICS, math.nan)
    totals = dict.fromkeys(PLAYER_INJURY_STATE_METRICS, 0.0)
    for _, injury in visible.iterrows():
        severity = _injury_unavailability(injury)
        role = roles.get(str(injury["gsis_id"]), {})
        offense = float(role.get("offense_pct", 0.0))
        defense = float(role.get("defense_pct", 0.0))
        special = float(role.get("st_pct", 0.0))
        group = str(role.get("position_group", _position_group(injury.get("position"))))
        totals["injury_offense_unavailability"] += severity * offense / 11.0
        totals["injury_defense_unavailability"] += severity * defense / 11.0
        totals["injury_special_teams_unavailability"] += severity * special / 11.0
        if group == "offensive_line":
            totals["injury_offensive_line_unavailability"] += severity * offense / 5.0
        elif group == "skill":
            totals["injury_skill_unavailability"] += severity * offense / 6.0
        elif group == "front":
            totals["injury_front_unavailability"] += severity * defense / 7.0
        elif group == "secondary":
            totals["injury_secondary_unavailability"] += severity * defense / 5.0
    return totals


def _player_value_rate(
    state: dict[str, float], numerator: str, denominator: str, career: str, prior_snaps: float
) -> float:
    snaps = float(state.get(denominator, 0.0))
    if snaps <= 0.0:
        return 0.0
    reliability = float(state.get(career, 0.0)) / (float(state.get(career, 0.0)) + prior_snaps)
    return 100.0 * float(state.get(numerator, 0.0)) / snaps * reliability


def _channel_value_prior(
    player_values: dict[str, dict[str, float]],
    *,
    numerator: str,
    denominator: str,
    career: str,
    prior_snaps: float,
    pool_minimum: int,
) -> float:

    rates = [
        100.0 * state[numerator] / state[denominator]
        for state in player_values.values()
        if state.get(career, 0.0) >= prior_snaps and state.get(denominator, 0.0) > 0.0
    ]
    if len(rates) < pool_minimum:
        return 0.0
    return float(np.mean(rates))


def _player_value_rate_toward_prior(
    state: dict[str, float],
    numerator: str,
    denominator: str,
    career: str,
    prior_snaps: float,
    prior_mean: float,
) -> float:

    snaps = float(state.get(denominator, 0.0))
    career_value = float(state.get(career, 0.0))
    reliability = career_value / (career_value + prior_snaps)
    raw_rate = 100.0 * float(state.get(numerator, 0.0)) / snaps if snaps > 0.0 else 0.0
    return reliability * raw_rate + (1.0 - reliability) * prior_mean


def _injury_value_features(
    visible: pd.DataFrame | None,
    roles: dict[str, dict[str, float | str]],
    player_values: dict[str, dict[str, float]],
    prior_snaps: float,
    *,
    shrinkage_target: Literal["zero", "position_prior"] = "zero",
    channel_priors: dict[str, float] | None = None,
) -> dict[str, float]:
    if visible is None or not player_values:
        return dict.fromkeys(PLAYER_VALUE_STATE_METRICS, math.nan)
    totals = dict.fromkeys(PLAYER_VALUE_STATE_METRICS, 0.0)
    priors = channel_priors or {}
    for _, injury in visible.iterrows():
        player_id = str(injury["gsis_id"])
        state = player_values.get(player_id)
        if state is None:
            continue
        severity = _injury_unavailability(injury)
        role = roles.get(player_id, {})
        offense_share = float(role.get("offense_pct", 0.0))
        defense_share = float(role.get("defense_pct", 0.0))
        if shrinkage_target == "position_prior":
            skill_value = _player_value_rate_toward_prior(
                state,
                "skill_epa",
                "offense_snaps",
                "career_offense_snaps",
                prior_snaps,
                priors.get("skill", 0.0),
            )
            defense_value = _player_value_rate_toward_prior(
                state,
                "defense_disruption",
                "defense_snaps",
                "career_defense_snaps",
                prior_snaps,
                priors.get("defense", 0.0),
            )
        else:
            skill_value = _player_value_rate(
                state,
                "skill_epa",
                "offense_snaps",
                "career_offense_snaps",
                prior_snaps,
            )
            defense_value = _player_value_rate(
                state,
                "defense_disruption",
                "defense_snaps",
                "career_defense_snaps",
                prior_snaps,
            )
        totals["injury_skill_epa_value_lost"] += severity * offense_share * skill_value
        totals["injury_defense_disruption_value_lost"] += severity * defense_share * defense_value
    return totals


def _injury_participation_value_features(
    visible: pd.DataFrame | None,
    roles: dict[str, dict[str, float | str]],
    ratings: dict[str, tuple[float, float]] | None,
) -> dict[str, float]:
    if visible is None or not ratings:
        return dict.fromkeys(PLAYER_PARTICIPATION_STATE_METRICS, math.nan)
    totals = dict.fromkeys(PLAYER_PARTICIPATION_STATE_METRICS, 0.0)
    for _, injury in visible.iterrows():
        player_id = str(injury["gsis_id"])
        rating = ratings.get(player_id)
        if rating is None:
            continue
        severity = _injury_unavailability(injury)
        role = roles.get(player_id, {})
        totals["injury_offense_participation_value_lost"] += (
            severity * float(role.get("offense_pct", 0.0)) * rating[0]
        )
        totals["injury_defense_participation_value_lost"] += (
            severity * float(role.get("defense_pct", 0.0)) * rating[1]
        )
    return totals


def _update_player_value_state(
    state: dict[str, float],
    *,
    skill_epa: float,
    offense_snaps: float,
    defense_disruption: float,
    defense_snaps: float,
    alpha: float,
) -> None:
    for numerator, denominator, career, value, snaps in (
        (
            "skill_epa",
            "offense_snaps",
            "career_offense_snaps",
            skill_epa,
            offense_snaps,
        ),
        (
            "defense_disruption",
            "defense_snaps",
            "career_defense_snaps",
            defense_disruption,
            defense_snaps,
        ),
    ):
        previous_value = state.get(numerator)
        previous_snaps = state.get(denominator)
        state[numerator] = (
            value if previous_value is None else alpha * value + (1 - alpha) * previous_value
        )
        state[denominator] = (
            snaps if previous_snaps is None else alpha * snaps + (1 - alpha) * previous_snaps
        )
        state[career] = state.get(career, 0.0) + snaps


def enrich_with_player_features(
    games: pd.DataFrame,
    injuries: pd.DataFrame,
    rosters: pd.DataFrame,
    snaps: pd.DataFrame,
    pbp: pd.DataFrame,
    player_stats: pd.DataFrame | None = None,
    participation_ratings: pd.DataFrame | None = None,
    availability_rates: pd.DataFrame | None = None,
    *,
    decision_hours_before_kickoff: int = 24,
    role_span: int = 8,
    qb_span: int = 12,
    qb_min_dropbacks: int = 20,
    offseason_retention: float = 0.75,
    value_span: int = 16,
    value_prior_snaps: float = 200.0,
    value_shrinkage_target: Literal["zero", "position_prior"] = "zero",
    value_js_prior_pool_minimum: int = 20,
    depth_charts: pd.DataFrame | None = None,
    injury_snapshot_captured_at: pd.Timestamp | datetime | str | None = None,
    injury_timestamp_fallback: Literal["drop", "week_proxy"] = "drop",
    injury_first_seen: pd.DataFrame | None = None,
) -> pd.DataFrame:

    if injury_timestamp_fallback not in ("drop", "week_proxy"):
        raise ValueError("injury_timestamp_fallback must be 'drop' or 'week_proxy'")
    required_games = {
        "game_id",
        "season",
        "week",
        "gameday",
        "kickoff",
        "home_team",
        "away_team",
    }
    missing = sorted(required_games.difference(games.columns))
    if missing:
        raise DataContractError(f"Game features are missing columns: {', '.join(missing)}")
    if decision_hours_before_kickoff < 0:
        raise ValueError("decision_hours_before_kickoff cannot be negative")
    if role_span < 2 or qb_span < 2 or value_span < 2 or qb_min_dropbacks < 1:
        raise ValueError("role/qb spans must be at least 2 and qb_min_dropbacks must be positive")
    if value_prior_snaps < 0:
        raise ValueError("value_prior_snaps cannot be negative")
    if value_shrinkage_target not in ("zero", "position_prior"):
        raise ValueError("value_shrinkage_target must be 'zero' or 'position_prior'")
    if value_js_prior_pool_minimum < 1:
        raise ValueError("value_js_prior_pool_minimum must be positive")
    if not 0.0 <= offseason_retention <= 1.0:
        raise ValueError("offseason_retention must be between zero and one")
    require_columns(pbp, PBP_SNAPSHOT_COLUMNS, "play_by_play snapshot")
    injury_snapshot_instant = (
        pd.NaT
        if injury_snapshot_captured_at is None
        else pd.to_datetime(injury_snapshot_captured_at, utc=True, errors="coerce")
    )

    injury_schedule = None
    if injury_timestamp_fallback == "week_proxy":
        injury_schedule = games.loc[
            :, ["season", "week", "home_team", "away_team", "kickoff"]
        ].copy()
        injury_schedule["kickoff"] = pd.to_datetime(
            injury_schedule["kickoff"], errors="coerce", utc=True
        )
    injuries = canonicalize_injuries(
        injuries,
        timestamp_fallback=injury_timestamp_fallback,
        schedule=injury_schedule,
        first_seen=injury_first_seen,
    )
    rosters = canonicalize_rosters(rosters)
    snaps = canonicalize_snaps(snaps)
    canonical_stats = (
        canonicalize_player_stats(player_stats)
        if player_stats is not None
        else pd.DataFrame(columns=PLAYER_STATS_REQUIRED_COLUMNS)
    )
    canonical_ratings = (
        canonicalize_participation_ratings(participation_ratings)
        if participation_ratings is not None
        else None
    )
    canonical_availability = (
        canonicalize_availability_rates(availability_rates)
        if availability_rates is not None
        else None
    )
    learned_availability_lookup = (
        availability_rate_lookup(canonical_availability)
        if canonical_availability is not None
        else None
    )
    feature_metrics = PLAYER_ALL_STATE_METRICS + (
        PLAYER_PARTICIPATION_STATE_METRICS if canonical_ratings is not None else ()
    )
    result = games.copy().sort_values(["gameday", "game_id"]).reset_index(drop=True)
    result["gameday"] = pd.to_datetime(result["gameday"], errors="raise")
    result["kickoff"] = pd.to_datetime(result["kickoff"], errors="coerce", utc=True)
    for column in ("home_team", "away_team"):
        result[column] = result[column].replace(TEAM_ABBREVIATION_ALIASES)

    snaps = attach_snap_player_ids(snaps, rosters)
    snaps["player_key"] = snaps["gsis_id"].fillna("pfr:" + snaps["pfr_player_id"].astype(str))
    snaps["position_group"] = snaps["position"].map(_position_group)
    snap_games = {
        (str(game_id), str(team)): _compile_lineup(group)
        for (game_id, team), group in snaps.groupby(["game_id", "team"], sort=False)
    }
    snap_value_games = {
        (str(game_id), str(team)): group.reset_index(drop=True)
        for (game_id, team), group in snaps.groupby(["game_id", "team"], sort=False)
    }
    prior_season_snaps = _prior_season_snap_weights(snaps)
    player_stats_rows: dict[tuple[str, str, str], pd.Series] = {}
    for _, row in canonical_stats.iterrows():
        key = (str(row["game_id"]), str(row["team"]), str(row["player_id"]))
        player_stats_rows[key] = row
    participation_ratings_by_season: dict[int, dict[str, tuple[float, float]]] = defaultdict(dict)
    if canonical_ratings is not None:
        for rating in canonical_ratings.itertuples(index=False):
            participation_ratings_by_season[int(str(rating.target_season))][
                str(rating.player_id)
            ] = (
                float(str(rating.offense_rating)),
                float(str(rating.defense_rating)),
            )
    roster_groups = _roster_history(rosters)
    injury_sort_column = (
        "effective_observed_at" if "effective_observed_at" in injuries.columns else "date_modified"
    )
    injuries_by_game = {
        (int(str(season)), int(str(week)), str(team)): group.sort_values(
            injury_sort_column
        ).reset_index(drop=True)
        for (season, week, team), group in injuries.groupby(
            ["season", "week", "team"], sort=False, observed=True
        )
    }
    covered_injury_seasons = set(injuries["season"].astype(int).unique())

    qb_games = build_qb_game_metrics(pbp)
    qb_states = build_qb_states(
        qb_games,
        result,
        span=qb_span,
        min_dropbacks=qb_min_dropbacks,
        offseason_retention=offseason_retention,
    )
    qb_histories = {
        str(player): group.sort_values(["gameday", "game_id"]).reset_index(drop=True)
        for player, group in qb_states.groupby("player_id", sort=False)
    }
    qb_appearances = {
        (str(game_id), str(team)): group.sort_values("qb_dropbacks", ascending=False).reset_index(
            drop=True
        )
        for (game_id, team), group in qb_games.groupby(["game_id", "team"], sort=False)
    }
    debut_qb_fill = _debut_qb_fill(qb_states, sorted({int(season) for season in result["season"]}))
    depth_qbs_by_team: dict[str, pd.DataFrame] = {}
    if depth_charts is not None and not depth_charts.empty:
        required_depth = {"team", "gsis_id", "pos_rank", "observed_at_utc"}
        missing_depth = sorted(required_depth.difference(depth_charts.columns))
        if missing_depth:
            raise DataContractError(f"Depth charts are missing columns: {', '.join(missing_depth)}")
        visible_depth = depth_charts.copy()
        visible_depth["observed_at_utc"] = pd.to_datetime(
            visible_depth["observed_at_utc"], errors="coerce", utc=True
        )
        visible_depth["pos_rank"] = pd.to_numeric(visible_depth["pos_rank"], errors="coerce")
        visible_depth = visible_depth.loc[
            visible_depth["observed_at_utc"].notna()
            & visible_depth["team"].notna()
            & visible_depth["gsis_id"].notna()
            & visible_depth["pos_rank"].notna()
        ]
        depth_qbs_by_team = {
            str(team): group.sort_values(["observed_at_utc", "pos_rank"], ascending=[False, True])
            for team, group in visible_depth.groupby("team", sort=False)
        }

    for side in ("home", "away"):
        for metric in feature_metrics:
            result[f"{side}_{metric}"] = np.nan
        result[f"{side}_projected_qb_id"] = pd.NA
        result[f"{side}_injury_observed_at_is_proxy"] = False
        result[f"{side}_injury_proxy_row_count"] = 0
        result[f"{side}_injury_observed_at"] = pd.Series(
            pd.NaT, index=result.index, dtype="datetime64[ns, UTC]"
        )
        result[f"{side}_injury_observed_at_basis"] = pd.Series(
            pd.NA, index=result.index, dtype="string"
        )

    prior_lineups: dict[str, list[_PlayerLineup]] = defaultdict(list)
    latest_qb_appearance: dict[str, pd.Series] = {}
    latest_qb_order: dict[str, tuple[str, ...]] = {}
    role_states: dict[str, dict[str, dict[str, float | str]]] = defaultdict(dict)
    player_value_states: dict[str, dict[str, float]] = {}
    alpha = 2.0 / (role_span + 1.0)
    value_alpha = 2.0 / (value_span + 1.0)

    for index, game in result.iterrows():
        kickoff = game["kickoff"]
        decision_at = (
            pd.NaT
            if pd.isna(kickoff)
            else pd.Timestamp(kickoff) - pd.Timedelta(hours=decision_hours_before_kickoff)
        )
        channel_priors: dict[str, float] | None = None
        if value_shrinkage_target == "position_prior":
            channel_priors = {
                "skill": _channel_value_prior(
                    player_value_states,
                    numerator="skill_epa",
                    denominator="offense_snaps",
                    career="career_offense_snaps",
                    prior_snaps=value_prior_snaps,
                    pool_minimum=value_js_prior_pool_minimum,
                ),
                "defense": _channel_value_prior(
                    player_value_states,
                    numerator="defense_disruption",
                    denominator="defense_snaps",
                    career="career_defense_snaps",
                    prior_snaps=value_prior_snaps,
                    pool_minimum=value_js_prior_pool_minimum,
                ),
            }
        for side in ("home", "away"):
            team = str(game[f"{side}_team"])
            history = prior_lineups[team]
            if len(history) >= 2:
                latest, previous = history[-1], history[-2]
                continuity_values = {
                    "offense_lineup_continuity": _lineup_overlap(latest, previous, "offense"),
                    "offensive_line_continuity": _lineup_overlap(
                        latest, previous, "offensive_line"
                    ),
                    "skill_lineup_continuity": _lineup_overlap(latest, previous, "skill"),
                    "defense_lineup_continuity": _lineup_overlap(latest, previous, "defense"),
                    "front_lineup_continuity": _lineup_overlap(latest, previous, "front"),
                    "secondary_lineup_continuity": _lineup_overlap(latest, previous, "secondary"),
                    "special_teams_lineup_continuity": _lineup_overlap(
                        latest, previous, "special_teams"
                    ),
                }
                for metric, value in continuity_values.items():
                    result.at[index, f"{side}_{metric}"] = value

            latest_roster, previous_roster = _prior_rosters(
                roster_groups.get(team, []), (int(game["season"]), int(game["week"]))
            )
            roster_continuity, roster_experience = _active_roster_features(
                latest_roster, previous_roster
            )
            result.at[index, f"{side}_active_roster_continuity"] = roster_continuity
            result.at[index, f"{side}_active_roster_mean_experience"] = roster_experience
            returning_snaps = _returning_snap_features(
                latest_roster,
                prior_season_snaps.get((int(game["season"]), team)),
                int(game["season"]),
            )
            for metric, value in returning_snaps.items():
                result.at[index, f"{side}_{metric}"] = value

            visible_injuries = None
            if pd.notna(decision_at):
                visible_injuries = _injury_rows_asof(
                    injuries_by_game,
                    covered_injury_seasons,
                    int(game["season"]),
                    int(game["week"]),
                    team,
                    pd.Timestamp(decision_at),
                )
            if visible_injuries is not None and learned_availability_lookup is not None:
                visible_injuries = visible_injuries.copy()
                target_season = int(str(game["season"]))
                visible_injuries["_unavailability"] = [
                    learned_unavailability(
                        learned_availability_lookup,
                        target_season=target_season,
                        report_status=report,
                        practice_status=practice,
                        position=position,
                    )
                    for report, practice, position in zip(
                        visible_injuries["report_status"],
                        visible_injuries["practice_status"],
                        visible_injuries["position"],
                        strict=True,
                    )
                ]
            injury_values = _injury_features(visible_injuries, role_states[team])
            injury_values.update(
                _injury_value_features(
                    visible_injuries,
                    role_states[team],
                    player_value_states,
                    value_prior_snaps,
                    shrinkage_target=value_shrinkage_target,
                    channel_priors=channel_priors,
                )
            )
            if canonical_ratings is not None:
                injury_values.update(
                    _injury_participation_value_features(
                        visible_injuries,
                        role_states[team],
                        participation_ratings_by_season.get(int(game["season"])),
                    )
                )
            for metric, value in injury_values.items():
                result.at[index, f"{side}_{metric}"] = value
            if visible_injuries is not None and not visible_injuries.empty:
                observed_at_column = (
                    "effective_observed_at"
                    if "effective_observed_at" in visible_injuries.columns
                    else "date_modified"
                )
                latest_injury_row = visible_injuries.sort_values(observed_at_column).iloc[-1]
                proxy_count = int(
                    visible_injuries.get(
                        "observed_at_is_proxy", pd.Series(False, index=visible_injuries.index)
                    ).sum()
                )
                result.at[index, f"{side}_injury_observed_at_is_proxy"] = proxy_count > 0
                result.at[index, f"{side}_injury_proxy_row_count"] = proxy_count
                result.at[index, f"{side}_injury_observed_at"] = latest_injury_row[
                    observed_at_column
                ]
                result.at[index, f"{side}_injury_observed_at_basis"] = (
                    latest_injury_row["observed_at_basis"]
                    if "observed_at_basis" in visible_injuries.columns
                    else "date_modified"
                )
            elif (
                pd.notna(injury_snapshot_instant)
                and pd.notna(decision_at)
                and injury_snapshot_instant <= pd.Timestamp(decision_at)
            ):
                result.at[index, f"{side}_injury_observed_at"] = injury_snapshot_instant
                result.at[index, f"{side}_injury_observed_at_basis"] = "snapshot_captured_at"

            starter = latest_qb_appearance.get(team)
            listed_out = _qb_ids_listed_out(visible_injuries)
            if starter is not None and str(starter["player_id"]) in listed_out:
                for candidate_id in latest_qb_order.get(team, ()):
                    if candidate_id not in listed_out:
                        starter = pd.Series({"player_id": candidate_id})
                        break
            if pd.notna(decision_at) and team in depth_qbs_by_team:
                depth_visible = depth_qbs_by_team[team]
                depth_visible = depth_visible.loc[
                    depth_visible["observed_at_utc"] <= pd.Timestamp(decision_at)
                ]
                if not depth_visible.empty:
                    newest_depth = depth_visible.loc[
                        depth_visible["observed_at_utc"].eq(
                            depth_visible["observed_at_utc"].iloc[0]
                        )
                    ]
                    eligible_depth = newest_depth.loc[
                        ~newest_depth["gsis_id"].astype(str).isin(listed_out)
                    ]
                    depth_row = (newest_depth if eligible_depth.empty else eligible_depth).iloc[0]
                    starter = pd.Series({"player_id": str(depth_row["gsis_id"])})
            if starter is not None:
                player_id = str(starter["player_id"])
                result.at[index, f"{side}_projected_qb_id"] = player_id
                qb_state = _latest_qb_state(qb_histories, player_id, pd.Timestamp(game["gameday"]))
                debut_epa, debut_cpoe = debut_qb_fill.get(int(game["season"]), (math.nan, math.nan))
                starter_epa = debut_epa
                starter_cpoe = debut_cpoe
                experience = 0.0
                if qb_state is not None:
                    experience = float(qb_state["career_dropbacks"])
                    if pd.notna(qb_state["state_qb_epa_per_dropback"]):
                        starter_epa = float(qb_state["state_qb_epa_per_dropback"])
                    if pd.notna(qb_state["state_qb_cpoe"]):
                        starter_cpoe = float(qb_state["state_qb_cpoe"])
                unavailable = 0.0
                if visible_injuries is not None and not visible_injuries.empty:
                    match = visible_injuries.loc[visible_injuries["gsis_id"].eq(player_id)]
                    if not match.empty:
                        row = match.iloc[-1]
                        unavailable = _injury_unavailability(row)
                start_probability = 1.0 - unavailable if np.isfinite(unavailable) else math.nan
                expected_epa = (
                    start_probability * starter_epa
                    + (1.0 - start_probability) * _REPLACEMENT_QB_EPA
                    if np.isfinite(start_probability)
                    else math.nan
                )
                result.at[index, f"{side}_qb_expected_epa_per_dropback"] = expected_epa
                result.at[index, f"{side}_qb_starter_epa_per_dropback"] = starter_epa
                result.at[index, f"{side}_qb_starter_cpoe"] = starter_cpoe
                result.at[index, f"{side}_qb_start_probability"] = start_probability
                result.at[index, f"{side}_qb_starter_experience_log"] = math.log1p(experience)

        for metric in feature_metrics:
            home_value: Any = result.at[index, f"home_{metric}"]
            away_value: Any = result.at[index, f"away_{metric}"]
            if metric in (
                *PLAYER_INJURY_STATE_METRICS,
                *PLAYER_VALUE_STATE_METRICS,
                *PLAYER_PARTICIPATION_STATE_METRICS,
            ) and (pd.isna(home_value) or pd.isna(away_value)):
                result.at[index, f"diff_{metric}"] = 0.0
            else:
                result.at[index, f"diff_{metric}"] = float(home_value) - float(away_value)

        for side in ("home", "away"):
            team = str(game[f"{side}_team"])
            lineup = snap_games.get((str(game["game_id"]), team))
            if lineup is not None:
                prior_lineups[team].append(lineup)
                for gsis_id, offense, defense, special, position_group in lineup.roles:
                    if gsis_id is None:
                        continue
                    state = role_states[team].setdefault(gsis_id, {})
                    for share_column, value in (
                        ("offense_pct", offense),
                        ("defense_pct", defense),
                        ("st_pct", special),
                    ):
                        previous_value = state.get(share_column)
                        state[share_column] = (
                            value
                            if previous_value is None
                            else alpha * value + (1.0 - alpha) * float(previous_value)
                        )
                    state["position_group"] = position_group
            value_rows = snap_value_games.get((str(game["game_id"]), team))
            if value_rows is not None and not canonical_stats.empty:
                for snap in value_rows.itertuples(index=False):
                    raw_player_id: Any = snap.gsis_id
                    if pd.isna(raw_player_id):
                        continue
                    player_id = str(raw_player_id)
                    stats = player_stats_rows.get((str(game["game_id"]), team, player_id))
                    skill_epa = 0.0
                    defense_disruption = 0.0
                    if stats is not None:
                        if str(snap.position).upper() != "QB":
                            skill_epa = float(str(stats["rushing_epa"])) + float(
                                str(stats["receiving_epa"])
                            )
                        defense_disruption = sum(
                            weight * float(str(stats[column]))
                            for column, weight in _DEFENSE_DISRUPTION_WEIGHTS
                        )
                    value_state = player_value_states.setdefault(player_id, {})
                    _update_player_value_state(
                        value_state,
                        skill_epa=skill_epa,
                        offense_snaps=float(str(snap.offense_snaps)),
                        defense_disruption=defense_disruption,
                        defense_snaps=float(str(snap.defense_snaps)),
                        alpha=value_alpha,
                    )
            appearances = qb_appearances.get((str(game["game_id"]), team))
            if appearances is not None and not appearances.empty:
                latest_qb_appearance[team] = appearances.iloc[0]
                latest_qb_order[team] = tuple(appearances["player_id"].astype(str))

    for metric in feature_metrics:
        for side in ("home", "away"):
            result[f"{side}_{metric}"] = pd.to_numeric(result[f"{side}_{metric}"], errors="coerce")
        result[f"diff_{metric}"] = pd.to_numeric(result[f"diff_{metric}"], errors="coerce")
    result["player_feature_version"] = (
        PLAYER_AVAILABILITY_FEATURE_VERSION
        if canonical_availability is not None
        else (
            PLAYER_PARTICIPATION_FEATURE_VERSION
            if canonical_ratings is not None
            else PLAYER_FEATURE_VERSION
        )
    )
    if value_shrinkage_target == "position_prior":
        result["player_feature_version"] = result["player_feature_version"] + "-js-prior"
    proxy_columns = [f"{side}_injury_proxy_row_count" for side in ("home", "away")]
    proxy_counts = result.groupby(["season", "week"])[proxy_columns].sum().reset_index()
    result.attrs["injury_proxy_provenance"] = [
        {
            "season": int(row["season"]),
            "week": int(row["week"]),
            "proxy_rows": int(row[proxy_columns].sum()),
        }
        for _, row in proxy_counts.iterrows()
    ]
    return result.replace([np.inf, -np.inf], np.nan)


def injury_missing_coverage(enriched: pd.DataFrame) -> dict[str, Any]:

    missing = (
        enriched["home_injury_observed_at"].isna() & enriched["away_injury_observed_at"].isna()
    )
    per_season = missing.groupby(enriched["season"]).mean()
    seasons_all_missing = sorted(
        int(str(season)) for season, rate in per_season.items() if rate >= 1.0
    )
    return {
        "injury_games_all_missing": int(missing.sum()),
        "injury_seasons_all_missing": seasons_all_missing,
    }
