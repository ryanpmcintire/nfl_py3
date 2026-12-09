from __future__ import annotations

import json
import shutil
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from nfl_ats.constants import SCHEDULE_REQUIRED_COLUMNS, TEAM_STATS_REQUIRED_COLUMNS
from nfl_ats.io import atomic_json
from nfl_ats.snapshots import (
    Snapshot,
    latest_snapshot,
    load_verified_snapshot,
    snapshot_from_root,
    utc_snapshot_id,
    write_snapshot,
)

TEAM_STATS_KEY = ("game_id", "team")


class DataContractError(ValueError):
    pass


def require_columns(frame: pd.DataFrame, required: Iterable[str], dataset: str) -> None:
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise DataContractError(f"{dataset} is missing required columns: {', '.join(missing)}")


def validate_schedules(frame: pd.DataFrame) -> None:
    require_columns(frame, SCHEDULE_REQUIRED_COLUMNS, "schedules")
    if frame["game_id"].isna().any():
        raise DataContractError("schedules contains null game_id values")
    duplicates = frame.loc[frame["game_id"].duplicated(), "game_id"].unique()
    if len(duplicates):
        raise DataContractError(f"schedules contains duplicate game_id values: {duplicates[:5]}")
    same_team = frame["home_team"].eq(frame["away_team"])
    if same_team.any():
        raise DataContractError("schedules contains a game with identical home and away teams")


def validate_team_stats(frame: pd.DataFrame) -> None:
    require_columns(frame, TEAM_STATS_REQUIRED_COLUMNS, "team_stats")
    key_columns = ["game_id", "team"]
    if frame[key_columns].isna().any(axis=None):
        raise DataContractError("team_stats contains null game_id or team values")
    duplicates = frame.duplicated(key_columns)
    if duplicates.any():
        raise DataContractError("team_stats contains duplicate game_id/team rows")


def _to_pandas(frame: Any) -> pd.DataFrame:
    if isinstance(frame, pd.DataFrame):
        return frame.copy()
    if hasattr(frame, "to_pandas"):
        converted = frame.to_pandas()
        if isinstance(converted, pd.DataFrame):
            return converted
    raise TypeError(f"Unsupported dataframe type: {type(frame)!r}")


def _team_stats_keys(frame: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(frame[list(TEAM_STATS_KEY)].astype(str))


def _season_rows(frame: pd.DataFrame, seasons: Iterable[int]) -> pd.DataFrame:
    return frame.loc[frame["season"].astype(int).isin(list(seasons)).to_numpy()]


def _changed_cells(
    upstream: pd.DataFrame,
    reference: pd.DataFrame,
    keys: pd.MultiIndex,
) -> tuple[dict[str, int], int]:
    left = upstream.set_axis(_team_stats_keys(upstream), axis=0).reindex(keys)
    right = reference.set_axis(_team_stats_keys(reference), axis=0).reindex(keys)
    changed_rows = pd.Series(False, index=keys)
    counts: dict[str, int] = {}
    for column in upstream.columns:
        if column in TEAM_STATS_KEY or column not in reference.columns:
            continue
        values, baseline = left[column], right[column]
        same = values.eq(baseline).fillna(False).astype(bool) | (values.isna() & baseline.isna())
        changed = ~same
        if changed.any():
            counts[str(column)] = int(changed.sum())
            changed_rows |= changed
    return dict(sorted(counts.items())), int(changed_rows.sum())


def carry_team_stats_history(
    download: pd.DataFrame,
    *,
    team_stat_seasons: Sequence[int],
    baseline: pd.DataFrame | None,
    baseline_snapshot_id: str | None,
    previous: pd.DataFrame | None = None,
    previous_snapshot_id: str | None = None,
    adopt_upstream: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:

    validate_team_stats(download)
    if download.empty:
        raise DataContractError("team_stats download returned no rows")
    download = download.reset_index(drop=True)
    seasons = download["season"].astype(int)
    current_season = int(seasons.max())
    completed_seasons = sorted(
        {int(season) for season in team_stat_seasons if int(season) < current_season}
        | {int(season) for season in seasons[seasons.lt(current_season)].unique()}
    )
    completed = seasons.lt(current_season).to_numpy()
    upstream_history = download.loc[completed]
    upstream_current = download.loc[~completed]
    record: dict[str, Any] = {
        "baseline_snapshot_id": baseline_snapshot_id,
        "previous_snapshot_id": previous_snapshot_id,
        "current_season": current_season,
        "completed_seasons": completed_seasons,
        "completed_rows": len(upstream_history),
    }
    result = download
    if baseline is None:
        record["history"] = "downloaded_no_baseline"
    else:
        validate_team_stats(baseline)
        baseline_history = _season_rows(baseline, completed_seasons)
        upstream_keys = _team_stats_keys(upstream_history)
        baseline_keys = _team_stats_keys(baseline_history)
        upstream_only = upstream_keys.difference(baseline_keys)
        baseline_only = baseline_keys.difference(upstream_keys)
        columns_upstream_only = sorted(set(download.columns) - set(baseline.columns))
        columns_baseline_only = sorted(set(baseline.columns) - set(download.columns))
        shared = upstream_keys[upstream_keys.isin(baseline_keys)]
        by_column, rows = _changed_cells(upstream_history, baseline_history, shared)
        record.update(
            {
                "history": "adopted_upstream" if adopt_upstream else "carried_from_baseline",
                "completed_rows_upstream_only": len(upstream_only),
                "completed_rows_baseline_only": len(baseline_only),
                "columns_upstream_only": columns_upstream_only,
                "columns_baseline_only": columns_baseline_only,
                "completed_rows_upstream_differs": rows,
                "completed_upstream_differs_by_column": by_column,
            }
        )
        if not adopt_upstream:
            if len(upstream_only) or len(baseline_only):
                raise DataContractError(
                    "team_stats completed-season rows differ from baseline "
                    f"{baseline_snapshot_id}: {len(upstream_only)} only upstream "
                    f"{list(upstream_only[:5])}, "
                    f"{len(baseline_only)} only in the baseline {list(baseline_only[:5])}; "
                    "name a matching baseline or adopt the upstream history explicitly"
                )
            if columns_upstream_only or columns_baseline_only:
                raise DataContractError(
                    f"team_stats columns differ from baseline {baseline_snapshot_id}: "
                    f"only upstream {columns_upstream_only}, "
                    f"only in the baseline {columns_baseline_only}; "
                    "name a matching baseline or adopt the upstream history explicitly"
                )
            carried = (
                baseline_history.set_axis(baseline_keys, axis=0)
                .reindex(upstream_keys)
                .set_axis(upstream_history.index, axis=0)
            )
            result = pd.concat([carried[list(download.columns)], upstream_current]).reindex(
                download.index
            )
    if previous is not None:
        previous_current = _season_rows(previous, [current_season])
        current_keys = _team_stats_keys(upstream_current)
        shared_current = current_keys[current_keys.isin(_team_stats_keys(previous_current))]
        by_column, rows = _changed_cells(upstream_current, previous_current, shared_current)
        record.update(
            {
                "current_rows_compared": len(shared_current),
                "current_rows_new": len(current_keys) - len(shared_current),
                "current_rows_changed": rows,
                "current_changed_by_column": by_column,
            }
        )
    return result, record


def team_stats_history_line(record: dict[str, Any]) -> str | None:

    differing = int(record.get("completed_rows_upstream_differs", 0))
    upstream_only = int(record.get("completed_rows_upstream_only", 0))
    baseline_only = int(record.get("completed_rows_baseline_only", 0))
    if not (differing or upstream_only or baseline_only):
        return None
    by_column = dict(record.get("completed_upstream_differs_by_column", {}))
    columns = ", ".join(
        f"{column} {count}"
        for column, count in sorted(by_column.items(), key=lambda item: (-int(item[1]), item[0]))
    )
    return (
        f"team_stats history {record.get('history')}: upstream differs from baseline "
        f"{record.get('baseline_snapshot_id')} on {differing} of {record.get('completed_rows')} "
        f"completed-season rows ({upstream_only} rows only upstream, {baseline_only} only in "
        f"the baseline); columns: {columns or 'none'}"
    )


def _previous_snapshot(raw_root: Path) -> Snapshot | None:
    try:
        return latest_snapshot(raw_root)
    except FileNotFoundError:
        return None


def fetch_nflverse(
    seasons: list[int],
    raw_root: Path,
    team_stat_seasons: list[int] | None = None,
    *,
    team_stats_history_from: str | None = None,
    adopt_upstream_team_stats_history: bool = False,
) -> Snapshot:

    if not seasons:
        raise ValueError("At least one season is required")
    if seasons != sorted(set(seasons)):
        raise ValueError("Seasons must be unique and sorted")
    resolved_team_stat_seasons = seasons if team_stat_seasons is None else team_stat_seasons
    if not resolved_team_stat_seasons:
        raise ValueError("At least one team-stat season is required")
    if resolved_team_stat_seasons != sorted(set(resolved_team_stat_seasons)):
        raise ValueError("Team-stat seasons must be unique and sorted")
    if not set(resolved_team_stat_seasons).issubset(seasons):
        raise ValueError("Team-stat seasons must be included in schedule seasons")

    previous = _previous_snapshot(raw_root)
    baseline = (
        previous
        if team_stats_history_from is None
        else snapshot_from_root(raw_root / team_stats_history_from)
    )
    baseline_stats = None if baseline is None else load_verified_snapshot(baseline)[1]
    if previous is None:
        previous_stats = None
    elif baseline is not None and previous.snapshot_id == baseline.snapshot_id:
        previous_stats = baseline_stats
    else:
        previous_stats = load_verified_snapshot(previous)[1]

    import nflreadpy as nfl

    schedules = _to_pandas(nfl.load_schedules(seasons=seasons))
    team_stats = _to_pandas(
        nfl.load_team_stats(seasons=resolved_team_stat_seasons, summary_level="week")
    )
    validate_schedules(schedules)
    validate_team_stats(team_stats)
    team_stats, history = carry_team_stats_history(
        team_stats,
        team_stat_seasons=resolved_team_stat_seasons,
        baseline=baseline_stats,
        baseline_snapshot_id=None if baseline is None else baseline.snapshot_id,
        previous=previous_stats,
        previous_snapshot_id=None if previous is None else previous.snapshot_id,
        adopt_upstream=adopt_upstream_team_stats_history,
    )
    validate_team_stats(team_stats)

    identifier = utc_snapshot_id()
    staging_root = (raw_root.parent / ".staging").resolve()
    destination = staging_root / identifier
    final_destination = raw_root / identifier
    if destination.exists() or final_destination.exists():
        raise FileExistsError(f"Snapshot already exists: {final_destination}")
    try:
        staged = write_snapshot(
            schedules,
            team_stats,
            seasons,
            staging_root,
            identifier,
            team_stat_seasons=resolved_team_stat_seasons,
        )
        manifest = json.loads(staged.manifest_path.read_text(encoding="utf-8"))
        manifest["team_stats_history"] = history
        atomic_json(manifest, staged.manifest_path)
        raw_root.mkdir(parents=True, exist_ok=True)
        destination.replace(final_destination)
    except Exception as error:
        if destination.exists():
            cleanup_target = destination.resolve()
            if cleanup_target.parent != staging_root:
                raise RuntimeError(
                    f"Refusing to remove unexpected path: {cleanup_target}"
                ) from error
            shutil.rmtree(cleanup_target)
        raise
    return snapshot_from_root(final_destination)


def check_nflverse_contract(schedule_season: int, stats_season: int) -> dict[str, Any]:

    import nflreadpy as nfl

    schedules = _to_pandas(nfl.load_schedules(seasons=[schedule_season]))
    team_stats = _to_pandas(nfl.load_team_stats(seasons=[stats_season], summary_level="week"))
    validate_schedules(schedules)
    validate_team_stats(team_stats)
    if schedules.empty:
        raise DataContractError(f"schedules returned no rows for {schedule_season}")
    if team_stats.empty:
        raise DataContractError(f"team_stats returned no rows for {stats_season}")
    return {
        "checked_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "schedule_season": schedule_season,
        "schedule_rows": len(schedules),
        "stats_season": stats_season,
        "team_stat_rows": len(team_stats),
        "required_schedule_columns": list(SCHEDULE_REQUIRED_COLUMNS),
        "required_team_stat_columns": list(TEAM_STATS_REQUIRED_COLUMNS),
    }
