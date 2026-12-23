from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nfl_ats.data import DataContractError
from nfl_ats.market_data import NFL_TEAM_NAMES
from nfl_ats.pick_probability import (
    CONSENSUS_BOOKS_COLUMN,
    CONSENSUS_GAP_COLUMN,
    CONSENSUS_POLICY,
    MOVE_AVAILABLE_COLUMN,
    MOVE_COLUMN,
    PickProbabilityModel,
)
from nfl_ats.provenance import sha256_file
from nfl_ats.sharp_book_movement_features import LEADER_BOOKS
from nfl_ats.splash_lines import load_splash_capture, splash_decision_lines

POINTER = "active_ats_consensus.json"
EASTERN = "America/New_York"


def _time(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise DataContractError("A timezone-aware pregame timestamp is required")
    return stamp.tz_convert("UTC")


def _read(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8-sig")))


def _calibration(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key != "held_members"}


def release(root: Path, base: PickProbabilityModel) -> dict[str, Any] | None:
    pointer = root / POINTER
    if not pointer.is_file():
        return None
    link = _read(pointer)
    directory = (root / link["artifact"]).resolve()
    if not directory.is_relative_to((root / "consensus_serving").resolve()):
        raise DataContractError("Invalid consensus release path")
    path = directory / "release.json"
    if sha256_file(path) != link["sha256"]:
        raise DataContractError("Consensus release changed after activation")
    payload = _read(path)
    if (
        _calibration(payload["reference"]) != _calibration(base.to_dict())
        or payload["model"]["policy"] != CONSENSUS_POLICY
    ):
        raise DataContractError("Active calibration and consensus release differ")
    payload["artifact"] = link["artifact"]
    return payload


def _book_lines(
    data_root: Path,
    games: pd.DataFrame,
    books: set[str],
    start: pd.Timestamp,
    as_of: pd.Timestamp,
) -> dict[str, dict[str, float]]:
    pairs = {(str(r.home_team), str(r.away_team)): str(r.Index) for r in games.itertuples()}
    if len(pairs) != len(games) or not games.index.is_unique:
        raise DataContractError("Ambiguous consensus matchups")
    earliest = games.kickoff.to_dict()
    rows: dict[str, list[tuple[pd.Timestamp, str, float]]] = {g: [] for g in games.index}
    for path in (data_root / "market/raw").glob("*-odds-gap-private/response.json"):
        if path.parent.name[:8] < start.strftime("%Y%m%d"):
            continue
        manifest = _read(path.with_name("manifest.json"))
        at = _time(manifest["observed_at_utc"])
        if not start <= at <= as_of:
            continue
        if (
            manifest["provider"] != "the_odds_gap_lineshop_private"
            or manifest["capture_kind"] != "live"
            or sha256_file(path) != manifest["files"]["response.json"]["sha256"]
        ):
            raise DataContractError("Invalid consensus snapshot")
        data = _read(path)
        scan = _time(data["last_updated"])
        if scan != _time(manifest["source_scan_at_utc"]) or scan > at:
            raise DataContractError("Invalid consensus scan time")
        if scan < start:
            continue
        for event in data["games"]:
            if event.get("sport") != "americanfootball_nfl":
                continue
            game = pairs.get(
                (NFL_TEAM_NAMES.get(event["home"], ""), NFL_TEAM_NAMES.get(event["away"], ""))
            )
            if game is None or at >= _time(games.at[game, "deadline"]):
                continue
            kickoff = _time(event["commence_time"])
            earliest[game] = min(earliest[game], kickoff)
            if kickoff != games.at[game, "kickoff"]:
                continue
            for book, quote in ((event.get("spread_data") or {}).get("all_books") or {}).items():
                if book not in books or not isinstance(quote, dict):
                    continue
                try:
                    home, away = float(quote["home_line"]), float(quote["away_line"])
                except (TypeError, ValueError, KeyError):
                    continue
                if home != -away or not np.isfinite(home):
                    raise DataContractError("Inconsistent home and away consensus quotes")
                rows[game].append((at, book, -home))
    result: dict[str, dict[str, float]] = {}
    for game, history in rows.items():
        latest: dict[str, tuple[pd.Timestamp, float]] = {}
        for at, book, line in sorted(history):
            if at >= earliest[game]:
                continue
            if book in latest and latest[book][0] == at and latest[book][1] != line:
                raise DataContractError("Conflicting spreads for one book at the same time")
            latest[book] = at, line
        if earliest[game] < games.at[game, "deadline"]:
            continue
        if set(latest) - set(LEADER_BOOKS):
            result[game] = {book: item[1] for book, item in latest.items()}
    return result


def consensus_window(
    predictions: pd.DataFrame, payload: dict[str, Any], now: datetime | None
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    from nfl_ats.pick_refresh import sunday_pick_lock

    as_of = _time(now if now is not None else datetime.now(UTC))
    sunday = sunday_pick_lock(predictions.kickoff).tz_convert(EASTERN).normalize()
    start = (sunday - pd.Timedelta(days=6)).tz_convert("UTC")
    deadline = (sunday + pd.Timedelta(payload["sunday_cutoff"])).tz_convert("UTC")
    return start, deadline, as_of


def apply_consensus(
    predictions: pd.DataFrame,
    data_root: Path,
    base: PickProbabilityModel,
    move: pd.DataFrame,
    payload: dict[str, Any],
    window: tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp],
) -> tuple[PickProbabilityModel, pd.DataFrame]:
    start, deadline, as_of = window
    if predictions.week.nunique() != 1 or predictions.season.nunique() != 1:
        raise DataContractError("A consensus card must belong to one week")
    season = int(predictions.season.iloc[0])
    activated = _time(payload["activated_at"])
    if season <= max(base.fitted_seasons) or as_of < activated:
        return base, move
    release_week = start <= activated < deadline
    pool = load_splash_capture(data_root, season, int(predictions.week.iloc[0]))
    if pool is None or not start <= _time(pool.captured_at_et) <= as_of:
        if release_week:
            raise DataContractError("Missing verified pool lines for the activated consensus card")
        return base, move
    openers = splash_decision_lines(pool)
    games = predictions.set_index("game_id").copy()
    games["kickoff"] = pd.to_datetime(games.kickoff, utc=True, errors="raise")
    games["deadline"] = games.kickoff.where(games.kickoff.lt(deadline), deadline)
    games = games.loc[games.deadline.gt(max(activated, _time(pool.captured_at_et)))]
    if games.empty:
        return base, move
    if not games.spread_line.eq(games.index.to_series().map(openers)).all():
        raise DataContractError("Consensus requires the actual pool opener")
    lines = _book_lines(data_root, games, set(payload["books"]), start, min(deadline, as_of))
    gap = {}
    for r in move.itertuples(index=False):
        game_id = str(r.game_id)
        if game_id in lines and getattr(r, MOVE_AVAILABLE_COLUMN) == 1:
            median = np.median(list(lines[game_id].values()))
            gap[game_id] = float(median - openers[game_id] - getattr(r, MOVE_COLUMN))
    if release_week and set(gap) != set(games.index):
        raise DataContractError("The activated consensus card lost verified market coverage")
    if not gap:
        return base, move
    augmented = move.copy()
    augmented[CONSENSUS_GAP_COLUMN] = augmented.game_id.map(gap)
    augmented[CONSENSUS_BOOKS_COLUMN] = augmented.game_id.map(
        {k: len(v) for k, v in lines.items()}
    ).fillna(0)
    model = PickProbabilityModel.from_dict(payload["model"], artifact=payload["artifact"])
    return replace(model, reference=base), augmented
