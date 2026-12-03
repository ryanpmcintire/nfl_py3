from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from nfl_ats.board_content import _record_text

RELOCATED_TEAM_CODES = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
RECORD_SEPARATOR = " · "
DECISION_COLUMNS = {
    "season",
    "week",
    "pick_side",
    "home_team",
    "away_team",
    "game_id",
    "decision_home_spread",
}
TALLY_KINDS = ("games", "picked", "line")

TeamRecordLine = tuple[str, str, str, str]


def _team(code: object) -> str:
    text = str(code)
    return RELOCATED_TEAM_CODES.get(text, text)


def _season_tallies(
    decisions: pd.DataFrame, outcomes: pd.DataFrame, *, season: int, week: int
) -> dict[str, dict[str, list[int]]]:
    if decisions.empty or outcomes.empty or not DECISION_COLUMNS.issubset(decisions.columns):
        return {}
    seasons = pd.to_numeric(decisions["season"], errors="coerce")
    weeks = pd.to_numeric(decisions["week"], errors="coerce")
    prior = decisions.loc[seasons.eq(season) & weeks.lt(week)]
    if prior.empty:
        return {}
    merged = prior.merge(
        outcomes[["game_id", "result"]], on="game_id", how="left", suffixes=("", "_outcome")
    )
    margin = pd.to_numeric(merged["result"], errors="coerce") - pd.to_numeric(
        merged["decision_home_spread"], errors="coerce"
    )
    tallies: dict[str, dict[str, list[int]]] = {}

    def tally(team: str, kind: str, slot: int) -> None:
        counts = tallies.setdefault(team, {name: [0, 0, 0] for name in TALLY_KINDS})
        counts[kind][slot] += 1

    for (_, row), settle in zip(merged.iterrows(), margin, strict=True):
        if pd.isna(settle):
            continue
        pick_home = str(row["pick_side"]) == "HOME"
        home, away = _team(row["home_team"]), _team(row["away_team"])
        picked, other = (home, away) if pick_home else (away, home)
        if settle == 0.0:
            for team in (picked, other):
                tally(team, "games", 2)
                tally(team, "line", 2)
            tally(picked, "picked", 2)
            continue
        slot = 0 if (settle > 0.0) == pick_home else 1
        for team in (picked, other):
            tally(team, "games", slot)
        tally(picked, "picked", slot)
        tally(picked, "line", slot)
        tally(other, "line", 1 - slot)
    return tallies


def _line(team: str, tallies: Mapping[str, Mapping[str, list[int]]]) -> TeamRecordLine:
    counts = tallies.get(team, {name: [0, 0, 0] for name in TALLY_KINDS})
    return (
        team,
        _record_text(*counts["games"]),
        _record_text(*counts["picked"]),
        _record_text(*counts["line"]),
    )


def build_team_record_lines(
    artifacts_root: Path,
    decisions: pd.DataFrame,
    outcomes: pd.DataFrame,
    *,
    season: int,
    week: int,
    picks: Mapping[str, tuple[str, str]],
) -> dict[str, tuple[TeamRecordLine, ...]]:
    tallies = _season_tallies(decisions, outcomes, season=season, week=week)
    if not tallies:
        return {}
    return {
        game_id: tuple(_line(_team(team), tallies) for team in teams)
        for game_id, teams in picks.items()
    }


def team_record_text(lines: tuple[TeamRecordLine, ...]) -> str:
    return RECORD_SEPARATOR.join(
        f"{team} in games {games}, on them {picked}, vs line {line}"
        for team, games, picked, line in lines
    )
