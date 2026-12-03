from __future__ import annotations

import html
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nfl_ats.board_content import (
    BoardContent,
    HeadlineStats,
    LinkPreview,
    NumberProvenanceError,
    TickerChrome,
    _load_game_outcomes,
    count_noun,
    load_board_content,
    verify_number_provenance,
)
from nfl_ats.board_swing import load_game_plays, swing_text
from nfl_ats.clv import live_close_reference
from nfl_ats.dashboard import findings_content as fc
from nfl_ats.data import DataContractError
from nfl_ats.findings_registry import (
    RecentActivityEntry,
    RecentRegistryActivity,
    RegistryEntry,
    WatchingLead,
    load_all_entries,
    load_rotation_registry,
    load_weak_signal_registry,
    recent_registry_activity,
    top_open_leads,
    validate_curation,
)
from nfl_ats.model_explanation import FamilyExplanation, load_model_explanation
from nfl_ats.model_ledger import (
    STATUS_BADGE_PROMOTED,
    LedgerRow,
    build_model_ledger,
    validate_ledger,
)
from nfl_ats.model_weak_spots import (
    HomeCorrection,
    SeasonTiming,
    WeakSpots,
    build_home_correction,
    build_season_timing,
    build_weak_spots,
)
from nfl_ats.paired_prospective import (
    PAIRED_METRIC,
    paired_decision_rows,
    paired_decisions_fingerprint,
)
from nfl_ats.pool_hook import POOL_OFFSET, is_whole, tuesday_market_lines
from nfl_ats.prospective_scoring import (
    CLOSE_GRADE,
    DECISION_GRADE,
    load_challenger_decisions,
    settle_prospective_picks,
)
from nfl_ats.public_board import (
    OpenerEvaluationArtifacts,
    find_matching_opener_evaluation,
    humanize_identifier,
    load_opener_evaluation_artifacts,
    load_prospective_challengers,
    load_public_board_artifacts,
)
from nfl_ats.published_picks import FrozenPick, frozen_picks
from nfl_ats.reporting import artifact_directories, read_json
from nfl_ats.signal_atlas import load_signal_atlas
from nfl_ats.signal_ledger import build_ledger_rows
from nfl_ats.weak_signals import default_registry_path, merged_registry_file


def _default_data_root() -> Path:

    import os

    return Path(os.environ.get("NFL_ATS_DATA_DIR", "data"))


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(number) else number


def _generated_at_text(generated_at: datetime) -> str:
    return generated_at.strftime("%Y-%m-%d %H:%M:%S UTC")


_STAMP_SUFFIX_RE = re.compile(r"\s*\d{8}T\d{6}(?:\d{6})?Z\s*$")


_EMBEDDED_STAMP_RE = re.compile(r"(\d{4})(\d{2})(\d{2})T\d{6}(?:\d{6})?Z")


def _artifact_directory_date_text(directory_name: str) -> str:

    match = _EMBEDDED_STAMP_RE.search(directory_name)
    if match is not None:
        year, month, day = match.groups()
        return f"{year}-{month}-{day}"
    return directory_name


def _number_provenance_rows(
    artifacts_root: Path, active: Mapping[str, Any]
) -> tuple[tuple[NumberProvenanceRow, ...], str | None]:

    model_text = (
        f"{humanize_identifier(str(active.get('feature_profile') or 'unknown'))} "
        f"({humanize_identifier(str(active.get('method') or 'unknown'))})"
    )
    try:
        entries = verify_number_provenance(artifacts_root)
    except NumberProvenanceError:
        return (), "The current model's archive scores have not all been verified yet."
    rows = tuple(
        NumberProvenanceRow(
            label=entry.label,
            artifact_kind=_STAMP_SUFFIX_RE.sub("", entry.detail).strip(),
            date_text=_artifact_directory_date_text(Path(entry.source).name),
            model_text=model_text,
        )
        for entry in entries
    )
    return rows, None


@dataclass(frozen=True)
class LedgerEvidenceItem:
    registry_key: str
    probability_positive: float | None
    classification: str | None


@dataclass(frozen=True)
class ModelLedgerRowView:
    arm_id: str
    display_name: str
    status_badge: str
    is_promoted: bool
    games: int | None
    accuracy: float | None
    interval_low: float | None
    interval_high: float | None
    interval_unit: str
    grade: str
    summary_sentence: str
    own_probability_positive: float | None
    evidence: tuple[LedgerEvidenceItem, ...]
    agreement_text: str | None
    artifact_ref: str | None
    season_record_text: str | None = None


@dataclass(frozen=True)
class FamilyWeightRow:
    label: str
    margin_share: float
    spread_share: float
    weight_in_spread: float
    stability_word: str
    stability_detail: str
    classification: str
    caption: str


@dataclass(frozen=True)
class GradingRuleView:
    protocol_opener: float | None
    protocol_close: float | None
    production_opener: float | None
    production_close: float | None


@dataclass(frozen=True)
class SeasonRowView:
    season: str
    games: int | None
    opener_accuracy: float
    close_accuracy: float | None


@dataclass(frozen=True)
class ModelPageContent:
    generated_at_text: str

    headline: HeadlineStats
    ceiling_text: str
    ladder_rungs: tuple[str, ...]
    grading: GradingRuleView
    long_run_games: int | None
    long_run_correct: int | None
    long_run_range: tuple[float, float] | None

    seasons: tuple[SeasonRowView, ...]
    seasons_above_coin_flip: int
    seasons_even: tuple[str, ...]
    seasons_below: tuple[tuple[str, float], ...]

    ledger_available: bool
    ledger_error: str | None
    rows: tuple[ModelLedgerRowView, ...]
    graded_rows: tuple[ModelLedgerRowView, ...]
    waiting_rows: tuple[ModelLedgerRowView, ...]
    explanation_available: bool
    run_directory: str | None
    feature_profile: str | None
    matches_active_feature_table: bool | None
    families: tuple[FamilyWeightRow, ...]
    ticker_chrome: TickerChrome
    link_preview: LinkPreview
    number_provenance: tuple[NumberProvenanceRow, ...]
    number_provenance_note: str | None
    weak_spots: WeakSpots = field(default_factory=WeakSpots)


@dataclass(frozen=True)
class NumberProvenanceRow:
    label: str
    artifact_kind: str
    date_text: str
    model_text: str


@dataclass(frozen=True)
class HistoryPickRow:
    game_id: str
    season: int | None
    week: int | None
    away_team: str
    home_team: str
    pick_side: str
    decision_home_spread: float | None
    confidence: float | None
    model_id: str | None
    best_pick: bool
    status: str
    correct: bool | None
    score_text: str | None
    close_status: str = "pending"
    close_correct: bool | None = None
    close_home_spread: float | None = None
    swing_text: str = ""

    @property
    def pick_team(self) -> str:
        if self.pick_side == "HOME":
            return self.home_team
        if self.pick_side == "AWAY":
            return self.away_team
        return self.pick_side

    @property
    def pick_line_text(self) -> str:
        if self.decision_home_spread is None:
            return "--"
        line = -self.decision_home_spread if self.pick_side == "HOME" else self.decision_home_spread
        return "PK" if line == 0.0 else f"{line:+g}"

    @property
    def close_line_text(self) -> str:
        if self.close_home_spread is None:
            return "--"
        line = -self.close_home_spread if self.pick_side == "HOME" else self.close_home_spread
        return "PK" if line == 0.0 else f"{line:+g}"

    @property
    def close_outcome_text(self) -> str:
        if self.status not in {"settled", "push"}:
            return "--"
        if self.close_status == "push":
            return "Push at the close"
        if self.close_status == "settled":
            return "Also covered the close" if self.close_correct else "Missed the close"
        return "No close line archived"


@dataclass(frozen=True)
class ChallengerAssessment:
    challenger_id: str
    display_name: str
    paired_games: int
    wins: int
    losses: int
    pushes: int
    pending: int
    accuracy: float | None
    delta_accuracy_points: float | None
    probability_positive: float | None
    interval_low: float | None
    interval_high: float | None
    grading_basis: str
    historical_evidence: bool = False


HISTORY_GRADE_CAPTION = (
    "Opener is the pool's own decision line, locked before kickoff; close is the market "
    "at its sharpest, right before kickoff. They differ because the market keeps moving "
    "after the pool's card locks. The pool settles picks at the OPENER -- that is this "
    "project's primary number; the close is shown alongside for context and never decides "
    "what gets played."
)

HISTORY_WEEK_REPLAY_CAPTION = (
    "Week by week: the weeks of finished seasons run the model again on the opening "
    "numbers those weeks really had, using only what was known before each week "
    "kicked off; weeks of the current season are the picks exactly as they were "
    "written down before kickoff."
)

ARCHIVE_OPENER_CORRECT_COLUMN = "correct_at_open_probability_rule"
ARCHIVE_CLOSE_CORRECT_COLUMN = "correct_at_close_probability_rule"

NO_OPENER_LINE_ARCHIVED_WEEK_NOTE = "No opener line archived for this week."
NO_CLOSE_LINE_ARCHIVED_WEEK_NOTE = "No close line archived for this week."
HISTORY_WEEK_NOT_SETTLED_NOTE = "Not yet settled -- these games have not finished."
NO_OPENER_LINE_ARCHIVED_SEASON_NOTE = (
    "No opener line archived for this season -- only the aggregate close-graded "
    "evaluation on The Model page covers it."
)


@dataclass(frozen=True)
class SeasonGradeRow:
    season_label: str
    games: int | None
    opener_accuracy: float | None
    close_accuracy: float | None
    note: str = ""

    @property
    def delta(self) -> float | None:
        if self.opener_accuracy is None or self.close_accuracy is None:
            return None
        return self.opener_accuracy - self.close_accuracy

    @property
    def opener_text(self) -> str:
        return f"{self.opener_accuracy:.1%}" if self.opener_accuracy is not None else "--"

    @property
    def close_text(self) -> str:
        return f"{self.close_accuracy:.1%}" if self.close_accuracy is not None else "--"

    @property
    def delta_text(self) -> str:
        delta = self.delta
        return f"{delta:+.1%}" if delta is not None else "--"


@dataclass(frozen=True)
class HistoryWeekGrade:
    season: int
    week: int
    picks: int
    opener_settled: int
    opener_wins: int
    opener_accuracy: float | None
    close_settled: int
    close_wins: int
    close_accuracy: float | None
    note: str = ""

    @property
    def delta(self) -> float | None:
        if self.opener_accuracy is None or self.close_accuracy is None:
            return None
        return self.opener_accuracy - self.close_accuracy

    @property
    def opener_record_text(self) -> str:
        if self.opener_accuracy is None:
            return "--"
        losses = self.opener_settled - self.opener_wins
        return f"{self.opener_wins}-{losses} ({self.opener_accuracy:.1%})"

    @property
    def close_record_text(self) -> str:
        if self.close_accuracy is None:
            return "--"
        losses = self.close_settled - self.close_wins
        return f"{self.close_wins}-{losses} ({self.close_accuracy:.1%})"

    @property
    def delta_text(self) -> str:
        delta = self.delta
        return f"{delta:+.1%}" if delta is not None else "--"


SEASON_SO_FAR_TITLE = "This season so far"

SEASON_SO_FAR_NOTHING_SETTLED = (
    "No game has finished yet this season, so there is nothing to grade. "
    "The record appears here as soon as the first game is final."
)

SEASON_SO_FAR_TIEBREAKER_NOT_RECORDED = (
    "No tiebreaker guess is on file for this week, so there is nothing to grade."
)


@dataclass(frozen=True)
class SeasonChallengerRecord:
    display_name: str
    record_text: str
    versus_card_text: str


@dataclass(frozen=True)
class SeasonSoFar:
    season: int | None
    settled_games: int
    card_record_text: str
    accuracy_text: str | None
    caveat_text: str
    best_pick_record_text: str
    best_pick_text: str
    tiebreaker_text: str
    challengers: tuple[SeasonChallengerRecord, ...]
    challenger_summary_text: str
    nothing_settled_text: str | None
    week_by_week_text: str = ""
    week_records: tuple[tuple[int, int, int, int], ...] = ()
    tuesday_week_records: tuple[tuple[int, int, int, int], ...] = ()
    field_week_texts: tuple[tuple[int, str], ...] = ()
    half_point_week_texts: tuple[tuple[int, str], ...] = ()
    leader_split_text: str = ""
    leader_split_note: str = ""
    leader_split_best_text: str = ""
    leader_split_games: tuple[tuple[str, str, str, str, str], ...] = ()
    calibration_rows: tuple[tuple[str, int, str, str], ...] = ()
    side_type_rows: tuple[tuple[str, int, str, str, str], ...] = ()
    team_rows: tuple[tuple[str, int, str, str, str], ...] = ()

    @property
    def has_rows(self) -> bool:
        return self.nothing_settled_text is None


def _plain_record(wins: int, losses: int, pushes: int) -> str:
    return f"{wins}-{losses}-{pushes}" if pushes else f"{wins}-{losses}"


def _settled_pick_counts(rows: Sequence[HistoryPickRow]) -> tuple[int, int, int]:
    wins = sum(row.status == "settled" and row.correct is True for row in rows)
    losses = sum(row.status == "settled" and row.correct is False for row in rows)
    pushes = sum(row.status == "push" for row in rows)
    return wins, losses, pushes


def _week_records(
    rows: Sequence[HistoryPickRow], *, minimum_weeks: int = 2
) -> tuple[tuple[int, int, int, int], ...]:
    records = []
    for week in sorted({row.week for row in rows if row.week is not None}):
        wins, losses, pushes = _settled_pick_counts([row for row in rows if row.week == week])
        if wins + losses + pushes:
            records.append((int(week), wins, losses, pushes))
    return tuple(records) if len(records) >= minimum_weeks else ()


def _week_by_week_text(rows: Sequence[HistoryPickRow]) -> str:
    weeks = sorted({row.week for row in rows if row.week is not None})
    parts = []
    for week in weeks:
        wins, losses, pushes = _settled_pick_counts([row for row in rows if row.week == week])
        if wins + losses + pushes:
            parts.append(f"Week {week} {_plain_record(wins, losses, pushes)}")
    if len(parts) < 2:
        return ""
    return "Week by week: " + ", ".join(parts) + "."


def _field_week_texts(
    week_records: Sequence[tuple[int, int, int, int]], data_root: Path, season: int | None
) -> tuple[tuple[int, str], ...]:
    if season is None:
        return ()
    paths = sorted((data_root / "splash" / "field").glob(f"{season}_weekly_points_w01-*.parquet"))
    if not paths:
        return ()
    try:
        field = pd.read_parquet(paths[-1])
    except (OSError, ValueError):
        return ()
    texts = []
    for week, wins, _losses, _pushes in week_records:
        column = f"w{week}"
        if column not in field.columns:
            continue
        points = field[column].dropna()
        if points.empty:
            continue
        beaten = float((points < wins).mean())
        texts.append(
            (week, f"beat {beaten:.0%} of entries; the typical entry won {points.median():g}")
        )
    return tuple(texts)


def _half_point_week_texts(
    rows: Sequence[HistoryPickRow], data_root: Path, season: int | None
) -> tuple[tuple[int, str], ...]:
    if season is None:
        return ()
    paths = sorted((data_root / "splash" / "field").glob(f"{season}_field_best_picks_w*.parquet"))
    if not paths:
        return ()
    try:
        picks = pd.concat(
            [pd.read_parquet(path) for path in paths], ignore_index=True
        ).drop_duplicates(subset=["week", "game_id", "home"], keep="last")
    except (OSError, ValueError, KeyError):
        return ()
    ours = {row.game_id: row.pick_side for row in rows if row.status == "settled"}
    texts = []
    for week in sorted(int(value) for value in picks["week"].unique()):
        week_picks = picks[picks["week"] == week]
        ids = sorted(week_picks["game_id"].unique())
        market = tuesday_market_lines(data_root, season, week, ids)
        crowd = covered = ours_on = games = 0
        total = 0
        for game_id, game in week_picks.groupby("game_id"):
            home = game[game["home"]]
            away = game[~game["home"]]
            line = market.get(str(game_id))
            if home.empty or away.empty or line is None or not is_whole(line):
                continue
            offset = float(-home["line"].iloc[0]) - line
            if not np.isclose(abs(offset), POOL_OFFSET):
                continue
            side = home if offset < 0 else away
            games += 1
            crowd += int(side["picks"].iloc[0])
            total += int(game["picks"].sum())
            covered += int(bool(side["covered"].iloc[0]))
            ours_on += int(ours.get(str(game_id)) == ("HOME" if offset < 0 else "AWAY"))
        if not games or not total:
            continue
        noun = "game" if games == 1 else "games"
        texts.append(
            (
                week,
                f"On the {games} {noun} where the pool's half point beat the books, the crowd "
                f"took that side {crowd / total:.0%} of the time; that side covered "
                f"{covered} of {games}; our card took it on {ours_on}.",
            )
        )
    return tuple(texts)


_LEADER_PICK = re.compile(r"([A-Z]{2,3}) ([+-]?\d+(?:\.\d+)?|PK)( Best Pick)? (correct|incorrect)")
_SPLASH_TEAM_CODES: dict[str, tuple[str, ...]] = {
    "JAC": ("JAX", "JAC"),
    "LA": ("LA", "LAR"),
    "LAR": ("LAR", "LA"),
    "WSH": ("WAS", "WSH"),
}


def _leader_picks(path: Path) -> list[tuple[int, str, bool, bool]]:
    picks: list[tuple[int, str, bool, bool]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        head, _, body = line.partition(":")
        if not (head.startswith("W") and head[1:].isdigit()):
            continue
        picks.extend(
            (int(head[1:]), team, bool(best), result == "correct")
            for team, _line, best, result in _LEADER_PICK.findall(body)
        )
    return picks


def _leader_split(
    rows: Sequence[HistoryPickRow], data_root: Path, season: int | None
) -> tuple[str, str, str, tuple[tuple[str, str, str, str, str], ...]]:
    if season is None:
        return "", "", "", ()
    captures = sorted((data_root / "splash" / "field").glob(f"{season}_leader_rank1_picks_w*.txt"))
    if not captures:
        return "", "", "", ()
    try:
        leader = _leader_picks(captures[-1])
    except (OSError, UnicodeDecodeError):
        return "", "", "", ()
    by_team: dict[tuple[int, str], tuple[HistoryPickRow, str]] = {}
    for row in rows:
        if row.week is not None and row.pick_side in {"HOME", "AWAY"}:
            by_team[(row.week, row.home_team)] = (row, "HOME")
            by_team[(row.week, row.away_team)] = (row, "AWAY")
    games = []
    by_week: dict[int, list[int]] = {}
    seen: dict[str, tuple[str, bool]] = {}
    leader_best: dict[int, tuple[str, bool]] = {}
    ours_won = leader_won = 0
    for week, team, best, leader_correct in leader:
        match = next(
            (
                by_team[(week, code)]
                for code in _SPLASH_TEAM_CODES.get(team, (team,))
                if (week, code) in by_team
            ),
            None,
        )
        if match is None:
            continue
        row, their_side = match
        seen[row.game_id] = (their_side, leader_correct)
        if best:
            leader_best[week] = (f"{row.game_id} {their_side}", leader_correct)
        if their_side == row.pick_side:
            by_week.setdefault(week, [0, 0])
            continue
        ours_won += int(not leader_correct)
        leader_won += int(leader_correct)
        by_week.setdefault(week, [0, 0])[int(leader_correct)] += 1
        their_team = row.home_team if their_side == "HOME" else row.away_team
        games.append(
            (
                f"Week {week}",
                f"{row.away_team} at {row.home_team}",
                f"{row.pick_team} (Best Pick)" if row.best_pick else row.pick_team,
                f"{their_team} (Best Pick)" if best else their_team,
                "Them" if leader_correct else "Us",
            )
        )
    if not by_week:
        return "", "", "", ()
    gap = leader_won - ours_won
    point_word = "point" if abs(gap) == 1 else "points"
    net = (
        f"a net {gap} {point_word} to the leader"
        if gap > 0
        else f"a net {-gap} {point_word} to us"
        if gap < 0
        else "even on points"
    )
    game_word = "game" if len(games) == 1 else "games"
    text = (
        f"Where we split from the pool leader: {len(games)} {game_word} on opposite sides, "
        f"the leader right on {leader_won}, us on {ours_won}, {net}"
    )
    weeks = sorted(by_week)
    last = weeks[-1]
    played_last = len(
        {row.game_id for row in rows if row.week == last and row.pick_side in {"HOME", "AWAY"}}
    )
    matched_last = len({row.game_id for row in rows if row.week == last} & set(seen))
    partial = (
        f" Week {last} counts only the {matched_last} "
        f"{'game' if matched_last == 1 else 'games'} already played when the leader's picks "
        "were read."
        if matched_last < played_last
        else ""
    )
    week_parts = ", ".join(f"Week {week} {by_week[week][0]}-{by_week[week][1]}" for week in weeks)
    note = (
        "The pool leader is the entry ranked first in the pool today. On every other game the "
        "two cards took the same side and scored the same, so these games are where the "
        "points between us came from, each graded at the pool's own line. Weeks "
        f"{weeks[0]} to {last} are counted.{partial} Our wins to the leader's on these "
        f"games, week by week: {week_parts}."
    )
    our_best: dict[int, tuple[str, bool]] = {}
    for row in rows:
        if not row.best_pick or row.week is None or row.game_id not in seen:
            continue
        their_side, leader_correct = seen[row.game_id]
        our_best[row.week] = (
            f"{row.game_id} {row.pick_side}",
            leader_correct if their_side == row.pick_side else not leader_correct,
        )
    shared = sorted(set(our_best) & set(leader_best))
    best_text = ""
    if shared:
        ours_best = sum(our_best[week][1] for week in shared)
        theirs_best = sum(leader_best[week][1] for week in shared)
        same_game = [
            week
            for week in shared
            if our_best[week][0].split()[0] == leader_best[week][0].split()[0]
        ]
        same_side = sum(our_best[week][0] == leader_best[week][0] for week in same_game)
        week_word = "week" if len(shared) == 1 else "weeks"
        overlap = (
            "The two never chose the same game."
            if not same_game
            else f"Both chose the same game in {len(same_game)} of those {week_word}, "
            + (
                "on the same side."
                if same_side == len(same_game)
                else "on opposite sides."
                if same_side == 0
                else f"on the same side {same_side} times."
            )
        )
        best_text = (
            f"Best Picks over the same {len(shared)} {week_word}: the leader's went "
            f"{theirs_best}-{len(shared) - theirs_best}, ours went "
            f"{ours_best}-{len(shared) - ours_best}. {overlap}"
        )
    return text, note, best_text, tuple(games)


def _season_so_far_caveat(settled: int) -> str:
    if settled >= 32:
        return (
            f"{settled} games is still a small slice of a season. Read it next to the "
            "long-run numbers further down this page, not instead of them."
        )
    games = "game" if settled == 1 else "games"
    return (
        f"{settled} {games} is {settled} {games}. A run this short cannot tell a good "
        "card from a lucky one, so treat it as news, not as evidence."
    )


def _season_challenger_rows(
    assessments: Sequence[ChallengerAssessment],
) -> tuple[tuple[SeasonChallengerRecord, ...], str]:

    graded: list[tuple[int, SeasonChallengerRecord]] = []
    ahead = level = behind = 0
    for assessment in assessments:
        settled = assessment.wins + assessment.losses + assessment.pushes
        if settled == 0:
            continue
        difference: int | None = None
        if assessment.delta_accuracy_points is not None and assessment.paired_games:
            difference = round(assessment.delta_accuracy_points / 100.0 * assessment.paired_games)
        if difference is None:
            versus = "not lined up against the card yet"
        elif difference > 0:
            ahead += 1
            picks = "pick" if difference == 1 else "picks"
            versus = f"{difference} {picks} better than the card"
        elif difference < 0:
            behind += 1
            picks = "pick" if difference == -1 else "picks"
            versus = f"{-difference} {picks} worse than the card"
        else:
            level += 1
            versus = "level with the card"
        graded.append(
            (
                difference if difference is not None else 0,
                SeasonChallengerRecord(
                    display_name=assessment.display_name,
                    record_text=_plain_record(
                        assessment.wins, assessment.losses, assessment.pushes
                    ),
                    versus_card_text=versus,
                ),
            )
        )
    if not graded:
        summary = (
            "No rule being tried out has a graded pick yet. Each one is written down "
            "before kickoff and graded here on the same games as the card."
        )
        return (), summary
    differing = sorted(
        (item for item in graded if item[1].versus_card_text != "level with the card"),
        key=lambda item: (-item[0], item[1].display_name),
    )
    count = len(graded)
    verb = "has" if count == 1 else "have"
    summary = (
        f"{count_noun(count, 'rule')} being tried out alongside the card {verb} graded picks this "
        f"season: {ahead} got more right than the card, {level} got the same number "
        f"right, {behind} got fewer. Every one was written down before kickoff and is "
        "graded on the same games as the card."
    )
    return tuple(row for _, row in differing), summary


CALIBRATION_BAND_COUNT = 3


def _calibration_rows(
    rows: Sequence[HistoryPickRow],
) -> tuple[tuple[str, int, str, str], ...]:
    graded = [
        (row.confidence, bool(row.correct))
        for row in rows
        if row.status == "settled" and row.correct is not None and row.confidence is not None
    ]
    if len(graded) < CALIBRATION_BAND_COUNT * 2:
        return ()
    graded.sort(key=lambda item: item[0])
    out = []
    for band in np.array_split(np.arange(len(graded)), CALIBRATION_BAND_COUNT):
        chunk = [graded[i] for i in band]
        low, high = chunk[0][0], chunk[-1][0]
        stated = sum(item[0] for item in chunk) / len(chunk)
        covered = sum(item[1] for item in chunk) / len(chunk)
        out.append((f"{low:.0%} to {high:.0%}", len(chunk), f"{stated:.0%}", f"{covered:.0%}"))
    return tuple(out)


COIN_FLIP_RANGE_LEVEL = 0.95


def _coin_flip_range(picks: int) -> tuple[int, int]:
    tail = (1.0 - COIN_FLIP_RANGE_LEVEL) / 2.0
    cumulative = 0.0
    low = high = picks
    low_found = False
    for wins in range(picks + 1):
        cumulative += math.comb(picks, wins) / 2**picks
        if not low_found and cumulative >= tail:
            low = wins
            low_found = True
        if cumulative >= 1.0 - tail:
            high = wins
            break
    return low, high


def _side_type_rows(
    rows: Sequence[HistoryPickRow],
) -> tuple[tuple[str, int, str, str, str], ...]:
    graded = []
    for row in rows:
        if row.status != "settled" or row.correct is None or row.decision_home_spread is None:
            continue
        line = -row.decision_home_spread if row.pick_side == "HOME" else row.decision_home_spread
        graded.append((line, row.pick_side, bool(row.correct)))
    groups = (
        ("Picks on favourites", lambda line, side: line < 0),
        ("Picks on underdogs", lambda line, side: line > 0),
        ("Picks on the home team", lambda line, side: side == "HOME"),
        ("Picks on the road team", lambda line, side: side == "AWAY"),
    )
    out = []
    for label, member in groups:
        chosen = [won for line, side, won in graded if member(line, side)]
        if not chosen:
            continue
        count = len(chosen)
        wins = sum(chosen)
        low, high = _coin_flip_range(count)
        out.append(
            (
                label,
                count,
                f"{wins}-{count - wins}",
                f"{wins / count:.0%}",
                f"a coin would win between {low} and {high} of these {count}",
            )
        )
    return tuple(out)


def _team_rows(
    rows: Sequence[HistoryPickRow],
) -> tuple[tuple[str, int, str, str, str], ...]:
    tallies: dict[str, dict[str, list[int]]] = {}

    def tally(team: str, kind: str, slot: int) -> None:
        counts = tallies.setdefault(team, {"card": [0, 0, 0], "on": [0, 0, 0], "ats": [0, 0, 0]})
        counts[kind][slot] += 1

    for row in rows:
        if row.pick_side not in {"HOME", "AWAY"}:
            continue
        picked = row.pick_team
        other = row.away_team if row.pick_side == "HOME" else row.home_team
        if row.status == "push":
            for team in (picked, other):
                tally(team, "card", 2)
                tally(team, "ats", 2)
            tally(picked, "on", 2)
            continue
        if row.status != "settled" or row.correct is None:
            continue
        card_slot = 0 if row.correct else 1
        for team in (picked, other):
            tally(team, "card", card_slot)
        tally(picked, "on", card_slot)
        tally(picked, "ats", card_slot)
        tally(other, "ats", 1 - card_slot)
    return tuple(
        (
            team,
            sum(counts["card"]),
            _plain_record(*counts["card"]),
            _plain_record(*counts["on"]) if sum(counts["on"]) else "never picked",
            _plain_record(*counts["ats"]),
        )
        for team, counts in sorted(tallies.items())
    )


def _build_season_so_far(
    picks: Sequence[HistoryPickRow],
    assessments: Sequence[ChallengerAssessment],
    *,
    season: int | None,
    tiebreaker_text: str,
    tuesday_picks: Sequence[HistoryPickRow] = (),
    data_root: Path | None = None,
) -> SeasonSoFar:

    season_rows = [row for row in picks if season is None or row.season == season]
    wins, losses, pushes = _settled_pick_counts(season_rows)
    settled = wins + losses + pushes
    challengers, challenger_summary = _season_challenger_rows(assessments)
    if settled == 0:
        return SeasonSoFar(
            season=season,
            settled_games=0,
            card_record_text="--",
            accuracy_text=None,
            caveat_text="",
            best_pick_record_text="--",
            best_pick_text="",
            tiebreaker_text=tiebreaker_text,
            challengers=(),
            challenger_summary_text="",
            nothing_settled_text=SEASON_SO_FAR_NOTHING_SETTLED,
        )
    decided = wins + losses
    accuracy_text = f"{wins / decided:.0%} right" if decided else None
    best_rows = [row for row in season_rows if row.best_pick]
    best_wins, best_losses, best_pushes = _settled_pick_counts(best_rows)
    best_settled = best_wins + best_losses + best_pushes
    best_pick_record_text = (
        _plain_record(best_wins, best_losses, best_pushes) if best_settled else "--"
    )
    if best_settled:
        weeks = "week" if best_settled == 1 else "weeks"
        best_pick_text = (
            f"The one pick singled out as the week's strongest, over {best_settled} "
            f"finished {weeks}."
        )
    elif best_rows:
        best_pick_text = "The pick singled out as this week's strongest has not finished yet."
    else:
        best_pick_text = "No pick has been singled out as a week's strongest yet."
    week_records = _week_records(season_rows)
    leader_split = _leader_split(season_rows, data_root or _default_data_root(), season)
    return SeasonSoFar(
        season=season,
        settled_games=settled,
        card_record_text=_plain_record(wins, losses, pushes),
        accuracy_text=accuracy_text,
        caveat_text=_season_so_far_caveat(settled),
        best_pick_record_text=best_pick_record_text,
        best_pick_text=best_pick_text,
        tiebreaker_text=tiebreaker_text,
        challengers=challengers,
        challenger_summary_text=challenger_summary,
        nothing_settled_text=None,
        week_by_week_text=_week_by_week_text(season_rows),
        week_records=week_records,
        field_week_texts=_field_week_texts(week_records, data_root or _default_data_root(), season),
        half_point_week_texts=_half_point_week_texts(
            season_rows, data_root or _default_data_root(), season
        ),
        leader_split_text=leader_split[0],
        leader_split_note=leader_split[1],
        leader_split_best_text=leader_split[2],
        leader_split_games=leader_split[3],
        calibration_rows=_calibration_rows(season_rows),
        side_type_rows=_side_type_rows(season_rows),
        team_rows=_team_rows(season_rows),
        tuesday_week_records=_week_records(
            [row for row in tuesday_picks if season is None or row.season == season],
            minimum_weeks=1,
        ),
    )


def _season_tiebreaker_text(
    artifacts_root: Path,
    active: Mapping[str, Any],
    outcomes: pd.DataFrame,
) -> str:

    from nfl_ats.active_model import active_artifact_path

    try:
        forecast_dir = active_artifact_path(artifacts_root, dict(active), "weekly_forecast")
    except (OSError, ValueError):
        forecast_dir = None
    block: Any = None
    if forecast_dir is not None:
        path = forecast_dir / "tiebreaker.json"
        if path.is_file():
            try:
                block = read_json(path)
            except (ValueError, OSError):
                block = None
    if not isinstance(block, Mapping):
        return SEASON_SO_FAR_TIEBREAKER_NOT_RECORDED
    game_id = str(block.get("game_id") or "")
    guess_home = _number(block.get("guess_home"))
    guess_away = _number(block.get("guess_away"))
    home = str(block.get("home") or "")
    away = str(block.get("away") or "")
    if not game_id or guess_home is None or guess_away is None or not home or not away:
        return SEASON_SO_FAR_TIEBREAKER_NOT_RECORDED
    guess = f"{away} {int(guess_away)}, {home} {int(guess_home)}"
    final = pd.DataFrame()
    if not outcomes.empty and "game_id" in outcomes.columns:
        final = outcomes.loc[outcomes["game_id"].astype(str).eq(game_id)]
    home_score = _number(final.iloc[0].get("home_score")) if not final.empty else None
    away_score = _number(final.iloc[0].get("away_score")) if not final.empty else None
    if home_score is None or away_score is None:
        return (
            f"The tiebreaker guess for {away} at {home} is {guess}. "
            "It gets graded here once that game is final."
        )
    points_off = abs((home_score + away_score) - (guess_home + guess_away))
    margin_off = abs((home_score - away_score) - (guess_home - guess_away))
    return (
        f"The tiebreaker guessed {guess} and the game finished {away} {int(away_score)}, "
        f"{home} {int(home_score)}: {points_off:g} off on total points and "
        f"{margin_off:g} off on the winning margin."
    )


@dataclass(frozen=True)
class HistoryPageContent:
    generated_at_text: str
    picks: tuple[HistoryPickRow, ...]
    primary_available: bool
    primary_error: str | None
    challenger_assessments: tuple[ChallengerAssessment, ...]
    ticker_chrome: TickerChrome
    link_preview: LinkPreview
    season_grades: tuple[SeasonGradeRow, ...] = ()
    week_grades: tuple[HistoryWeekGrade, ...] = ()
    grade_caption: str = ""
    headline: HeadlineStats | None = None
    season_so_far: SeasonSoFar | None = None


@dataclass(frozen=True)
class SeasonRecordHeadline(HeadlineStats):
    season_record_text: str = ""


def headline_with_season_record(
    headline: HeadlineStats, history: HistoryPageContent
) -> SeasonRecordHeadline:

    season = history.ticker_chrome.season
    rows = tuple(row for row in history.picks if row.season == season)
    resolved = tuple(
        row
        for row in rows
        if row.status == "push" or (row.status == "settled" and row.correct is not None)
    )
    if history.primary_error:
        text = "This season's settled record is unavailable right now."
    elif not resolved:
        text = f"No picks have settled in {season} yet."
    else:
        wins = sum(row.status == "settled" and row.correct is True for row in resolved)
        losses = sum(row.status == "settled" and row.correct is False for row in resolved)
        pushes = sum(row.status == "push" for row in resolved)
        weeks = {row.week for row in rows if row.week is not None}
        complete = sum(all(row in resolved for row in rows if row.week == week) for week in weeks)
        text = (
            f"In {season}, the played card is {wins}-{losses}-{pushes} (wins-losses-pushes). "
            f"{complete} {'week' if complete == 1 else 'weeks'} fully settled. "
        )
        if wins + losses:
            text += f"The played card's rate is {wins / (wins + losses):.1%}, excluding pushes."
        else:
            text += "There is no win rate yet because every settled pick was a push."
        if len(resolved) < len(rows):
            text += " Unfinished picks are not counted."
    return SeasonRecordHeadline(
        **{item.name: getattr(headline, item.name) for item in fields(HeadlineStats)},
        season_record_text=text,
    )


def _ledger_row_view(row: LedgerRow) -> ModelLedgerRowView:
    track = row.track_record
    agreement_text = None
    if row.agreement is not None:
        agreement_text = (
            f"Agrees with the promoted card on {row.agreement.agree} of "
            f"{count_noun(row.agreement.vs_promoted_games, 'game')} this week "
            f"({row.agreement.disagree} "
            f"{'disagrees' if row.agreement.disagree == 1 else 'disagree'})"
        )
    return ModelLedgerRowView(
        arm_id=row.arm_id,
        display_name=row.display_name,
        status_badge=row.status_badge,
        is_promoted=row.status_badge == STATUS_BADGE_PROMOTED,
        games=track.games if track else None,
        accuracy=track.accuracy if track else None,
        interval_low=track.interval_low if track else None,
        interval_high=track.interval_high if track else None,
        interval_unit=track.interval_unit if track else "accuracy_points",
        grade=track.grade if track else "",
        summary_sentence=row.summary_sentence,
        own_probability_positive=row.own_probability_positive,
        evidence=tuple(
            LedgerEvidenceItem(ref.registry_key, ref.probability_positive, ref.classification)
            for ref in row.evidence
        ),
        agreement_text=agreement_text,
        artifact_ref=track.artifact_ref if track else None,
    )


def _family_row_view(family: FamilyExplanation) -> FamilyWeightRow:
    return FamilyWeightRow(
        label=family.label,
        margin_share=family.margin_share,
        spread_share=family.spread_share,
        weight_in_spread=family.weight_in_spread,
        stability_word=family.stability_word,
        stability_detail=family.stability_detail,
        classification=family.classification,
        caption=family.caption,
    )


def _grading_rule_view(opener_metadata: Mapping[str, Any]) -> GradingRuleView:
    metrics = opener_metadata.get("metrics")
    metrics = metrics if isinstance(metrics, Mapping) else {}
    return GradingRuleView(
        protocol_opener=_number(metrics.get("opener_accuracy")),
        protocol_close=_number(metrics.get("close_accuracy")),
        production_opener=_number(metrics.get("opener_accuracy_probability_rule")),
        production_close=_number(metrics.get("close_accuracy_probability_rule")),
    )


def _season_rows(seasons: pd.DataFrame) -> tuple[SeasonRowView, ...]:
    if seasons.empty or not {"season", "opener_accuracy"}.issubset(seasons.columns):
        return ()
    use_production = "opener_accuracy_probability_rule" in seasons.columns
    opener_column = "opener_accuracy_probability_rule" if use_production else "opener_accuracy"
    close_column = "close_accuracy_probability_rule" if use_production else "close_accuracy"

    rows = []
    for _, row in seasons.iterrows():
        opener_value = _number(row.get(opener_column))
        if opener_value is None:
            continue
        games_value = _number(row.get("games"))
        rows.append(
            SeasonRowView(
                season=str(row["season"]).split(".")[0],
                games=int(games_value) if games_value is not None else None,
                opener_accuracy=opener_value,
                close_accuracy=_number(row.get(close_column)),
            )
        )
    return tuple(rows)


def _evidence_strength(probability_positive: float | None) -> float:

    return -1.0 if probability_positive is None else abs(probability_positive - 0.5)


def _grouped_ledger_rows(
    rows: tuple[ModelLedgerRowView, ...],
) -> tuple[tuple[ModelLedgerRowView, ...], tuple[ModelLedgerRowView, ...]]:

    graded = tuple(
        sorted(
            (row for row in rows if row.games is not None),
            key=lambda row: (
                0 if row.is_promoted else 1,
                -_evidence_strength(row.own_probability_positive),
            ),
        )
    )
    waiting = tuple(
        sorted(
            (row for row in rows if row.games is None),
            key=lambda row: -_evidence_strength(row.own_probability_positive),
        )
    )
    return graded, waiting


def load_model_weak_spots(artifacts_root: Path, active: Mapping[str, Any]) -> WeakSpots:
    match = find_matching_opener_evaluation(artifacts_root, active)
    if match is None:
        return WeakSpots()
    try:
        per_game = pd.read_parquet(match[1] / "per_game.parquet")
        spots = build_weak_spots(per_game)
    except (OSError, ValueError, KeyError):
        return WeakSpots()
    spots = replace(spots, home_correction=_load_home_correction(artifacts_root, active, per_game))
    try:
        season_timing = build_season_timing(per_game)
    except (ValueError, KeyError, TypeError):
        season_timing = SeasonTiming()
    return replace(spots, season_timing=season_timing)


def _load_home_correction(
    artifacts_root: Path, active: Mapping[str, Any], per_game: pd.DataFrame
) -> HomeCorrection | None:

    from nfl_ats.active_model import active_artifact_path
    from nfl_ats.home_side_location import (
        HOME_SIDE_OFFSET_POLICY,
        load_forecast_home_side_offsets,
    )

    offsets: dict[str, float] | None = None
    prior_games: dict[str, int] | None = None
    try:
        forecast_dir = active_artifact_path(artifacts_root, dict(active), "weekly_forecast")
        sidecar = load_forecast_home_side_offsets(forecast_dir) if forecast_dir else None
    except (OSError, ValueError):
        sidecar = None
    if sidecar and sidecar.get("served"):
        fit = sidecar.get("fit")
        if isinstance(fit, Mapping) and fit.get("policy") != HOME_SIDE_OFFSET_POLICY:
            fit = None
        if isinstance(fit, Mapping):
            raw_offsets = fit.get("offsets")
            raw_prior = fit.get("prior_games")
            if isinstance(raw_offsets, Mapping):
                offsets = {str(k): float(v) for k, v in raw_offsets.items()}
            if isinstance(raw_prior, Mapping):
                prior_games = {str(k): int(v) for k, v in raw_prior.items()}
    try:
        return build_home_correction(per_game, offsets, prior_games)
    except (ValueError, KeyError, TypeError):
        return None


def _load_model_page_content(
    artifacts_root: Path,
    *,
    registry_root: Path | None,
    board: BoardContent,
    opener: OpenerEvaluationArtifacts,
    active: Mapping[str, Any],
    generated_at: datetime,
) -> ModelPageContent:

    challengers_path = artifacts_root / "prospective" / "challengers.json"
    active_manifest_path = artifacts_root / "active_ats_model.json"
    rows: tuple[ModelLedgerRowView, ...] = ()
    ledger_available = False
    ledger_error: str | None = None
    if challengers_path.is_file():
        try:
            with merged_registry_file(default_registry_path(registry_root)) as merged_registry:
                ledger = build_model_ledger(challengers_path, merged_registry, active_manifest_path)
                validate_ledger(ledger)
        except (ValueError, OSError) as error:
            ledger_error = str(error) or "unknown error"
        else:
            ledger_available = True
            rows = tuple(_ledger_row_view(row) for row in ledger.rows)

    explanation = load_model_explanation(artifacts_root)
    families = (
        tuple(_family_row_view(family) for family in explanation.families) if explanation else ()
    )

    grading = _grading_rule_view(opener.metadata)
    historical = active.get("historical_evaluation")
    historical = historical if isinstance(historical, Mapping) else {}
    long_run_games_raw = _number(historical.get("games"))
    long_run_correct_raw = _number(historical.get("correct"))
    intervals = historical.get("intervals")
    season_range = intervals.get("season") if isinstance(intervals, Mapping) else None
    long_run_range = None
    if isinstance(season_range, Mapping):
        lower, upper = _number(season_range.get("lower")), _number(season_range.get("upper"))
        if lower is not None and upper is not None:
            long_run_range = (lower, upper)

    season_rows = _season_rows(opener.seasons)
    above = sum(1 for row in season_rows if row.opener_accuracy > 0.5)
    even = tuple(row.season for row in season_rows if row.opener_accuracy == 0.5)
    below = tuple(
        (row.season, row.opener_accuracy) for row in season_rows if row.opener_accuracy < 0.5
    )

    played_chain_accuracy = (
        board.headline.prior_chain_pct / 100.0
        if board.headline.prior_chain_pct is not None
        else None
    )

    graded_rows, waiting_rows = _grouped_ledger_rows(rows) if ledger_available else ((), ())
    number_provenance, number_provenance_note = _number_provenance_rows(artifacts_root, active)

    return ModelPageContent(
        generated_at_text=_generated_at_text(generated_at),
        headline=board.headline,
        ceiling_text=fc.HERO_TILES[1].value,
        ladder_rungs=fc.ladder_rungs(played_chain_accuracy),
        grading=grading,
        long_run_games=int(long_run_games_raw) if long_run_games_raw is not None else None,
        long_run_correct=int(long_run_correct_raw) if long_run_correct_raw is not None else None,
        long_run_range=long_run_range,
        seasons=season_rows,
        seasons_above_coin_flip=above,
        seasons_even=even,
        seasons_below=below,
        ledger_available=ledger_available,
        ledger_error=ledger_error,
        rows=rows,
        graded_rows=graded_rows,
        waiting_rows=waiting_rows,
        explanation_available=explanation is not None,
        run_directory=explanation.run_directory if explanation else None,
        feature_profile=explanation.feature_profile if explanation else None,
        matches_active_feature_table=(
            explanation.matches_active_feature_table if explanation else None
        ),
        families=families,
        ticker_chrome=replace(board.ticker_chrome, page_command_suffix="--page model"),
        link_preview=LinkPreview(
            title="ATS Terminal — The Model",
            description=(
                f"{above} of {count_noun(len(season_rows), 'season')} "
                "finished above the coin flip -- "
                "the played policy, its measured record, and every arm tracked against it."
            ),
        ),
        number_provenance=number_provenance,
        number_provenance_note=number_provenance_note,
        weak_spots=load_model_weak_spots(artifacts_root, active),
    )


@dataclass(frozen=True)
class FindingItemView:
    question: str
    verdict: str
    plain_answer: str
    detail: str
    trace_signal_name: str | None = None
    trace_probability_positive: float | None = None


@dataclass(frozen=True)
class VerdictGroupView:
    verdict: str
    kicker: str
    title: str
    blurb: str
    chip_label: str
    findings: tuple[FindingItemView, ...]


@dataclass(frozen=True)
class HeroTileView:
    kicker: str
    value: str
    context: str


@dataclass(frozen=True)
class WatchingLeadView:
    name: str
    description: str
    effect_text: str
    probability_positive: float
    seasons_text: str
    league: str


@dataclass(frozen=True)
class HonestyRuleView:
    title: str
    body: str


@dataclass(frozen=True)
class SignalNotableRow:
    name: str
    idea: str
    effect_text: str
    probability_positive: float
    status: str


@dataclass(frozen=True)
class SignalLedgerSummary:
    total_signals: int
    counts_by_status: Mapping[str, int]
    counts_by_category: Mapping[str, int]
    notable: tuple[SignalNotableRow, ...]


_NOTABLE_SIGNAL_LIMIT = 8


@dataclass(frozen=True)
class RecentActivityEntryView:
    plain_summary: str
    effect_text: str
    chance_it_helps_text: str
    closed_label: str | None


@dataclass(frozen=True)
class RecentActivityView:
    window_days: int
    screened_count: int
    resolved_count: int
    still_open_count: int
    entries: tuple[RecentActivityEntryView, ...]

    @property
    def is_empty(self) -> bool:
        return self.screened_count == 0


PLAIN_SUMMARY_PENDING = "Plain-English summary pending."

BOOK_READER_NAMES: dict[str, str] = {
    "betmgm": "BetMGM",
    "betonlineag": "BetOnline",
    "betrivers": "BetRivers",
    "betus": "BetUS",
    "bovada": "Bovada",
    "draftkings": "DraftKings",
    "fanatics": "Fanatics",
    "fanduel": "FanDuel",
    "lowvig": "LowVig",
    "mybookieag": "MyBookie",
    "pointsbetus": "PointsBet",
    "williamhill_us": "William Hill",
}

_BOOK_KEY_RE = re.compile(
    r"\b(" + "|".join(sorted(map(re.escape, BOOK_READER_NAMES), key=len, reverse=True)) + r")\b"
)


def name_books_for_readers(text: str) -> str:

    return _BOOK_KEY_RE.sub(lambda match: BOOK_READER_NAMES[match.group(0)], text)


_RECENT_ACTIVITY_EFFECT_UNIT_WORDS: dict[str, str] = {
    "accuracy_points": "accuracy points",
    "ats_points": "line points",
    "brier": "Brier-score points",
    "brier_improvement": "Brier-score points of improvement",
    "log_loss": "log-loss points",
    "log_loss_improvement": "log-loss points of improvement",
    "rps_improvement": "ranked-probability-score points of improvement",
    "mae": "points of average error",
    "mae_improvement": "points of average-error improvement",
    "correlation": "correlation",
    "elapsed_seconds_bias": "seconds of difference between simulated and real play times",
    "payout_first_pp": "percentage points of simulated chance of finishing first",
    "pool_points_per_week": "pool points per week",
    "rate_pp": "percentage points of difference between simulated and real event rates",
    "logit_coefficient": "logit coefficient",
    "slope_difference": "difference in slope",
    "epa_per_play": "expected points added per play",
}


def _recent_activity_entry_view(entry: RecentActivityEntry) -> RecentActivityEntryView:
    unit_words = _RECENT_ACTIVITY_EFFECT_UNIT_WORDS.get(
        entry.effect_units or "", entry.effect_units
    )
    effect_text = (
        f"{entry.effect:+.2f} {unit_words}".strip()
        if entry.effect is not None
        else "not yet measured"
    )
    if entry.effect_units == "elapsed_seconds_bias":
        if entry.probability_positive is None:
            chance_text = "play-time difference: not measured yet"
        elif entry.probability_positive >= 0.5:
            chance_text = f"chance simulated plays take longer: {entry.probability_positive:.0%}"
        else:
            chance_text = (
                f"chance simulated plays take less time: {1.0 - entry.probability_positive:.0%}"
            )
    else:
        chance_text = (
            f"chance it helps: {entry.probability_positive:.0%}"
            if entry.probability_positive is not None
            else "chance it helps: not measured yet"
        )
    return RecentActivityEntryView(
        plain_summary=name_books_for_readers(entry.plain_summary or PLAIN_SUMMARY_PENDING),
        effect_text=effect_text,
        chance_it_helps_text=chance_text,
        closed_label=entry.closed_label,
    )


def _recent_activity_extremity(entry: RecentActivityEntry) -> float:
    probability = entry.probability_positive
    return abs((probability if probability is not None else 0.5) - 0.5)


def _recent_activity_highlights(
    activity: RecentRegistryActivity, *, limit: int
) -> tuple[RecentActivityEntry, ...]:
    all_entries = [
        entry for _category, entries in activity.entries_by_category for entry in entries
    ]
    ranked = sorted(
        (entry for entry in all_entries if not entry.is_instrument_control),
        key=_recent_activity_extremity,
        reverse=True,
    )
    if not ranked or limit <= 0:
        return ()
    newest = max(ranked, key=lambda entry: entry.recorded_at)
    seen_summaries: set[str] = set()
    highlighted: list[RecentActivityEntry] = []
    for entry in (newest, *ranked):
        summary_key = entry.plain_summary or entry.key
        if summary_key in seen_summaries:
            continue
        seen_summaries.add(summary_key)
        highlighted.append(entry)
        if len(highlighted) >= limit:
            break
    return tuple(highlighted)


def _recent_activity_view(activity: RecentRegistryActivity) -> RecentActivityView:
    highlighted = _recent_activity_highlights(activity, limit=_NOTABLE_SIGNAL_LIMIT)
    return RecentActivityView(
        window_days=activity.window_days,
        screened_count=activity.screened_count,
        resolved_count=activity.resolved_count,
        still_open_count=activity.screened_count - activity.resolved_count,
        entries=tuple(_recent_activity_entry_view(entry) for entry in highlighted),
    )


@dataclass(frozen=True)
class FindingsPageContent:
    generated_at_text: str
    hero_tiles: tuple[HeroTileView, ...]
    groups: tuple[VerdictGroupView, ...]
    watching_leads: tuple[WatchingLeadView, ...]
    recent_activity: RecentActivityView
    honesty_rules: tuple[HonestyRuleView, ...]
    ledger_summary: SignalLedgerSummary
    ticker_chrome: TickerChrome
    link_preview: LinkPreview
    atlas: dict[str, Any] | None = None
    forward_tests: tuple[tuple[str, str, str, str, str], ...] = ()


_FORWARD_TEST_NAMES = (
    ("mod24", "More games to learn from"),
    ("mod25_combined", "Made-up practice seasons to learn from"),
    ("lead99", "A sharp-style written read of each game"),
)


def _load_forward_tests(artifacts_root: Path | None) -> tuple[tuple[str, str, str, str, str], ...]:
    if artifacts_root is None:
        return ()
    path = artifacts_root / "forward_monitor" / "monitor.json"
    try:
        monitor = json.loads(path.read_text(encoding="utf-8"))
        candidates = monitor["candidates"]
        threshold = float(monitor["threshold"])
    except (OSError, ValueError, KeyError, TypeError):
        return ()
    rows = []
    for key, name in _FORWARD_TEST_NAMES:
        entry = candidates.get(key)
        if not isinstance(entry, dict):
            continue
        gain = _number(entry.get("mean_log_loss_gain"))
        evidence = _number(entry.get("final_e"))
        games = entry.get("games")
        if gain is None or evidence is None or not isinstance(games, int):
            continue
        more = _number(entry.get("inferred_additional_games_to_threshold"))
        if evidence >= threshold:
            status = "Settled in its favour" if gain > 0 else "Settled against it"
        else:
            side = "for" if gain > 0 else "against"
            status = f"Early lean {side} it, not settled"
        rows.append(
            (
                name,
                f"{games:,}",
                "Ahead of the card" if gain > 0 else "Behind the card",
                status,
                f"About {round(more):,}" if more is not None else "Unknown",
            )
        )
    return tuple(rows)


def _history_forecast_probability(artifacts_root: Path, row: Mapping[Any, Any]) -> float | None:

    direct = _number(row.get("pick_probability"))
    if direct is not None and 0.0 <= direct <= 1.0:
        return direct
    home_direct = _number(row.get("home_cover_probability"))
    pick_side = str(row.get("pick_side") or "").upper()
    if home_direct is not None and 0.0 <= home_direct <= 1.0:
        return home_direct if pick_side == "HOME" else 1.0 - home_direct
    artifact = row.get("forecast_artifact")
    if artifact is None:
        return None
    raw = Path(str(artifact))
    candidates = [raw if raw.is_absolute() else artifacts_root / raw]
    if raw.name == "predictions.csv":
        candidates.append(artifacts_root / "margin_predictions" / raw.parent.name / raw.name)
    else:
        candidates.extend(
            [
                artifacts_root / "margin_predictions" / raw / "predictions.csv",
                artifacts_root / "margin_predictions" / raw / "recommendations.csv",
            ]
        )
    for candidate in candidates:
        path = candidate if candidate.suffix == ".csv" else candidate / "predictions.csv"
        if not path.is_file():
            continue
        card_path = path.parent / "pool_card.csv"
        if card_path.is_file():
            try:
                card = pd.read_csv(card_path, usecols=["game_id", "pool_side", "pick_probability"])
            except (OSError, ValueError):
                card = pd.DataFrame()
            if not card.empty:
                hit = card.loc[card["game_id"].astype(str).eq(str(row.get("game_id")))]
                if not hit.empty and str(hit.iloc[0]["pool_side"]) == pick_side:
                    picked = _number(hit.iloc[0]["pick_probability"])
                    if picked is not None and 0.0 <= picked <= 1.0:
                        return picked
        try:
            table = pd.read_csv(
                path,
                usecols=lambda column: (
                    column in {"game_id", "home_cover_probability", "pick_probability"}
                ),
            )
        except (OSError, ValueError):
            continue
        if "game_id" not in table.columns:
            continue
        matches = table.loc[table["game_id"].astype(str).eq(str(row.get("game_id")))]
        if matches.empty:
            continue
        found = matches.iloc[0]
        picked = _number(found.get("pick_probability"))
        if picked is not None and 0.0 <= picked <= 1.0:
            return picked
        home = _number(found.get("home_cover_probability"))
        if home is not None and 0.0 <= home <= 1.0:
            return home if pick_side == "HOME" else 1.0 - home
    return None


def _history_score_text(outcomes: pd.DataFrame, game_id: str) -> str | None:
    if outcomes.empty or "game_id" not in outcomes.columns:
        return None
    rows = outcomes.loc[outcomes["game_id"].astype(str).eq(game_id)]
    if rows.empty:
        return None
    row = rows.iloc[0]
    home_score, away_score = _number(row.get("home_score")), _number(row.get("away_score"))
    if home_score is None or away_score is None:
        return None
    return f"{int(away_score)} at {int(home_score)}"


def _frozen_confidence(frozen: Mapping[str, FrozenPick], row: pd.Series) -> float | None:
    pick = frozen.get(str(row.get("game_id")))
    if pick is None:
        return None
    team = row.get("home_team") if str(row.get("pick_side")) == "HOME" else row.get("away_team")
    return pick.displayed_score if pick.pick_team == str(team) else None


def _history_pick_rows(
    artifacts_root: Path,
    decisions: pd.DataFrame,
    outcomes: pd.DataFrame,
    *,
    now: datetime | None = None,
    close_reference: pd.DataFrame | None = None,
    data_root: Path | None = None,
) -> tuple[HistoryPickRow, ...]:
    if decisions.empty:
        return ()
    plays_by_season: dict[int, pd.DataFrame] = {}
    settled = settle_prospective_picks(decisions, outcomes, close_reference=close_reference)
    frozen = frozen_picks(artifacts_root, now=now or datetime.now(UTC), include_open=True)
    served_stars = _served_stars_by_week(artifacts_root, settled)
    rows: list[HistoryPickRow] = []
    for _, row in settled.iterrows():
        status = str(row.get(f"status_at_{DECISION_GRADE}") or "pending")
        close_status = str(row.get(f"status_at_{CLOSE_GRADE}") or "pending")
        season_value = _number(row.get("season"))
        week_value = _number(row.get("week"))
        if status == "settled":
            correct_value = _number(row.get(f"correct_at_{DECISION_GRADE}"))
            correct = bool(correct_value == 1.0) if correct_value is not None else None
        else:
            correct = None
        if close_status == "settled":
            close_correct_value = _number(row.get(f"correct_at_{CLOSE_GRADE}"))
            close_correct = (
                bool(close_correct_value == 1.0) if close_correct_value is not None else None
            )
        else:
            close_correct = None
        swing = ""
        if data_root is not None and status == "settled" and correct is False:
            swing = _history_swing_text(outcomes, row, data_root, plays_by_season)
        star_key = (
            int(season_value) if season_value is not None else -1,
            int(week_value) if week_value is not None else -1,
        )
        best_pick = (
            str(row.get("game_id")) == served_stars[star_key]
            if star_key in served_stars
            else bool(row.get("is_best_pick", False))
        )
        rows.append(
            HistoryPickRow(
                game_id=str(row.get("game_id")),
                season=int(season_value) if season_value is not None else None,
                week=int(week_value) if week_value is not None else None,
                away_team=str(row.get("away_team") or "--"),
                home_team=str(row.get("home_team") or "--"),
                pick_side=str(row.get("pick_side") or "--"),
                decision_home_spread=_number(row.get("decision_home_spread")),
                confidence=(
                    frozen_score
                    if (frozen_score := _frozen_confidence(frozen, row)) is not None
                    else _history_forecast_probability(artifacts_root, row.to_dict())
                ),
                model_id=(str(row.get("model_id")) if row.get("model_id") is not None else None),
                best_pick=best_pick,
                status=status,
                correct=correct,
                score_text=(
                    _history_score_text(outcomes, str(row.get("game_id")))
                    if status in {"settled", "push"}
                    else None
                ),
                close_status=close_status,
                close_correct=close_correct,
                close_home_spread=_number(row.get("close_home_spread")),
                swing_text=swing,
            )
        )
    return tuple(rows)


def _served_stars_by_week(
    artifacts_root: Path, settled: pd.DataFrame
) -> dict[tuple[int, int], str]:
    from nfl_ats.pick_refresh import served_best_pick

    if settled.empty or not {"season", "week"}.issubset(settled.columns):
        return {}
    weeks = (
        settled[["season", "week"]]
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
        .astype(int)
        .drop_duplicates()
    )
    stars: dict[tuple[int, int], str] = {}
    for season, week in weeks.itertuples(index=False):
        served = served_best_pick(artifacts_root, season=int(season), week=int(week))
        if served:
            stars[(int(season), int(week))] = served
    return stars


def _history_swing_text(
    outcomes: pd.DataFrame,
    row: pd.Series,
    data_root: Path,
    plays_by_season: dict[int, pd.DataFrame],
) -> str:
    season = _number(row.get("season"))
    spread = _number(row.get("decision_home_spread"))
    game_id = str(row.get("game_id"))
    games = (
        outcomes.loc[outcomes["game_id"].astype(str).eq(game_id)]
        if not outcomes.empty
        else outcomes
    )
    if season is None or spread is None or games.empty:
        return ""
    home_score, away_score = (
        _number(games.iloc[0].get("home_score")),
        _number(games.iloc[0].get("away_score")),
    )
    if home_score is None or away_score is None:
        return ""
    year = int(season)
    if year not in plays_by_season:
        plays_by_season[year] = load_game_plays(data_root, year)
    try:
        text = swing_text(
            plays_by_season[year],
            game_id,
            str(row.get("pick_side")),
            spread,
            home_score - away_score,
        )
    except (ValueError, IndexError, KeyError):
        return ""
    return text or ""


_CLOSE_SCHEDULE_COLUMNS: tuple[str, ...] = ("game_id", "spread_line", "result")


def _load_close_schedule(data_root: Path) -> pd.DataFrame:

    path = data_root / "processed" / "game_features.parquet"
    try:
        table = pd.read_parquet(path, columns=list(_CLOSE_SCHEDULE_COLUMNS))
    except (OSError, ValueError):
        return pd.DataFrame(columns=_CLOSE_SCHEDULE_COLUMNS)
    if not set(_CLOSE_SCHEDULE_COLUMNS).issubset(table.columns):
        return pd.DataFrame(columns=_CLOSE_SCHEDULE_COLUMNS)
    return table


def _season_grade_rows(
    seasons: tuple[SeasonRowView, ...], active: Mapping[str, Any]
) -> tuple[SeasonGradeRow, ...]:

    rows = [
        SeasonGradeRow(
            season_label=row.season,
            games=row.games,
            opener_accuracy=row.opener_accuracy,
            close_accuracy=row.close_accuracy,
        )
        for row in seasons
    ]
    historical = active.get("historical_evaluation")
    historical = historical if isinstance(historical, Mapping) else {}
    total_games = _number(historical.get("games"))
    archived_games = sum(row.games or 0 for row in seasons)
    if total_games is not None and total_games > archived_games:
        rows.insert(
            0,
            SeasonGradeRow(
                season_label="Before the opener archive",
                games=int(total_games) - archived_games,
                opener_accuracy=None,
                close_accuracy=None,
                note=NO_OPENER_LINE_ARCHIVED_SEASON_NOTE,
            ),
        )
    return tuple(rows)


def _history_week_grades(
    decisions: pd.DataFrame, outcomes: pd.DataFrame, close_reference: pd.DataFrame
) -> tuple[HistoryWeekGrade, ...]:

    if decisions.empty:
        return ()
    settled = settle_prospective_picks(decisions, outcomes, close_reference=close_reference)
    return _week_grades_from_graded_games(
        settled,
        opener_column=f"correct_at_{DECISION_GRADE}",
        close_column=f"correct_at_{CLOSE_GRADE}",
    )


def _week_grades_from_graded_games(
    graded: pd.DataFrame, *, opener_column: str, close_column: str
) -> tuple[HistoryWeekGrade, ...]:

    if graded.empty or not {"season", "week"}.issubset(graded.columns):
        return ()
    if not {opener_column, close_column}.issubset(graded.columns):
        return ()
    rows: list[HistoryWeekGrade] = []
    for (season, week), group in graded.groupby(["season", "week"], sort=True):
        opener_correct = pd.to_numeric(group[opener_column], errors="coerce")
        close_correct = pd.to_numeric(group[close_column], errors="coerce")
        opener_resolved = opener_correct.dropna()
        close_resolved = close_correct.dropna()
        opener_settled, close_settled = len(opener_resolved), len(close_resolved)
        opener_wins, close_wins = int(opener_resolved.sum()), int(close_resolved.sum())
        opener_accuracy = float(opener_resolved.mean()) if opener_settled else None
        close_accuracy = float(close_resolved.mean()) if close_settled else None
        if opener_settled == 0 and close_settled == 0:
            note = HISTORY_WEEK_NOT_SETTLED_NOTE
        elif opener_settled == 0:
            note = NO_OPENER_LINE_ARCHIVED_WEEK_NOTE
        elif close_settled == 0:
            note = NO_CLOSE_LINE_ARCHIVED_WEEK_NOTE
        else:
            note = ""
        rows.append(
            HistoryWeekGrade(
                season=int(str(season)),
                week=int(str(week)),
                picks=len(group),
                opener_settled=opener_settled,
                opener_wins=opener_wins,
                opener_accuracy=opener_accuracy,
                close_settled=close_settled,
                close_wins=close_wins,
                close_accuracy=close_accuracy,
                note=note,
            )
        )
    return tuple(rows)


def _archive_week_grades(
    artifacts_root: Path, active: Mapping[str, Any]
) -> tuple[HistoryWeekGrade, ...]:

    match = find_matching_opener_evaluation(artifacts_root, active)
    if match is None:
        return ()
    try:
        per_game = pd.read_parquet(match[1] / "per_game.parquet")
    except (OSError, ValueError):
        return ()
    return _week_grades_from_graded_games(
        per_game,
        opener_column=ARCHIVE_OPENER_CORRECT_COLUMN,
        close_column=ARCHIVE_CLOSE_CORRECT_COLUMN,
    )


def _combined_week_grades(
    recorded: tuple[HistoryWeekGrade, ...], archived: tuple[HistoryWeekGrade, ...]
) -> tuple[HistoryWeekGrade, ...]:

    merged = {(row.season, row.week): row for row in archived}
    merged.update({(row.season, row.week): row for row in recorded})
    return tuple(sorted(merged.values(), key=lambda row: (row.season, row.week), reverse=True))


def _evidence_values(entry: Mapping[str, Any]) -> tuple[float | None, float | None, float | None]:
    evidence = entry.get("evidence")
    evidence = evidence if isinstance(evidence, Mapping) else {}
    probability = _number(evidence.get("probability_positive"))
    interval = evidence.get("week_blocked_interval_points")
    if (
        not isinstance(interval, Sequence)
        or isinstance(interval, (str, bytes))
        or len(interval) < 2
    ):
        interval = evidence.get("interval_points")
    if (
        not isinstance(interval, Sequence)
        or isinstance(interval, (str, bytes))
        or len(interval) < 2
    ):
        return probability, None, None
    return probability, _number(interval[0]), _number(interval[1])


def _latest_prospective_reports(artifacts_root: Path) -> dict[str, Mapping[str, Any]]:

    directories = artifact_directories(artifacts_root / "prospective_scoring", "metadata.json")
    for directory in directories:
        try:
            payload = read_json(directory / "metadata.json")
        except (ValueError, OSError):
            return {}
        entrants = payload.get("entrants")
        if not isinstance(entrants, list):
            return {}
        return {
            str(entry.get("entrant")): entry
            for entry in entrants
            if isinstance(entry, Mapping) and entry.get("entrant") is not None
        }
    return {}


def _prospective_report_grade(
    report: Mapping[str, Any], *, paired_games: int, paired_fingerprint: str
) -> tuple[float, float, float] | None:
    comparison = report.get("paired_comparison")
    if not isinstance(comparison, Mapping) or comparison.get("reference_entrant") != "active_model":
        return None
    games = _number(comparison.get("paired_games"))
    if (
        paired_games <= 0
        or games != paired_games
        or comparison.get("paired_decisions_sha256") != paired_fingerprint
    ):
        return None
    uncertainty = comparison.get("uncertainty")
    if not isinstance(uncertainty, list):
        return None
    candidates = [
        entry
        for entry in uncertainty
        if isinstance(entry, Mapping)
        and entry.get("metric") == PAIRED_METRIC
        and entry.get("block") == "week"
    ]
    if len(candidates) != 1:
        return None
    selected = candidates[0]
    probability = _number(selected.get("probability_positive"))
    estimate = _number(selected.get("estimate"))
    lower = _number(selected.get("lower"))
    upper = _number(selected.get("upper"))
    if (
        probability is None
        or estimate is None
        or lower is None
        or upper is None
        or not 0.0 <= probability <= 1.0
        or not -1.0 <= estimate <= 1.0
        or not -1.0 <= lower <= upper <= 1.0
    ):
        return None
    return probability, lower * 100.0, upper * 100.0


def _history_challenger_assessments(
    challengers: Sequence[Mapping[str, Any]],
    challenger_decisions: pd.DataFrame,
    active_decisions: pd.DataFrame,
    outcomes: pd.DataFrame,
    reports: Mapping[str, Mapping[str, Any]],
) -> tuple[ChallengerAssessment, ...]:
    if challenger_decisions.empty:
        return ()
    try:
        active_settled = settle_prospective_picks(active_decisions, outcomes)
    except (ValueError, OSError):
        active_settled = pd.DataFrame()

    registry = {
        str(item.get("challenger_id")): item
        for item in challengers
        if item.get("challenger_id") is not None
    }
    rows: list[ChallengerAssessment] = []
    for challenger_id, group in challenger_decisions.groupby("challenger_id", sort=True):
        try:
            settled = settle_prospective_picks(group.reset_index(drop=True), outcomes)
        except (ValueError, OSError):
            continue
        status = settled[f"status_at_{DECISION_GRADE}"].astype(str)
        settled_nonpush = settled.loc[status == "settled"]
        correct = pd.to_numeric(
            settled_nonpush[f"correct_at_{DECISION_GRADE}"], errors="coerce"
        ).dropna()
        wins = int((correct == 1.0).sum())
        losses = int((correct == 0.0).sum())
        pushes = int((status == "push").sum())
        pending = int((status == "pending").sum())
        accuracy = float(correct.mean()) if len(correct) else None
        paired = paired_decision_rows(settled, active_settled)
        paired_games = len(paired)
        delta = float(paired[PAIRED_METRIC].mean() * 100.0) if paired_games else None
        report_grade = _prospective_report_grade(
            reports.get(str(challenger_id), {}),
            paired_games=paired_games,
            paired_fingerprint=paired_decisions_fingerprint(paired),
        )
        probability: float | None = None
        low: float | None = None
        high: float | None = None
        if report_grade is not None:
            probability, low, high = report_grade
        if report_grade is None:
            probability, low, high = _evidence_values(registry.get(str(challenger_id), {}))
            if probability is not None or low is not None or high is not None:
                grading_basis = (
                    "These games were recorded before kickoff. The uncertainty shown "
                    "comes from earlier historical evaluation because no matching "
                    "comparison with the current model is available."
                )
            else:
                grading_basis = (
                    "These games were recorded before kickoff. No matching comparison "
                    "with the current model is available yet."
                )
        else:
            grading_basis = (
                "These games were recorded before kickoff and compared directly with "
                "the current model at the same line."
            )
        rows.append(
            ChallengerAssessment(
                challenger_id=str(challenger_id),
                display_name=fc.CHALLENGER_DISPLAY_NAMES.get(
                    str(challenger_id), humanize_identifier(str(challenger_id))
                ),
                paired_games=paired_games,
                wins=wins,
                losses=losses,
                pushes=pushes,
                pending=pending,
                accuracy=accuracy,
                delta_accuracy_points=delta,
                probability_positive=probability,
                interval_low=low,
                interval_high=high,
                grading_basis=grading_basis,
                historical_evidence=report_grade is None,
            )
        )
    return tuple(rows)


def _load_history_page_content(
    artifacts_root: Path,
    *,
    data_root: Path,
    challengers: Sequence[Mapping[str, Any]],
    board: BoardContent,
    opener: OpenerEvaluationArtifacts,
    active: Mapping[str, Any],
    generated_at: datetime,
) -> HistoryPageContent:
    primary_error: str | None = None
    primary_available = False
    try:
        from nfl_ats.clv import served_paper_decisions

        primary = served_paper_decisions(artifacts_root)
    except (ValueError, OSError) as error:
        primary = pd.DataFrame()
        primary_error = str(error) or "primary paper ledger unavailable"
    else:
        primary_available = not primary.empty
    outcomes = _load_game_outcomes(data_root, artifacts_root)
    close_schedule = _load_close_schedule(data_root)
    close_reference = pd.DataFrame()
    if not close_schedule.empty:
        try:
            close_reference = live_close_reference(data_root, close_schedule, as_of=generated_at)
        except (DataContractError, ValueError, OSError):
            close_reference = pd.DataFrame()
    try:
        picks = _history_pick_rows(
            artifacts_root,
            primary,
            outcomes,
            now=generated_at,
            close_reference=close_reference,
            data_root=data_root,
        )
    except (ValueError, OSError) as error:
        picks = ()
        primary_error = primary_error or str(error) or "primary ledger could not be settled"
    try:
        from nfl_ats.clv import load_paper_decisions

        tuesday_picks = _history_pick_rows(
            artifacts_root,
            load_paper_decisions(artifacts_root),
            outcomes,
            now=generated_at,
            close_reference=close_reference,
        )
    except (ValueError, OSError, DataContractError):
        tuesday_picks = ()
    try:
        challengers_ledger = load_challenger_decisions(artifacts_root)
    except (ValueError, OSError) as error:
        challengers_ledger = pd.DataFrame()
        primary_error = primary_error or str(error) or "challenger ledger unavailable"
    assessments = _history_challenger_assessments(
        challengers,
        challengers_ledger,
        primary,
        outcomes,
        _latest_prospective_reports(artifacts_root),
    )
    try:
        recorded_week_grades = _history_week_grades(primary, outcomes, close_reference)
    except (ValueError, OSError) as error:
        recorded_week_grades = ()
        primary_error = primary_error or str(error) or "primary ledger could not be settled"
    archived_week_grades = _archive_week_grades(artifacts_root, active)
    week_grades = _combined_week_grades(recorded_week_grades, archived_week_grades)
    season_grades = _season_grade_rows(_season_rows(opener.seasons), active)
    season_so_far = _build_season_so_far(
        picks,
        assessments,
        season=board.ticker_chrome.season,
        tiebreaker_text=_season_tiebreaker_text(artifacts_root, active, outcomes),
        tuesday_picks=tuesday_picks,
        data_root=data_root,
    )
    grade_caption = HISTORY_GRADE_CAPTION if (season_grades or week_grades) else ""
    if archived_week_grades:
        grade_caption = f"{grade_caption} {HISTORY_WEEK_REPLAY_CAPTION}"
    return HistoryPageContent(
        generated_at_text=_generated_at_text(generated_at),
        picks=picks,
        primary_available=primary_available,
        primary_error=primary_error,
        challenger_assessments=assessments,
        ticker_chrome=replace(board.ticker_chrome, page_command_suffix="--page history"),
        link_preview=LinkPreview(
            title="ATS Terminal — History",
            description=(
                "Recorded model picks at their frozen decision line, with settled "
                "outcomes and prospective challenger assessments."
            ),
        ),
        season_grades=season_grades,
        week_grades=week_grades,
        grade_caption=grade_caption,
        headline=board.headline,
        season_so_far=season_so_far,
    )


def _finding_trace(
    finding: fc.Finding, entries: Mapping[str, RegistryEntry]
) -> tuple[str | None, float | None]:

    for key in finding.registry_keys:
        entry = entries.get(key)
        if entry is not None and entry.probability_positive is not None:
            return entry.name, entry.probability_positive
    return None, None


def _group_view(group: fc.VerdictGroup, entries: Mapping[str, RegistryEntry]) -> VerdictGroupView:
    findings = tuple(
        FindingItemView(
            f.question, f.verdict, f.plain_answer, f.detail, *_finding_trace(f, entries)
        )
        for f in fc.findings_for(group.verdict)
    )
    return VerdictGroupView(
        verdict=group.verdict,
        kicker=group.kicker,
        title=group.title,
        blurb=group.blurb,
        chip_label=group.chip_label,
        findings=findings,
    )


def _watching_lead_view(
    lead: WatchingLead, blurbs_by_signal: Mapping[str, fc.LeadBlurb]
) -> WatchingLeadView:
    blurb = blurbs_by_signal.get(lead.name)
    if blurb is not None:
        description = blurb.text
    elif lead.plain_summary:
        description = lead.plain_summary
    else:
        description = PLAIN_SUMMARY_PENDING
    unit_words = _RECENT_ACTIVITY_EFFECT_UNIT_WORDS.get(lead.effect_units, lead.effect_units)
    return WatchingLeadView(
        name=lead.name,
        description=name_books_for_readers(description),
        effect_text=f"{lead.effect:+.2f} {unit_words}",
        probability_positive=lead.probability_positive,
        seasons_text=f"{lead.seasons[0]}-{lead.seasons[1]}",
        league=lead.league,
    )


def _load_signal_ledger_summary(registry_root: Path | None) -> SignalLedgerSummary:
    registry = load_weak_signal_registry(registry_root)
    raw_rows = build_ledger_rows(registry)
    counts_status: dict[str, int] = {}
    counts_category: dict[str, int] = {}
    candidates: list[tuple[float, SignalNotableRow]] = []
    for row in raw_rows:
        status = str(row.get("status", ""))
        category = str(row.get("category", ""))
        counts_status[status] = counts_status.get(status, 0) + 1
        counts_category[category] = counts_category.get(category, 0) + 1
        probability_positive = _number(row.get("pp"))
        if probability_positive is None:
            continue
        digits = int(row.get("digits") or 2)
        raw_unit_words = str(row.get("unit_words") or "")
        unit_words = _RECENT_ACTIVITY_EFFECT_UNIT_WORDS.get(raw_unit_words, raw_unit_words)
        effect = row.get("effect")
        effect_text = (
            f"{effect:+.{digits}f} {unit_words}".strip()
            if isinstance(effect, int | float)
            else "--"
        )
        idea = (
            PLAIN_SUMMARY_PENDING
            if row.get("fallback")
            else html.unescape(str(row.get("idea", "")))
        )
        candidates.append(
            (
                probability_positive,
                SignalNotableRow(
                    name=html.unescape(str(row.get("name", ""))),
                    idea=name_books_for_readers(idea),
                    effect_text=effect_text,
                    probability_positive=probability_positive,
                    status=status,
                ),
            )
        )
    candidates.sort(key=lambda item: item[0], reverse=True)
    notable = tuple(row for _, row in candidates[:_NOTABLE_SIGNAL_LIMIT])
    return SignalLedgerSummary(
        total_signals=len(registry.signals),
        counts_by_status=counts_status,
        counts_by_category=counts_category,
        notable=notable,
    )


def _load_findings_content(
    challengers: Sequence[Mapping[str, Any]],
    *,
    artifacts_root: Path | None = None,
    registry_root: Path | None,
    generated_at: datetime,
    board: BoardContent,
) -> FindingsPageContent:

    registry = load_weak_signal_registry(registry_root)
    entries = load_all_entries(
        registry_root=registry_root, weak_signal_registry=registry, challengers=challengers
    )
    validate_curation(fc.FINDINGS, entries)
    validate_curation(fc.LEAD_BLURBS, entries)

    leads = top_open_leads(registry)
    blurbs_by_signal = {blurb.weak_signal_name: blurb for blurb in fc.LEAD_BLURBS}
    ledger_summary = _load_signal_ledger_summary(registry_root)
    rotation_registry = load_rotation_registry(registry_root)
    recent_activity = _recent_activity_view(
        recent_registry_activity(registry, rotation_registry, generated_at)
    )
    return FindingsPageContent(
        generated_at_text=_generated_at_text(generated_at),
        hero_tiles=tuple(
            HeroTileView(t.kicker, t.value, t.context)
            for t in fc.baseline_hero_tiles(
                board.headline.raw_model_value_text, board.headline.raw_model_caption
            )
        ),
        groups=tuple(_group_view(group, entries) for group in fc.GROUPS),
        watching_leads=tuple(_watching_lead_view(lead, blurbs_by_signal) for lead in leads),
        recent_activity=recent_activity,
        honesty_rules=tuple(HonestyRuleView(r.title, r.body) for r in fc.HONESTY_RULES),
        ledger_summary=ledger_summary,
        ticker_chrome=replace(board.ticker_chrome, page_command_suffix="--page findings"),
        link_preview=LinkPreview(
            title="ATS Terminal — What We've Learned",
            description=(
                f"{count_noun(ledger_summary.total_signals, 'recorded signal')}, "
                "grouped by verdict -- curated findings, open leads, "
                "and the honesty rules that keep them straight."
            ),
        ),
        atlas=(
            load_signal_atlas(artifacts_root, registry_root=registry_root or Path("registry"))
            if artifacts_root is not None
            else None
        ),
        forward_tests=_load_forward_tests(artifacts_root),
    )


@dataclass(frozen=True)
class SiteContent:
    board: BoardContent
    model: ModelPageContent
    history: HistoryPageContent
    findings: FindingsPageContent


def load_site_content(
    artifacts_root: Path,
    *,
    data_root: Path | None = None,
    registry_root: Path | None = None,
    generated_at: datetime | None = None,
    require_fresh_arrest_overlay: bool = True,
) -> SiteContent:

    generated = (generated_at or datetime.now(UTC)).astimezone(UTC)
    resolved_data_root = data_root if data_root is not None else _default_data_root()

    board = load_board_content(
        artifacts_root,
        data_root=resolved_data_root,
        generated_at=generated,
        require_fresh_arrest_overlay=require_fresh_arrest_overlay,
    )

    artifacts = load_public_board_artifacts(artifacts_root)
    opener = load_opener_evaluation_artifacts(
        artifacts_root, active_feature_profile=artifacts.active.get("feature_profile")
    )
    challengers = load_prospective_challengers(artifacts_root)

    model = _load_model_page_content(
        artifacts_root,
        registry_root=registry_root,
        board=board,
        opener=opener,
        active=artifacts.active,
        generated_at=generated,
    )
    history = _load_history_page_content(
        artifacts_root,
        data_root=resolved_data_root,
        challengers=challengers,
        board=board,
        opener=opener,
        active=artifacts.active,
        generated_at=generated,
    )
    findings = _load_findings_content(
        challengers,
        artifacts_root=artifacts_root,
        registry_root=registry_root,
        generated_at=generated,
        board=board,
    )

    headline = headline_with_season_record(board.headline, history)
    board = replace(board, headline=headline)
    model = _model_with_season_records(replace(model, headline=headline), history)
    history = replace(history, headline=headline)
    return SiteContent(board=board, model=model, history=history, findings=findings)


def _model_with_season_records(
    model: ModelPageContent, history: HistoryPageContent
) -> ModelPageContent:

    season = history.ticker_chrome.season
    if season is None:
        return model
    records: dict[str, str] = {}
    for assessment in history.challenger_assessments:
        settled = assessment.wins + assessment.losses + assessment.pushes
        if settled == 0:
            continue
        record = _plain_record(assessment.wins, assessment.losses, assessment.pushes)
        records[assessment.challenger_id] = f"{season} so far: {record}"
    card_rows = [row for row in history.picks if row.season == season]
    card_wins, card_losses, card_pushes = _settled_pick_counts(card_rows)
    if card_wins + card_losses + card_pushes:
        card_text = f"{season} so far: {_plain_record(card_wins, card_losses, card_pushes)}"
    else:
        card_text = None
    if not records and card_text is None:
        return model

    def apply(rows: tuple[ModelLedgerRowView, ...]) -> tuple[ModelLedgerRowView, ...]:
        return tuple(
            replace(
                row,
                season_record_text=(card_text if row.is_promoted else records.get(row.arm_id)),
            )
            for row in rows
        )

    return replace(
        model,
        rows=apply(model.rows),
        graded_rows=apply(model.graded_rows),
        waiting_rows=apply(model.waiting_rows),
    )


__all__ = [
    "ARCHIVE_CLOSE_CORRECT_COLUMN",
    "ARCHIVE_OPENER_CORRECT_COLUMN",
    "HISTORY_GRADE_CAPTION",
    "HISTORY_WEEK_NOT_SETTLED_NOTE",
    "HISTORY_WEEK_REPLAY_CAPTION",
    "NO_CLOSE_LINE_ARCHIVED_WEEK_NOTE",
    "NO_OPENER_LINE_ARCHIVED_SEASON_NOTE",
    "NO_OPENER_LINE_ARCHIVED_WEEK_NOTE",
    "PLAIN_SUMMARY_PENDING",
    "SEASON_SO_FAR_NOTHING_SETTLED",
    "SEASON_SO_FAR_TIEBREAKER_NOT_RECORDED",
    "SEASON_SO_FAR_TITLE",
    "ChallengerAssessment",
    "FamilyWeightRow",
    "FindingItemView",
    "FindingsPageContent",
    "GradingRuleView",
    "HeroTileView",
    "HistoryPageContent",
    "HistoryPickRow",
    "HistoryWeekGrade",
    "HonestyRuleView",
    "LedgerEvidenceItem",
    "ModelLedgerRowView",
    "ModelPageContent",
    "SeasonChallengerRecord",
    "SeasonGradeRow",
    "SeasonRowView",
    "SeasonSoFar",
    "SignalLedgerSummary",
    "SignalNotableRow",
    "SiteContent",
    "VerdictGroupView",
    "WatchingLeadView",
    "load_site_content",
]
