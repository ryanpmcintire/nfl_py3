from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from math import ceil, comb, isclose, isfinite, isnan
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from nfl_ats.active_model import active_artifact_path, load_active_ats_model
from nfl_ats.board_move_reason import move_size_words
from nfl_ats.card_explanation import BANNED_BOILERPLATE, MEMBER_LABELS, PickExplanation
from nfl_ats.card_view import resolve_card_view
from nfl_ats.clv import load_paper_decisions, pick_correct, served_paper_decisions
from nfl_ats.dashboard.findings_content import (
    CHALLENGER_DISPLAY_NAMES,
    OVERLAY_UNION_SUBSET_COUNT,
    PLAYED_CARD_EXPECTATION_PERCENT,
)
from nfl_ats.displayed_confidence import (
    PICK_SIDE_FLOOR,
    StrengthBands,
    attach_displayed_confidence,
)
from nfl_ats.four_overlay_composition import (
    COACH_FADE,
    OWNER_HOLD_STATUS,
    PLAYER_ARRESTS_BACK_SIDE_POLICY,
    SPREAD_GAP_ZONE_FADE,
)
from nfl_ats.home_side_location import center_offsets_from_metadata
from nfl_ats.key_line_pick_read import KEY_LINE_ATOMS, pick_overrides_from_metadata
from nfl_ats.lineup_view import TeamLineup, load_lineups
from nfl_ats.market_decomposition import FAMILY_PHRASES
from nfl_ats.pick_probability import (
    BASE_PROBABILITY_POLICY,
    CALIBRATED_PICK_PROBABILITY_COLUMN,
    CONSENSUS_GAP_COLUMN,
    FLAG_SUM_COLUMN,
    MARKET_LINE_PROBABILITY_COLUMN,
    MOVE_AVAILABLE_COLUMN,
    MOVE_COLUMN,
    PickProbabilityModel,
    calibrated_discrete_sweep,
    landing_rate_sentence,
    rule_gate_sentence,
)
from nfl_ats.pick_refresh import (
    FOLLOW_NEWS_VETO_REASON,
    HANDLE_FOLLOW_POLICY,
    HANDLE_FOLLOW_REASON,
    LATE_WEEK_FOLLOW_NEWS_VETO_POLICY,
    LATE_WEEK_LEADER_MEDIAN_FOLLOW_POLICY,
    MOVEMENT_POLICY_MODEL_ONLY,
    MOVEMENT_POLICY_MOVEMENT,
    PICK_LOCK_TIMEZONE,
    ROOKIE_CREW_POLICY,
    ROOKIE_CREW_REASON,
    describe_week_revisions,
    load_pick_revisions,
    pick_deadline,
    served_best_pick,
    sunday_pick_lock,
)
from nfl_ats.pick_revision_factors import (
    FactorMove,
    factor_move_sentence,
    model_only_factor_moves,
)
from nfl_ats.pool_hook import HOOK_COLUMN
from nfl_ats.prospective_scoring import (
    DECISION_GRADE,
    load_challenger_decisions,
    settle_prospective_picks,
)
from nfl_ats.provenance import sha256_file
from nfl_ats.public_board import (
    DISCLAIMER_FULL,
    DISCLAIMER_SHORT,
    SWEEP_HALF_WIDTH,
    assert_spread_explorer_matches_card,
    confidence_word,
    find_matching_overlay_composition,
    humanize_identifier,
    load_baseline_measurement,
    load_public_board_artifacts,
    load_refresh_chain_measurement,
    load_served_union_measurement,
    load_waterfall_feed_document,
    pick_side,
    row_confidence_word,
    spread_words,
    waterfall_games_by_id,
)
from nfl_ats.published_picks import (
    SCORE_PLACES,
    FrozenPick,
    frozen_picks,
    game_deadlines,
    locked_best_pick,
    record_published_picks,
)
from nfl_ats.reporting import artifact_directories, read_json
from nfl_ats.retired_four_member_union import INCUMBENT_CHALLENGER_ID
from nfl_ats.settlement import results_artifact_path
from nfl_ats.source_freshness_policy import BLOCKED, COMPLETE, DEGRADED, report_for_publication
from nfl_ats.spread_explorer import (
    SPREAD_EXPLORER_MAX_LINE,
    SPREAD_EXPLORER_MIN_LINE,
    SPREAD_EXPLORER_STEP,
    SpreadExplorerGameParams,
    compute_spread_explorer_params,
    load_feature_table_for_forecast,
    spread_explorer_home_cover_probability,
    widget_home_cover_probability,
)
from nfl_ats.tiebreaker_history import settled_tiebreakers

_CONFIDENCE_FILL: dict[str, int] = {"slight": 1, "lean": 2, "strong": 3}

POOL_EDGE_SHORT = {0.25: "up to ½ pt", 0.5: "½ pt", 0.75: "½ to 1 pt", 1.0: "1 pt"}
POOL_EDGE_LONG = {
    0.25: "Up to half a point",
    0.5: "Half a point",
    0.75: "Half a point to a full point",
    1.0: "A full point",
}
EXPLANATION_NOT_RECORDED_TEXT = "Explanation not recorded for this forecast."

_WEEK_LABELS = {
    "WC": "Wild Card round",
    "DIV": "Divisional round",
    "CON": "Conference championships",
    "SB": "Super Bowl",
}


def _default_data_root() -> Path:

    return Path(os.environ.get("NFL_ATS_DATA_DIR", "data"))


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(number) else number


def _utc_timestamp(value: Any) -> Any:

    return pd.to_datetime(value, utc=True, errors="coerce")


def _sentence_case(label: str) -> str:
    stripped = label.strip()
    return stripped[:1].upper() + stripped[1:] if stripped else stripped


def pick_lock_label(kickoff: Any, sunday_lock: pd.Timestamp | None) -> tuple[str | None, bool]:

    if sunday_lock is None:
        return None, False
    instant = pd.to_datetime(kickoff, utc=True, errors="coerce")
    if pd.isna(instant):
        return None, False
    deadline = pick_deadline(pd.Timestamp(instant), sunday_lock)
    local = deadline.tz_convert(PICK_LOCK_TIMEZONE)
    hour = local.hour % 12 or 12
    meridiem = "AM" if local.hour < 12 else "PM"
    return f"{local:%a} {hour}:{local.minute:02d} {meridiem} ET", deadline < instant


def _week_sunday_lock(frame: pd.DataFrame) -> pd.Timestamp | None:

    if "kickoff" not in frame.columns:
        return None
    try:
        return sunday_pick_lock(frame["kickoff"])
    except ValueError:
        return None


def _parse_gameday(value: Any, fallback: date) -> date:
    if isinstance(value, str) and value.strip():
        try:
            return datetime.strptime(value.strip(), "%Y-%m-%d").date()
        except ValueError:
            return fallback
    return fallback


def _parse_iso_utc(value: str) -> datetime | None:

    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


@dataclass(frozen=True)
class GameRow:
    game_id: str
    gameday: date
    weekday_name: str
    home: str
    away: str
    market_spread: float
    pick_team: str
    pick_probability: float
    confidence_word: str
    is_best: bool
    is_flipped: bool
    flip_member_labels: tuple[str, ...] = ()
    final: bool = False
    cover_result: str | None = None
    final_score_text: str | None = None
    lock_label: str | None = None
    locks_before_kickoff: bool = False
    lock_deadline_utc: str | None = None
    flip_line: float | None = None
    flip_held: bool = False
    flip_reason: str | None = None
    explanation_text: str = EXPLANATION_NOT_RECORDED_TEXT
    market_now: float | None = None
    market_now_books: int = 0
    market_now_book_label: str = ""
    market_now_low: float | None = None
    market_now_high: float | None = None
    qb_note: str | None = None
    qb_practice_flag: tuple[str, str] | None = None
    status_line: str = ""
    status_players: tuple[str, ...] = ()
    pool_edge: float | None = None
    pool_hook_effect: float | None = None
    move_reason: str = ""
    move_reason_evidence: tuple[str, ...] = ()
    market_move_toward_pick: float | None = None
    forecast_text: str = ""
    schedule_text: str = ""
    team_record_text: str = ""
    team_record_lines: tuple[tuple[str, str, str, str], ...] = ()

    @property
    def pool_edge_text(self) -> str:
        if self.pool_edge is None or self.pool_edge == 0:
            return ""
        size = POOL_EDGE_LONG.get(abs(self.pool_edge), f"{abs(self.pool_edge):g} points")
        return f"{size} {'better' if self.pool_edge > 0 else 'worse'} than Tuesday's books"

    @property
    def pool_effect_text(self) -> str:
        if self.pool_hook_effect is None:
            return ""
        shown = round(self.pool_hook_effect * 100, 1)
        return "" if shown == 0 else f"{shown:+.1f}"

    @property
    def pool_line_badge(self) -> str:
        if not self.pool_edge_text or self.pool_edge is None:
            return ""
        size = POOL_EDGE_SHORT.get(abs(self.pool_edge), f"{abs(self.pool_edge):g} pts")
        word = "better" if self.pool_edge > 0 else "worse"
        effect = f", {self.pool_effect_text} points to cover" if self.pool_effect_text else ""
        return f"{size} {word} than Tuesday{effect}"

    @property
    def pool_line_note(self) -> str:
        if not self.pool_edge_text:
            return ""
        edge = self.pool_edge_text
        note = f"The pool's line is {edge[:1].lower()}{edge[1:]} for this pick."
        if self.pool_effect_text:
            note = (
                f"{note} That changes its cover chance by {self.pool_effect_text} "
                "percentage points against the whole-number line."
            )
        return note

    @property
    def confidence_title(self) -> str:
        if isnan(self.pick_probability):
            return ""
        return (
            f"{self.confidence_label}: {self.probability_text} chance to cover, "
            f"{self.coin_flip_gap_text}."
        )

    @property
    def market_now_text(self) -> str:
        if self.market_now is None:
            return "—"
        sign = -1.0 if self.pick_team == self.home else 1.0
        if (
            self.market_now_low is not None
            and self.market_now_high is not None
            and self.market_now_low != self.market_now_high
        ):
            low, high = sorted((self.market_now_low * sign, self.market_now_high * sign))
            low_text = "pk" if low == 0 else f"{low:+g}"
            high_text = "pk" if high == 0 else f"{high:+g}"
            return f"{self.pick_team} {low_text} to {high_text}"
        value = self.market_now * sign
        return f"{self.pick_team} pick'em" if value == 0 else f"{self.pick_team} {value:+g}"

    @property
    def market_move_text(self) -> str:
        return self.market_move_label

    @property
    def market_move_label(self) -> str:
        if self.market_now is None:
            return ""
        sign = -1.0 if self.pick_team == self.home else 1.0
        delta = round((self.market_now - self.market_spread) * sign * 2) / 2
        if delta == 0:
            return f"same as the pool line, {self.pick_team} {self.pick_spread_text}"
        abs_d = abs(delta)
        word = (
            "half a point"
            if abs_d == 0.5
            else f"{abs_d:g} point"
            if abs_d == 1
            else f"{abs_d:g} points"
        )
        side = "better" if delta < 0 else "worse"
        return f"pool gives {self.pick_team} {self.pick_spread_text}, {word} {side}"

    @property
    def flip_line_text(self) -> str:

        sign = -1.0 if self.pick_team == self.home else 1.0

        def handicap(line: float) -> str:
            value = line * sign
            return "pick'em" if value == 0 else f"{value:+g}"

        if self.flip_line is None:
            if self.flip_held:
                adverse_edge = self.market_spread + (
                    SWEEP_HALF_WIDTH if sign < 0 else -SWEEP_HALF_WIDTH
                )
                return f"{self.pick_team} holds through {handicap(adverse_edge)}"
            return ""
        flip_team = self.home if self.pick_team == self.away else self.away
        text = f"{self.pick_team} {handicap(self.flip_line)} → {flip_team}"
        if self.flip_reason == "spread-gap zone":
            text += " (spread-gap rule)"
        return text

    @property
    def flip_pill_text(self) -> str:

        return "⇄ " + " + ".join(self.flip_member_labels)

    @property
    def cover_result_label(self) -> str:
        return {"win": "Covered", "loss": "No cover", "push": "Push"}.get(
            self.cover_result or "", ""
        )

    @property
    def spread_text(self) -> str:

        return spread_words(self.home, self.away, self.market_spread)

    @property
    def pick_spread_text(self) -> str:

        if isnan(self.market_spread):
            return "—"
        sign = -1.0 if self.pick_team == self.home else 1.0
        value = self.market_spread * sign
        return "pick'em" if value == 0 else f"{value:+g}"

    @property
    def probability_text(self) -> str:
        return "—" if isnan(self.pick_probability) else f"{self.pick_probability:.1%}"

    @property
    def coin_flip_gap_text(self) -> str:
        if isnan(self.pick_probability):
            return ""
        gap = round((self.pick_probability - 0.5) * 100, 1)
        if gap <= 0:
            return "Even money, a true coin flip."
        unit = "point" if gap == 1 else "points"
        return f"{gap:g} {unit} above a coin flip"

    @property
    def spread_magnitude(self) -> float:
        return abs(self.market_spread)

    @property
    def confidence_fill(self) -> int:
        return _CONFIDENCE_FILL.get(self.confidence_word, 0)

    @property
    def confidence_label(self) -> str:

        return self.confidence_word.capitalize()

    @property
    def kickoff_group_label(self) -> str:

        return f"{self.weekday_name[:3]} {self.gameday.strftime('%b %d')}"

    @property
    def kickoff_short_label(self) -> str:

        return f"{self.weekday_name[:3].upper()} {self.gameday.strftime('%m/%d')}"

    @property
    def ticker_text(self) -> str:
        return f"{self.away}@{self.home}"

    @property
    def lock_text(self) -> str | None:

        if self.lock_label is None:
            return None
        suffix = ", before kickoff" if self.locks_before_kickoff else ""
        return f"Locks {self.lock_label}{suffix}"


def pick_lock_window_text(games: tuple[GameRow, ...]) -> str | None:
    labelled = [game for game in games if game.lock_label]
    if not labelled:
        return None

    def order(game: GameRow) -> tuple[int, int, int]:
        assert game.lock_label is not None
        day, clock, period, _zone = game.lock_label.split()
        weekday = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun").index(day)
        hour, minute = (int(part) for part in clock.split(":"))
        ordinal = game.gameday.toordinal() - (game.gameday.weekday() - weekday) % 7
        return ordinal, hour % 12 + (12 if period == "PM" else 0), minute

    first = min(labelled, key=order).lock_label
    last = max(labelled, key=order).lock_label
    span = f"at {first}" if first == last else f"between {first} and {last}"
    return f"This week's picks lock {span}; each row shows its own time."


@dataclass(frozen=True)
class AttributionRow:
    label: str
    delta_points: float | None
    cumulative_points: float | None
    bar_width_pct: float

    @property
    def is_positive(self) -> bool:
        return (self.delta_points or 0.0) >= 0.0

    @property
    def delta_text(self) -> str:
        return "--" if self.delta_points is None else f"{self.delta_points:+.1f} pts"


@dataclass(frozen=True)
class AttributionPanel:
    available: bool
    game_id: str | None = None
    matchup_label: str | None = None
    probability_text: str | None = None
    rows: tuple[AttributionRow, ...] = ()
    net_points: float | None = None
    net_label: str | None = None
    unavailable_note: str = "Attribution not published."


@dataclass(frozen=True)
class CoverCurvePoint:
    offset: float
    probability: float


@dataclass(frozen=True)
class SpreadAdjusterParams:
    center: float
    residual_mean: float
    residual_std: float
    card_line: float
    pick_is_home: bool
    pinned_home_cover_probability: float | None = None


@dataclass(frozen=True)
class SimMarginChart:
    histogram: tuple[tuple[int, int], ...]
    break_even: float
    n: int


@dataclass(frozen=True)
class GameDive:
    game_id: str
    matchup_label: str
    pick_team: str
    pick_spread_text: str
    home: str
    kickoff_group_label: str
    probability_text: str
    is_best: bool
    attribution: AttributionPanel
    cover_curve: tuple[CoverCurvePoint, ...]
    cover_curve_offset_zero_note: str | None
    adjuster: SpreadAdjusterParams | None
    flip_note: str | None = None
    home_lineup: TeamLineup | None = None
    away_lineup: TeamLineup | None = None
    lock_text: str | None = None
    sim_margin: SimMarginChart | None = None


@dataclass(frozen=True)
class PolicyNote:
    composition_text: str
    rich_narrative: str | None
    policy_id: str | None
    policy_fingerprint: str | None
    members_text: str | None


@dataclass(frozen=True)
class HeadlineStats:
    model_id: str | None
    model_method_label: str
    synced_at_text: str | None

    played_card_pct: float | None
    played_card_value_text: str
    played_card_caption: str
    played_card_foot_text: str
    selection_caveat_text: str

    prior_chain_pct: float | None
    prior_chain_value_text: str
    prior_chain_caption: str

    raw_model_pct: float | None
    raw_model_value_text: str
    raw_model_ci: tuple[float, float] | None
    raw_model_caption: str
    raw_model_season_count: int
    raw_model_seasons_above_coin_flip: int | None
    raw_model_season_note: str | None

    close_grade_pct: float | None
    close_grade_value_text: str
    close_grade_caption: str

    prospective_scoreboard: ProspectiveScoreboard

    refresh_chain_pct: float | None = None
    refresh_chain_value_text: str = "--"
    refresh_chain_caption: str = ""
    refresh_chain_foot_text: str = ""


@dataclass(frozen=True)
class ProspectiveScoreboard:
    dormant: bool
    headline_text: str
    detail_text: str | None


@dataclass(frozen=True)
class SeasonRecordStrip:
    week_record_text: str
    season_record_text: str
    best_pick_record_text: str | None
    last_week_record_text: str | None = None


@dataclass(frozen=True)
class TickerChrome:
    games: tuple[GameRow, ...]
    best_pick_game_id: str | None
    season: int | None
    week: int | None
    model_method_label: str
    page_command_suffix: str


@dataclass(frozen=True)
class LinkPreview:
    title: str
    description: str


@dataclass(frozen=True)
class Finding:
    tag: str
    text: str


@dataclass(frozen=True)
class Disclaimer:
    short: str
    full: str


SOURCE_POLICY_NOT_RECORDED = "not_recorded"

SOURCE_POLICY_LEGEND = (
    "complete: fresh enough to use; degraded: we fell back to an older copy; "
    "blocked: we refused to publish; grey: not due yet or not set up."
)

SOURCE_POLICY_COMPUTED_LIVE_NOTE = (
    "These checks describe the sources available now; they were not saved with the picks."
)


def human_update_time(raw: str | None) -> str:
    parsed = _parse_iso_utc((raw or "").replace(" UTC", "+00:00"))
    if parsed is None:
        return "at an unrecorded time"
    parsed = parsed.astimezone(ZoneInfo("America/New_York"))
    period = "morning" if parsed.hour < 12 else "afternoon" if parsed.hour < 18 else "evening"
    return f"{parsed:%A} {period}"


INJURY_NOTE_NOT_RECORDED = "Whether injury reports informed these picks was not recorded."
INJURY_NOTE_NONE_PUBLISHED_YET = (
    "No injury reports had been published yet when these picks were made; "
    "they lean on lineups and recent play."
)
INJURY_NOTE_NOT_AVAILABLE = (
    "Injury reports were not available for these picks; they lean on lineups and recent play."
)
INJURY_NOTE_OLDER_COPY = "Injury data was stale, so these picks used an older copy."
INJURY_NOTE_INFORMED_PREFIX = "Injury reports informed these picks"

INJURY_STATE_NAME = "Injury reports"

_INJURY_STATES: tuple[tuple[str, str, str], ...] = (
    (INJURY_NOTE_NONE_PUBLISHED_YET, "NONE PUBLISHED YET", "not_due"),
    (INJURY_NOTE_NOT_AVAILABLE, "NOT AVAILABLE", "blocked"),
    (INJURY_NOTE_OLDER_COPY, "OLDER COPY", "degraded"),
    (INJURY_NOTE_INFORMED_PREFIX, "REPORTS USED", "complete"),
)


def injury_report_state(note: str) -> tuple[str, str]:

    for prefix, label, state in _INJURY_STATES:
        if note.startswith(prefix):
            return label, state
    return "NOT RECORDED", SOURCE_POLICY_NOT_RECORDED


def injury_pick_note(metadata: Mapping[str, Any], sources: SourcePolicyView) -> str:
    audit = metadata.get("prediction_safety")
    if not isinstance(audit, Mapping) or "injury_feature_presence" not in audit.get(
        "checks_passed", ()
    ):
        return INJURY_NOTE_NOT_RECORDED
    warnings = audit.get("warnings", ())
    if any("no injury report rows exist yet" in str(w) for w in warnings):
        return INJURY_NOTE_NONE_PUBLISHED_YET
    missing = any("injury feature block is entirely null/zero" in str(w) for w in warnings)
    row = next((r for r in sources.rows if r.source_id == "injuries_nflverse_timestamps"), None)
    if missing or (sources.recorded and row is not None and row.state == "blocked"):
        return INJURY_NOTE_NOT_AVAILABLE
    if sources.recorded and row is not None and row.state == "degraded":
        return INJURY_NOTE_OLDER_COPY
    if sources.recorded and row is not None and row.state == "complete" and row.observed_at:
        return (
            f"{INJURY_NOTE_INFORMED_PREFIX} "
            f"(latest copy from {human_update_time(row.observed_at)})."
        )
    return f"{INJURY_NOTE_INFORMED_PREFIX}; the report time was not recorded."


def _eastern_clock(stamp: datetime) -> str:
    hour = stamp.hour % 12 or 12
    return f"{stamp:%A} {hour}:{stamp:%M %p} ET"


def injury_feed_coverage_note(
    data_root: Path | None,
    *,
    season: Any,
    week: Any,
    teams_still_to_play: Iterable[str],
    now: datetime,
) -> str:
    if data_root is None or season is None or week is None:
        return ""
    from nfl_ats.players import latest_player_snapshot

    try:
        snapshot = latest_player_snapshot(data_root / "players" / "raw")
        injuries = pd.read_parquet(snapshot.injuries_path)
        snapshot_name = snapshot.snapshot_id
    except Exception:
        return ""
    needed = {"season", "week", "team", "report_status"}
    if not needed.issubset(injuries.columns):
        return ""
    rows = injuries.loc[
        pd.to_numeric(injuries["season"], errors="coerce").eq(float(season))
        & pd.to_numeric(injuries["week"], errors="coerce").eq(float(week))
    ].copy()
    pending = {str(team).strip().upper() for team in teams_still_to_play}
    rows["_card_team"] = rows["team"].astype("string").str.strip().str.upper()
    rows["_card_status"] = rows["report_status"].astype("string").str.strip().str.casefold()
    pending_rows = rows.loc[rows["_card_team"].isin(pending)].copy()
    if "gsis_id" in pending_rows.columns:
        pending_rows["_card_gsis_id"] = pending_rows["gsis_id"].astype("string").str.strip()
        identified = pending_rows["_card_gsis_id"].notna() & pending_rows["_card_gsis_id"].ne("")
        known_players = pending_rows.loc[identified].copy()
        unnamed_players = pending_rows.loc[~identified].copy()
        observed_column = next(
            (
                column
                for column in ("effective_observed_at", "date_modified")
                if column in known_players.columns
            ),
            None,
        )
        if observed_column is not None:
            known_players["_card_observed_at"] = pd.to_datetime(
                known_players[observed_column], utc=True, errors="coerce"
            )
            known_players = known_players.sort_values("_card_observed_at", na_position="first")
        known_players = known_players.drop_duplicates(["_card_team", "_card_gsis_id"], keep="last")
        pending_rows = pd.concat([known_players, unnamed_players], ignore_index=True)
    pending_designated = pending_rows.loc[
        pending_rows["_card_status"].isin(("out", "doubtful", "questionable"))
    ].copy()
    pending_teams = sorted(set(pending_designated["_card_team"].dropna().astype(str)))
    if not pending_designated.empty:
        pending_designated["_card_name"] = pd.NA
        if "gsis_id" in pending_designated.columns:
            try:
                rosters = pd.read_parquet(snapshot.rosters_path)
            except Exception:
                rosters = pd.DataFrame()
            roster_fields = {"season", "week", "team", "gsis_id", "full_name"}
            if not rosters.empty and roster_fields.issubset(rosters.columns):
                roster_names = rosters.loc[
                    pd.to_numeric(rosters["season"], errors="coerce").eq(float(season))
                    & rosters["gsis_id"].notna()
                ].copy()
                roster_names["_card_team"] = (
                    roster_names["team"].astype("string").str.strip().str.upper()
                )
                roster_names["_card_gsis_id"] = roster_names["gsis_id"].astype("string").str.strip()
                roster_names = roster_names.loc[roster_names["_card_gsis_id"].ne("")]
                roster_names["_card_week"] = pd.to_numeric(roster_names["week"], errors="coerce")
                roster_names = roster_names.loc[
                    roster_names["_card_week"].notna() & roster_names["_card_week"].le(float(week))
                ]
                roster_names = roster_names.sort_values("_card_week").drop_duplicates(
                    ["_card_team", "_card_gsis_id"], keep="last"
                )
                pending_designated = pending_designated.drop(columns="_card_name").merge(
                    roster_names[["_card_team", "_card_gsis_id", "full_name"]].rename(
                        columns={"full_name": "_card_name"}
                    ),
                    on=["_card_team", "_card_gsis_id"],
                    how="left",
                    validate="many_to_one",
                )
    arrived: pd.Timestamp | None = None
    if "effective_observed_at" in rows.columns:
        stamps = pd.to_datetime(rows["effective_observed_at"], utc=True, errors="coerce").dropna()
        if not stamps.empty:
            arrived = pd.Timestamp(stamps.max())
    captured = pd.to_datetime(snapshot_name, format="%Y%m%dT%H%M%SZ", utc=True, errors="coerce")
    eastern = ZoneInfo("America/New_York")
    if pending:
        if pending_designated.empty:
            status = (
                "No out, doubtful or questionable designations for the games still to be "
                "played have reached the league injury feed we read"
            )
        else:
            status = (
                f"Game-status designations in hand for {len(pending_designated)} "
                f"player{'s' if len(pending_designated) != 1 else ''} on "
                f"{len(pending_teams)} of the {count_noun(len(pending), 'team')} still to play"
            )
    else:
        status = "Every game this week has kicked off, so no designations are pending"
    if arrived is not None:
        status += (
            f"; the newest entries reached our copy {_eastern_clock(arrived.astimezone(eastern))}"
        )
    if captured is not None and not pd.isna(captured):
        age_hours = max((now.astimezone(UTC) - captured.to_pydatetime()).total_seconds() / 3600, 0)
        plural = "s" if round(age_hours) != 1 else ""
        status += f", and the feed was last checked {age_hours:.0f} hour{plural} ago"
    status += "."
    details: list[str] = []
    for report_status, label in (("out", "Out"), ("doubtful", "Doubtful")):
        status_rows = pending_designated.loc[
            pending_designated["_card_status"].eq(report_status)
        ].copy()
        if status_rows.empty:
            continue
        status_rows["_card_name_sort"] = status_rows["_card_name"].fillna("").astype(str)
        status_rows = status_rows.sort_values(["_card_team", "_card_name_sort"])
        shown = status_rows.head(8)
        team_parts: list[str] = []
        for team, team_rows in shown.groupby("_card_team", sort=True):
            names = [
                str(value).strip()
                for value in team_rows["_card_name"]
                if pd.notna(value) and str(value).strip()
            ]
            unnamed = len(team_rows) - len(names)
            players = names
            if unnamed:
                players.append(f"{unnamed} player{'s' if unnamed != 1 else ''}")
            team_parts.append(f"{team}: {', '.join(players)}")
        hidden = len(status_rows) - len(shown)
        detail = f"{label} — {'; '.join(team_parts)}"
        if hidden:
            detail += f"; {hidden} more"
        details.append(detail)
    questionable = pending_designated.loc[pending_designated["_card_status"].eq("questionable")]
    if not questionable.empty:
        counts = questionable.groupby("_card_team", sort=True).size()
        details.append(
            "Questionable — " + ", ".join(f"{team}: {int(count)}" for team, count in counts.items())
        )
    if details:
        status += f" Reported designations: {'. '.join(details)}."
    status += " Designations announced in the news but not yet in the feed are read only as a "
    status += "tiebreak when the books move a line."
    return status


@dataclass(frozen=True)
class BestPickRank:
    rank: int | None
    game_id: str
    matchup: str
    pick_team: str
    pick_spread_text: str
    cover_probability: float
    book_dispersion: float | None
    eligible: bool
    is_candidate: bool
    kicked_off: bool = False


def load_best_pick_ranking(
    artifacts_root: Path, *, season: Any, week: Any, now: datetime
) -> tuple[tuple[BestPickRank, ...], str | None]:
    path = artifacts_root / "best_pick_ranking" / "latest.json"
    try:
        payload = read_json(path)
    except (OSError, ValueError):
        return (), None
    if season is not None and _number(payload.get("season")) != _number(season):
        return (), None
    if week is not None and _number(payload.get("week")) != _number(week):
        return (), None
    rows: list[BestPickRank] = []
    for item in payload.get("ranking") or []:
        if not isinstance(item, Mapping):
            continue
        spread = _number(item.get("decision_home_spread"))
        side = str(item.get("pick_side") or "")
        if spread is None:
            handicap = ""
        else:
            value = -spread if side == "HOME" else spread
            handicap = "pick'em" if value == 0 else f"{value:+g}"
        probability = _number(item.get("cover_probability"))
        if probability is None:
            continue
        rank_value = _number(item.get("rank"))
        rows.append(
            BestPickRank(
                rank=int(rank_value) if rank_value is not None else None,
                game_id=str(item.get("game_id") or ""),
                matchup=str(item.get("matchup") or ""),
                pick_team=str(item.get("pick_team") or ""),
                pick_spread_text=handicap,
                cover_probability=probability,
                book_dispersion=_number(item.get("book_dispersion")),
                eligible=bool(item.get("eligible")),
                is_candidate=bool(item.get("is_candidate")),
            )
        )
    stamp = payload.get("computed_at_utc")
    as_of = None
    if isinstance(stamp, str):
        parsed = _parse_iso_utc(stamp)
        if parsed is not None:
            as_of = _eastern_clock(parsed.astimezone(ZoneInfo("America/New_York")))
    return tuple(rows), as_of


@dataclass(frozen=True)
class SourcePolicyRow:
    source_id: str
    state: str
    observed_at: str | None
    budget_minutes: int | None
    reason: str
    due_at_utc: str | None = None

    @property
    def neutral_note(self) -> str:
        if self.state == "not_configured":
            return "not set up; the league injury report stands in"
        if self.state == "not_due":
            from zoneinfo import ZoneInfo

            due = _parse_iso_utc(self.due_at_utc or "")
            first = ""
            if due is not None:
                local = due.astimezone(ZoneInfo("America/New_York"))
                period = (
                    "morning" if local.hour < 12 else "afternoon" if local.hour < 18 else "evening"
                )
                first = f", first on {local:%A} {period}"
            return "not due yet; posted about 90 minutes before each kickoff" + first
        return ""

    @property
    def state_label(self) -> str:
        if self.state in {"not_due", "not_configured"}:
            return "NOT DUE YET" if self.state == "not_due" else "NOT SET UP"
        return self.state.replace("_", " ").upper()

    @property
    def observed_at_text(self) -> str:
        if not self.observed_at:
            return "no snapshot"
        parsed = _parse_iso_utc(self.observed_at)
        stamp = parsed.strftime("%Y-%m-%d %H:%M UTC") if parsed is not None else self.observed_at
        return f"as-of {stamp}"

    @property
    def detail_text(self) -> str:

        budget_text = (
            f"budget {self.budget_minutes} min"
            if self.budget_minutes is not None
            else "no declared budget"
        )
        return f"{budget_text}; {self.reason}" if self.reason else budget_text


@dataclass(frozen=True)
class SourcePolicyView:
    card_state: str
    evaluated_at: str | None
    rows: tuple[SourcePolicyRow, ...]
    recorded: bool
    computed_live: bool = False

    @property
    def card_state_label(self) -> str:
        return self.card_state.replace("_", " ").upper()

    @property
    def evaluated_at_text(self) -> str:
        if not self.evaluated_at:
            return ""
        parsed = _parse_iso_utc(self.evaluated_at)
        return parsed.strftime("%Y-%m-%d %H:%M UTC") if parsed is not None else self.evaluated_at


def _default_source_policy_view() -> SourcePolicyView:

    return SourcePolicyView(
        card_state=SOURCE_POLICY_NOT_RECORDED, evaluated_at=None, rows=(), recorded=False
    )


CADENCE_NOTE = (
    "Picks can be updated until each game's own kickoff, or Sunday 4:00 PM ET for games "
    "that start later than that; the pool's lines freeze Tuesday."
)

REFRESH_POLICY_NOTE = (
    "Late-week refreshes re-read each game with the newest lineups and injury reports, "
    "and a pick changes only when the number the model itself gives crosses to the other side. "
    "No rule flips a pick on a line move or on where the money is by itself; those "
    "readings are tracked and shown, not obeyed. Passes run Thursday, Saturday, and "
    "Sunday morning."
)

TIEBREAKER_NOT_PUBLISHED_TEXT = "Tiebreaker not published for this week."

TIEBREAKER_NUDGE_NOTE = (
    "The score rounds the model's projected margin and an adjusted market total to "
    "whole points, keeping the projected winner and our spread pick. The betting "
    "spread is the handicap used to grade the pick, not our predicted winning margin."
)


@dataclass(frozen=True)
class TiebreakerView:
    recorded: bool
    home_team: str
    away_team: str
    market_total: float | None
    blended_total: float | None
    implied_margin: float | None
    guess_home: int | None
    guess_away: int | None
    note: str
    season_error_text: str = ""

    @property
    def matchup_text(self) -> str:
        return f"{self.away_team} at {self.home_team}" if self.recorded else ""

    @property
    def market_total_text(self) -> str:
        return f"{self.market_total:g}" if self.market_total is not None else "--"

    @property
    def blended_total_text(self) -> str:
        return f"{self.blended_total:.2f}" if self.blended_total is not None else "--"

    @property
    def implied_margin_text(self) -> str:
        if self.implied_margin is None:
            return "--"
        favored = self.home_team if self.implied_margin >= 0 else self.away_team
        return f"{favored} by {abs(self.implied_margin):.1f}"

    @property
    def guess_score_text(self) -> str:
        if self.guess_home is None or self.guess_away is None:
            return ""
        return f"{self.home_team} {self.guess_home} - {self.away_team} {self.guess_away}"


def _default_tiebreaker_view() -> TiebreakerView:

    return TiebreakerView(
        recorded=False,
        home_team="",
        away_team="",
        market_total=None,
        blended_total=None,
        implied_margin=None,
        guess_home=None,
        guess_away=None,
        note=TIEBREAKER_NOT_PUBLISHED_TEXT,
    )


WEEK_REFRESH_PASSES: tuple[tuple[str, str, bool], ...] = (
    ("wed", "12:15", False),
    ("wed", "18:15", False),
    ("wed", "19:15", False),
    ("thu", "11:55", False),
    ("thu", "15:00", False),
    ("thu", "15:25", False),
    ("thu", "19:15", False),
    ("fri", "12:40", False),
    ("fri", "13:30", False),
    ("fri", "15:15", False),
    ("fri", "19:00", False),
    ("sat", "10:30", False),
    ("sat", "12:15", False),
    ("sat", "15:50", False),
    ("sat", "19:15", False),
    ("sun", "08:30", False),
    ("sun", "10:00", True),
    ("sun", "11:55", False),
    ("sun", "12:45", False),
    ("sun", "15:00", False),
    ("sun", "15:35", False),
)


@dataclass(frozen=True)
class WeekTimeline:
    summary: str = (
        "Pool lines lock Tuesday at 12:00 PM ET. Each pick is due at its game's "
        "kickoff or Sunday 4:00 PM ET, whichever comes first."
    )
    rule: str = (
        "Pool lines lock Tuesday at 12:00 PM ET. Each pick is due at its game's "
        "kickoff or Sunday 4:00 PM ET, whichever comes first."
    )
    publication: str = "The card's publication time is not recorded."
    refresh_note: str = (
        "Scheduled refresh checks may leave picks unchanged. "
        "The Sunday morning pass also publishes the card."
    )
    remaining: str = "The week's remaining refresh times are not available."
    groups: tuple[tuple[str, tuple[str, ...]], ...] = ()
    deadlines: tuple[tuple[str, str], ...] = ()

    @property
    def text(self) -> str:
        events = " ".join(f"{day}: " + " ".join(lines) for day, lines in self.groups)
        return " ".join(
            (self.rule, self.publication, self.refresh_note, self.remaining, events)
        ).strip()


def _timeline_time(instant: pd.Timestamp) -> str:
    local = instant.tz_convert(PICK_LOCK_TIMEZONE)
    return (
        f"{local:%A} {local.hour % 12 or 12}:{local.minute:02d} "
        f"{'AM' if local.hour < 12 else 'PM'} ET"
    )


def _card_publication_time(forecast_dir: Path | None) -> Any:
    if forecast_dir is None:
        return None
    try:
        report = read_json(forecast_dir / "source_policy.json")
    except (OSError, ValueError):
        return None
    return report.get("evaluated_at_utc") if isinstance(report, dict) else None


def build_week_timeline(
    frame: pd.DataFrame,
    games: tuple[GameRow, ...],
    generated_at: datetime,
    publication_at: Any = None,
) -> WeekTimeline:
    now = pd.Timestamp(generated_at).tz_convert(PICK_LOCK_TIMEZONE)
    published = pd.to_datetime(publication_at, utc=True, errors="coerce")
    publication = (
        f"These picks were formed for publication {_timeline_time(published)}, "
        f"{published.tz_convert(PICK_LOCK_TIMEZONE):%B %d, %Y}."
        if not pd.isna(published)
        else "The card's publication time is not recorded."
    )
    sunday = _week_sunday_lock(frame)
    if not games:
        return WeekTimeline(
            summary="No forecast is available yet, so there are no pick deadlines to show.",
            publication="No forecast is available.",
            remaining="Refresh dates and game deadlines will appear with the forecast.",
        )
    if sunday is None:
        return WeekTimeline(
            summary=(
                "Pool lines lock Tuesday at 12:00 PM ET. Game times are missing, so this "
                "week's pick deadlines cannot be listed."
            ),
            publication=publication,
            remaining="Game times are missing, so this week's dates cannot be listed.",
        )

    tuesday = sunday.tz_convert(PICK_LOCK_TIMEZONE).date() - timedelta(days=5)
    line_lock = pd.Timestamp(
        datetime.combine(tuesday, datetime.min.time(), tzinfo=PICK_LOCK_TIMEZONE)
    ) + pd.Timedelta(hours=12)
    events: list[tuple[pd.Timestamp, str]] = [
        (
            line_lock,
            f"Pool lines {'locked' if line_lock <= now else 'lock'} {_timeline_time(line_lock)}.",
        )
    ]
    future = 0
    next_refresh: pd.Timestamp | None = None
    offsets = {"tue": 0, "wed": 1, "thu": 2, "fri": 3, "sat": 4, "sun": 5, "mon": 6}
    for day, at, publishes in WEEK_REFRESH_PASSES:
        local_date = tuesday + timedelta(days=offsets[day])
        hour, minute = map(int, at.split(":"))
        instant = pd.Timestamp(
            datetime.combine(local_date, datetime.min.time(), tzinfo=PICK_LOCK_TIMEZONE).replace(
                hour=hour, minute=minute
            )
        )
        if instant > now:
            future += 1
            if next_refresh is None or instant < next_refresh:
                next_refresh = instant
            suffix = " and card publication" if publishes else ""
            events.append((instant, f"{_timeline_time(instant)} refresh{suffix}."))

    kickoffs = (
        frame.set_index("game_id")["kickoff"].to_dict()
        if {"game_id", "kickoff"} <= set(frame.columns)
        else {}
    )
    deadlines: list[tuple[str, str]] = []
    missing: list[str] = []
    early_due: list[tuple[pd.Timestamp, str]] = []
    for game in games:
        raw_kickoff = kickoffs.get(game.game_id)
        kickoff = (
            pd.NaT
            if raw_kickoff is None
            else pd.to_datetime(raw_kickoff, utc=True, errors="coerce")
        )
        if pd.isna(kickoff):
            sentence = f"{game.away} at {game.home}: pick deadline not recorded."
            missing.append(sentence)
        else:
            deadline = pick_deadline(kickoff, sunday)
            state = "Pick deadline passed" if deadline <= now else "Pick due"
            early = ", before kickoff" if deadline < kickoff else ""
            sentence = (
                f"{game.away} at {game.home} ({game.weekday_name} game): "
                f"{state} {_timeline_time(deadline)}{early}."
            )
            events.append((deadline, sentence))
            if now < deadline < sunday.tz_convert(PICK_LOCK_TIMEZONE).normalize():
                early_due.append((deadline, f"{game.away} at {game.home}"))
        deadlines.append((game.game_id, sentence))

    grouped: dict[str, list[str]] = {}
    for instant, sentence in sorted(events, key=lambda event: event[0]):
        day_label = instant.tz_convert(PICK_LOCK_TIMEZONE).strftime("%A, %B %d")
        grouped.setdefault(day_label, []).append(sentence)
    if missing:
        grouped["Game times not recorded"] = missing
    summary = " ".join(
        (
            f"Pool lines {'locked' if line_lock <= now else 'lock'} {_timeline_time(line_lock)}.",
            "Each pick is due at its game's kickoff, or Sunday 4:00 PM ET, whichever comes first.",
            *_early_due_text(early_due),
            (
                f"Picks can still change; the next check is {_timeline_time(next_refresh)}."
                if next_refresh is not None
                else "No more checks are scheduled this week."
            ),
        )
    )
    return WeekTimeline(
        summary=summary,
        publication=publication,
        remaining=(
            "Refresh passes still to come:"
            if future
            else "No scheduled refresh passes remain for this week."
        ),
        groups=tuple((day, tuple(lines)) for day, lines in grouped.items()),
        deadlines=tuple(deadlines),
    )


def _early_due_text(early_due: list[tuple[pd.Timestamp, str]]) -> tuple[str, ...]:
    if not early_due:
        return ()
    listed = "; ".join(
        f"{matchup} by {_timeline_time(deadline)}" for deadline, matchup in sorted(early_due)
    )
    count = len(early_due)
    noun = "pick is" if count == 1 else "picks are"
    return (f"Enter these first, {count} {noun} due before Sunday: {listed}.",)


RIVAL_RULES_TITLE = "Rival rules"

RIVAL_RULES_NONE_RECORDED = (
    "Other ways of picking are written down when the pool's lines lock. "
    "None are recorded for this week yet."
)

RIVAL_RULES_METHOD_NOTE = (
    "Every rule here was written down at the same moment as the card, off the same lines, "
    "before any game kicked off. None of them can be changed once the games start."
)

RIVAL_RULES_RECORD_PENDING = "Nothing settled yet."


@dataclass(frozen=True)
class RivalRuleRow:
    name: str
    differs: int
    paired: int
    games_text: str
    record_text: str = ""

    @property
    def differs_text(self) -> str:
        return f"{self.differs} of {self.paired}"


@dataclass(frozen=True)
class RivalRulesPanel:
    recorded: bool
    summary: str
    count_text: str = ""
    rows: tuple[RivalRuleRow, ...] = ()
    single_game_line: str | None = None
    method_note: str = RIVAL_RULES_METHOD_NOTE


def _default_rival_rules() -> RivalRulesPanel:

    return RivalRulesPanel(recorded=False, summary=RIVAL_RULES_NONE_RECORDED)


def _week_ledger_rows(ledger: pd.DataFrame, *, season: Any, week: Any) -> pd.DataFrame:

    if ledger.empty or season is None or week is None:
        return ledger.iloc[0:0]
    if "season" not in ledger.columns or "week" not in ledger.columns:
        return ledger.iloc[0:0]
    same_season = pd.to_numeric(ledger["season"], errors="coerce").eq(float(season))
    same_week = pd.to_numeric(ledger["week"], errors="coerce").eq(float(week))
    return ledger.loc[same_season & same_week]


def _matchup_label(away: Any, home: Any) -> str:

    return f"{away} at {home}"


def _side_team(entry: Any) -> str:

    return str(entry.home_team) if str(entry.pick_side) == "HOME" else str(entry.away_team)


def _build_rival_rules(
    paper_decisions: pd.DataFrame,
    challenger_decisions: pd.DataFrame,
    outcomes: pd.DataFrame,
    *,
    season: Any,
    week: Any,
) -> RivalRulesPanel:

    played = _week_ledger_rows(paper_decisions, season=season, week=week)
    rivals = _week_ledger_rows(challenger_decisions, season=season, week=week)
    if played.empty or rivals.empty or "challenger_id" not in rivals.columns:
        return _default_rival_rules()

    played_side = dict(
        zip(played["game_id"].astype(str), played["pick_side"].astype(str), strict=False)
    )
    rows: list[RivalRuleRow] = []
    contested: dict[str, int] = {}
    single_games: dict[str, int] = {}
    single_count = 0
    full_count = 0
    for challenger_id, group in rivals.groupby("challenger_id", sort=True):
        paired = group.loc[group["game_id"].astype(str).isin(played_side)]
        if paired.empty:
            continue
        name = CHALLENGER_DISPLAY_NAMES.get(
            str(challenger_id), humanize_identifier(str(challenger_id))
        )
        if len(paired) < len(played_side):
            single_count += 1
            for entry in paired.itertuples():
                matchup = _matchup_label(entry.away_team, entry.home_team)
                single_games[matchup] = single_games.get(matchup, 0) + 1
            continue
        full_count += 1
        differing_ids = [
            str(entry.game_id)
            for entry in paired.itertuples()
            if str(entry.pick_side) != played_side[str(entry.game_id)]
        ]
        for entry in paired.itertuples():
            if str(entry.game_id) in differing_ids:
                matchup = _matchup_label(entry.away_team, entry.home_team)
                contested[matchup] = contested.get(matchup, 0) + 1
        if not differing_ids:
            continue
        diff_subset = paired.loc[paired["game_id"].astype(str).isin(differing_ids)]
        card_subset = played.loc[played["game_id"].astype(str).isin(differing_ids)]
        rule_wins, rule_losses, rule_pushes, _rule_pending = _grade_decisions(diff_subset, outcomes)
        card_wins, card_losses, card_pushes, _card_pending = _grade_decisions(card_subset, outcomes)
        settled_so_far = rule_wins + rule_losses + rule_pushes
        record_text = (
            f"{_record_text(rule_wins, rule_losses, rule_pushes)} so far, "
            f"card {_record_text(card_wins, card_losses, card_pushes)} on those games"
            if settled_so_far
            else RIVAL_RULES_RECORD_PENDING
        )
        diff_pairs = sorted(
            (_matchup_label(entry.away_team, entry.home_team), _side_team(entry))
            for entry in diff_subset.itertuples()
        )
        games_text = ", ".join(f"{matchup} ({team})" for matchup, team in diff_pairs)
        rows.append(
            RivalRuleRow(
                name=name,
                differs=len(differing_ids),
                paired=len(paired),
                games_text=games_text,
                record_text=record_text,
            )
        )

    if not rows and not single_count and not full_count:
        return _default_rival_rules()

    mirror_count = full_count - len(rows)
    if rows:
        summary = (
            f"Of the {full_count} that {'picks' if full_count == 1 else 'pick'} a whole card, "
            f"{len(rows)} {'takes' if len(rows) == 1 else 'take'} a different team "
            "somewhere this week."
        )
    elif full_count:
        summary = "Every rule that picks a whole card agrees with the card this week."
    else:
        summary = "None of them picks a whole card this week."
    if contested:
        matchup, count = max(sorted(contested.items()), key=lambda item: item[1])
        if count > 1:
            summary += (
                f" {matchup} is the pick they argue with most: "
                f"{count} of the {full_count} take the other side."
            )
    if rows and mirror_count == 1:
        summary += " 1 other rule agrees with the card on every game this week."
    elif rows and mirror_count > 1:
        summary += f" {mirror_count} other rules agree with the card on every game this week."
    single_line = None
    if single_count:
        listed = ", ".join(
            f"{matchup} ({count})"
            for matchup, count in sorted(single_games.items(), key=lambda item: (-item[1], item[0]))
        )
        single_line = (
            f"{single_count} more rules name a single game each rather than a whole card: {listed}."
            if single_count != 1
            else f"1 more rule names a single game rather than a whole card: {listed}."
        )
    total = full_count + single_count
    return RivalRulesPanel(
        recorded=True,
        summary=summary,
        count_text=f"{total} recorded beside this week's card",
        rows=tuple(sorted(rows, key=lambda row: (-row.differs, row.name))),
        single_game_line=single_line,
    )


WEEK_CHANGES_TITLE = "What changed this week"

WEEK_CHANGES_NONE = (
    "Nothing has moved since Tuesday's lock: every pick above is the one you already had."
)

WEEK_CHANGES_NO_LOCK = (
    "Tuesday's locked card is not on file for this week, so there is nothing yet to compare "
    "today's picks against."
)

WEEK_CHANGES_METHOD_NOTE = (
    "Tuesday's card is the one written down when the pool's lines locked. This list is rebuilt "
    "against it every time the picks are published, so a change can only be added, never "
    "quietly dropped."
)

_LATE_WEEK_CHANGE_REASONS: dict[str, str] = {
    MOVEMENT_POLICY_MODEL_ONLY: "The computer's own read on this game moved.",
    MOVEMENT_POLICY_MOVEMENT: "The market took this line a full point and the card followed it.",
    LATE_WEEK_LEADER_MEDIAN_FOLLOW_POLICY: (
        "The books that move first took this line a full point, and the card followed them."
    ),
    LATE_WEEK_FOLLOW_NEWS_VETO_POLICY: FOLLOW_NEWS_VETO_REASON,
    HANDLE_FOLLOW_POLICY: f"{HANDLE_FOLLOW_REASON}.",
    ROOKIE_CREW_POLICY: ROOKIE_CREW_REASON,
}


@dataclass(frozen=True)
class WeekChangeRow:
    game_id: str
    matchup: str
    when_text: str
    was_team: str
    was_best: bool
    now_team: str
    now_best: bool
    reason: str
    ahead_of_board: bool = False

    @property
    def side_moved(self) -> bool:
        return self.was_team != self.now_team


@dataclass(frozen=True)
class NumberMoveRow:
    game_id: str
    matchup: str
    pick_team: str
    pool_number_text: str
    books_now_text: str
    toward_pick_points: float
    is_best: bool = False

    @property
    def sentence(self) -> str:
        size = move_size_words(abs(self.toward_pick_points))
        direction = "toward" if self.toward_pick_points > 0 else "away from"
        best = " (Best Pick)" if self.is_best else ""
        return (
            f"{self.matchup}: still {self.pick_team} {self.pool_number_text} in the pool{best}. "
            f"The market has moved {size} {direction} {self.pick_team} since Tuesday; "
            f"books now have {self.books_now_text}."
        )


@dataclass(frozen=True)
class WeekChangesPanel:
    comparable: bool = False
    summary: str = WEEK_CHANGES_NO_LOCK
    count_text: str = ""
    rows: tuple[WeekChangeRow, ...] = ()
    method_note: str = WEEK_CHANGES_METHOD_NOTE
    catch_up_note: str = ""
    number_moves: tuple[NumberMoveRow, ...] = ()


def _default_week_changes() -> WeekChangesPanel:

    return WeekChangesPanel()


def _recorded_card_states(
    paper_decisions: pd.DataFrame,
    artifacts_root: Path,
    *,
    season: Any,
    week: Any,
) -> list[tuple[Any, dict[str, dict[str, Any]]]]:

    frames = [_week_ledger_rows(paper_decisions, season=season, week=week)]
    for path in sorted((artifacts_root / "clv_ledger").glob("decisions.*.bak.parquet")):
        try:
            frames.append(_week_ledger_rows(pd.read_parquet(path), season=season, week=week))
        except (OSError, ValueError):
            continue
    populated = [frame for frame in frames if not frame.empty]
    if not populated:
        return []
    combined = pd.concat(populated, ignore_index=True)
    combined["recorded_at_utc"] = _utc_timestamp(combined["recorded_at_utc"])
    combined = combined.dropna(subset=["recorded_at_utc"]).drop_duplicates(
        subset=["recorded_at_utc", "game_id"], keep="last"
    )
    states: list[tuple[Any, dict[str, dict[str, Any]]]] = []
    for recorded_at, group in combined.groupby("recorded_at_utc", sort=True):
        states.append(
            (recorded_at, {str(row["game_id"]): dict(row) for _, row in group.iterrows()})
        )
    return states


def _late_week_change_reason(
    revision: Mapping[str, Any],
    *,
    home: str = "",
    away: str = "",
    factor_move: FactorMove | None = None,
) -> str:

    policy = str(revision.get("movement_policy") or "")
    if factor_move is not None and policy == MOVEMENT_POLICY_MODEL_ONLY:
        sentence = factor_move_sentence(factor_move)
    else:
        sentence = _LATE_WEEK_CHANGE_REASONS.get(policy, "A late-week check moved this pick.")
    referee = str(revision.get("rookie_crew_referee") or "")
    if referee and policy == ROOKIE_CREW_POLICY:
        sentence += f" {referee} has the whistle."
    return sentence


late_week_change_reason = _late_week_change_reason


def _latest_revision_by_game(revisions: pd.DataFrame) -> dict[str, dict[str, Any]]:

    if revisions.empty:
        return {}
    if "game_id" not in revisions.columns or "revision_recorded_at_utc" not in revisions.columns:
        return {}
    ordered = revisions.sort_values("revision_recorded_at_utc")
    latest: dict[str, dict[str, Any]] = {}
    for _, row in ordered.iterrows():
        latest[str(row["game_id"])] = dict(row)
    return latest


def _revision_side(revision: Mapping[str, Any] | None, key: str) -> str:

    if revision is None:
        return ""
    side = str(revision.get(key) or "")
    return side if side in ("HOME", "AWAY") else ""


def _played_side_overrides(
    artifacts_root: Path, *, season: Any, week: Any
) -> dict[str, dict[str, Any]]:

    if season is None or week is None:
        return {}
    try:
        revisions = _week_ledger_rows(load_pick_revisions(artifacts_root), season=season, week=week)
    except (ValueError, OSError):
        return {}
    return _latest_revision_by_game(revisions)


def _played_pick(
    row: pd.Series,
    revision: Mapping[str, Any],
    bands: Any,
) -> tuple[str, float, str] | None:

    side = _revision_side(revision, "new_pick_side")
    if not side:
        return None
    team = str(row["home_team"]) if side == "HOME" else str(row["away_team"])
    board_team, _board_probability = pick_side(row)
    if team == board_team:
        return None
    home_probability = _number(revision.get("new_home_cover_probability"))
    stated = (
        None
        if home_probability is None
        else (home_probability if side == "HOME" else 1.0 - home_probability)
    )
    if stated is None or stated < PICK_SIDE_FLOOR:
        return team, PICK_SIDE_FLOOR, confidence_word(PICK_SIDE_FLOOR, bands)
    return team, stated, confidence_word(stated, bands)


def _raw_read_team(game: GameRow, raw_home_cover_probability: float | None) -> str:

    if raw_home_cover_probability is None:
        return ""
    return game.home if raw_home_cover_probability >= 0.5 else game.away


def _recorded_change_reason(
    game: GameRow,
    recorded: Mapping[str, Any],
    locked: Mapping[str, Any],
    *,
    side_moved: bool,
    best_pick_note: str,
    raw_home_cover_probability: float | None = None,
) -> str:

    if not side_moved:
        return best_pick_note or "The star moved with the card."
    names = " and ".join(game.flip_member_labels)
    fires_now = bool(recorded.get("composed_overlay_flip"))
    fired_tuesday = bool(locked.get("composed_overlay_flip"))
    raw_team = _raw_read_team(game, raw_home_cover_probability)
    if fires_now and not fired_tuesday:
        lead = (
            f"A situational adjustment now fires here: {names}."
            if names
            else "A situational adjustment now fires on this game."
        )
        if raw_team and raw_team != game.pick_team:
            lead += (
                f" The computer's own read still favours {raw_team}, so the card is taken "
                "the other way."
            )
        return lead
    if fired_tuesday and not fires_now:
        lead = "The situational adjustment behind Tuesday's pick no longer fires here."
        if raw_team and raw_team == game.pick_team:
            lead += f" The card is back on the computer's own read, {raw_team}."
        return lead
    if str(recorded.get("decision_policy_id") or "") != str(locked.get("decision_policy_id") or ""):
        return (
            f"More situational adjustments were switched on this week: {names}."
            if names
            else "More situational adjustments were switched on this week."
        )
    return f"The computer's own read on this game moved to {game.pick_team}."


def _star_move_note(
    game: GameRow,
    best_pick_note: str,
    *,
    matchups: dict[str, str],
    starred_tuesday: str | None,
    starred_now: str | None,
) -> str:

    if game.is_best:
        came_from = matchups.get(starred_tuesday or "")
        lead = f"The star moved here from {came_from}." if came_from else "The star moved here."
        return f"{lead} {best_pick_note}".strip()
    went_to = matchups.get(starred_now or "")
    return f"The star moved to {went_to}." if went_to else "This is no longer the starred pick."


def _pool_line_lock_index(states: list[tuple[Any, dict[str, dict[str, Any]]]]) -> int:

    for index, (_, rows) in enumerate(states):
        spreads = [_number(row.get("decision_home_spread")) for row in rows.values()]
        if spreads and all(
            value is not None
            and abs(value * 2 - round(value * 2)) < 1e-9
            and round(value * 2) % 2 == 1
            for value in spreads
        ):
            return index
    return 0


def _week_change_summary(rows: tuple[WeekChangeRow, ...], n_games: int) -> tuple[str, str]:

    if not rows:
        return WEEK_CHANGES_NONE, "Nothing moved"
    sides = sum(1 for row in rows if row.side_moved)
    tail = " Each one is listed below, in the order it happened."
    if not sides:
        return f"Every side is still Tuesday's; only the star moved.{tail}", "Star moved"
    verb = "have" if sides != 1 else "has"
    star = ", and the star moved to a different game" if sides != len(rows) else ""
    return (
        f"{sides} of this week's {count_noun(n_games, 'pick')} {verb} changed side since Tuesday's "
        f"lock{star}.{tail}",
        f"{sides} of {n_games} moved",
    )


def _catch_up_note(rows: tuple[WeekChangeRow, ...]) -> str:

    behind = [row.matchup for row in rows if row.ahead_of_board]
    if not behind:
        return ""
    named = behind[0] if len(behind) == 1 else " and ".join((", ".join(behind[:-1]), behind[-1]))
    return (
        f"The picks table higher up this page has not caught up yet on {named}. "
        "Where the two disagree, the side in this table is the one being played."
    )


def _build_week_changes(
    games: tuple[GameRow, ...],
    paper_decisions: pd.DataFrame,
    artifacts_root: Path,
    *,
    season: Any,
    week: Any,
    best_pick_note: str,
    published_at: Any,
    data_root: Path | None = None,
    raw_probabilities: Mapping[str, float] | None = None,
    calibrated: bool = False,
) -> WeekChangesPanel:

    if not games:
        return _default_week_changes()
    try:
        revisions = _week_ledger_rows(load_pick_revisions(artifacts_root), season=season, week=week)
    except (ValueError, OSError):
        revisions = pd.DataFrame()
    raw_probabilities = dict(raw_probabilities or {})
    factor_moves: dict[str, FactorMove] = {}
    if data_root is not None and not revisions.empty:
        try:
            factor_moves = model_only_factor_moves(
                revisions, artifacts_root=artifacts_root, data_root=data_root
            )
        except Exception:
            factor_moves = {}
    latest_revisions = _latest_revision_by_game(revisions)
    states = _recorded_card_states(paper_decisions, artifacts_root, season=season, week=week)
    published = _utc_timestamp(published_at)
    locked_state: dict[str, dict[str, Any]]
    later_states: list[tuple[Any, dict[str, dict[str, Any]]]]
    if states:
        lock_index = _pool_line_lock_index(states)
        locked_state = states[lock_index][1]
        later_states = states[lock_index + 1 :]
        fallback_when = states[0][0]
    elif latest_revisions:
        locked_state = {
            game_id: {"pick_side": _revision_side(revision, "previous_pick_side")}
            for game_id, revision in latest_revisions.items()
        }
        later_states = []
        fallback_when = published
    else:
        return _default_week_changes()
    matchups = {game.game_id: _matchup_label(game.away, game.home) for game in games}
    starred_tuesday = next(
        (game_id for game_id, row in locked_state.items() if bool(row.get("is_best_pick"))), None
    )
    starred_now = next((game.game_id for game in games if game.is_best), None)

    dated: list[tuple[Any, WeekChangeRow]] = []
    number_moves: list[NumberMoveRow] = []
    for game in games:
        locked = locked_state.get(game.game_id)
        if locked is None:
            continue
        was_side = str(locked.get("pick_side") or "")
        if was_side not in ("HOME", "AWAY"):
            continue
        was_team = game.home if was_side == "HOME" else game.away
        was_best = bool(locked.get("is_best_pick"))
        revision = latest_revisions.get(game.game_id)
        board_side = "HOME" if game.pick_team == game.home else "AWAY"
        played_side = (
            board_side if calibrated else _revision_side(revision, "new_pick_side") or board_side
        )
        ahead_of_board = played_side != board_side
        now_team = game.home if played_side == "HOME" else game.away
        side_moved = was_team != now_team
        if (
            not side_moved
            and not ahead_of_board
            and not game.final
            and game.market_move_toward_pick is not None
        ):
            number_moves.append(
                NumberMoveRow(
                    game_id=game.game_id,
                    matchup=_matchup_label(game.away, game.home),
                    pick_team=game.pick_team,
                    pool_number_text=game.pick_spread_text,
                    books_now_text=game.market_now_text,
                    toward_pick_points=game.market_move_toward_pick,
                    is_best=game.is_best,
                )
            )
        if not side_moved and was_best == game.is_best:
            continue
        when, reason = _week_change_attribution(
            game,
            locked,
            now_side=played_side,
            side_moved=side_moved,
            later_states=later_states,
            revisions=revisions,
            best_pick_note=_star_move_note(
                game,
                best_pick_note,
                matchups=matchups,
                starred_tuesday=starred_tuesday,
                starred_now=starred_now,
            ),
            factor_move=factor_moves.get(game.game_id),
            raw_home_cover_probability=raw_probabilities.get(game.game_id),
        )
        if calibrated and side_moved:
            reason = f"The updated cover chance favours {now_team}."
        moved_at = when if when is not None else published
        known = not pd.isna(moved_at)
        dated.append(
            (
                moved_at if known else fallback_when,
                WeekChangeRow(
                    game_id=game.game_id,
                    matchup=_matchup_label(game.away, game.home),
                    when_text=_timeline_time(moved_at) if known else "since Tuesday",
                    was_team=was_team,
                    was_best=was_best,
                    now_team=now_team,
                    now_best=game.is_best,
                    reason=reason,
                    ahead_of_board=ahead_of_board,
                ),
            )
        )

    rows = tuple(row for _when, row in sorted(dated, key=lambda entry: entry[0]))
    summary, count_text = _week_change_summary(rows, len(games))
    return WeekChangesPanel(
        comparable=True,
        summary=summary,
        count_text=count_text,
        rows=rows,
        catch_up_note=_catch_up_note(rows),
        number_moves=tuple(
            sorted(number_moves, key=lambda move: abs(move.toward_pick_points), reverse=True)
        ),
    )


def _week_change_attribution(
    game: GameRow,
    locked: Mapping[str, Any],
    *,
    now_side: str,
    side_moved: bool,
    later_states: list[tuple[Any, dict[str, dict[str, Any]]]],
    revisions: pd.DataFrame,
    best_pick_note: str,
    factor_move: FactorMove | None = None,
    raw_home_cover_probability: float | None = None,
) -> tuple[Any, str]:

    if side_moved and not revisions.empty:
        mine = revisions.loc[
            revisions["game_id"].astype(str).eq(game.game_id)
            & revisions["new_pick_side"].astype(str).eq(now_side)
        ]
        if not mine.empty:
            latest = dict(mine.sort_values("revision_recorded_at_utc").iloc[-1])
            moved_at = _utc_timestamp(latest.get("revision_recorded_at_utc"))
            return (
                None if pd.isna(moved_at) else moved_at,
                _late_week_change_reason(
                    latest, home=game.home, away=game.away, factor_move=factor_move
                ),
            )
    for recorded_at, state in later_states:
        recorded = state.get(game.game_id)
        if recorded is None:
            continue
        if side_moved and str(recorded.get("pick_side") or "") != now_side:
            continue
        if not side_moved and bool(recorded.get("is_best_pick")) != game.is_best:
            continue
        return recorded_at, _recorded_change_reason(
            game,
            recorded,
            locked,
            side_moved=side_moved,
            best_pick_note=best_pick_note,
            raw_home_cover_probability=raw_home_cover_probability,
        )
    on_the_board = {
        "composed_overlay_flip": bool(game.flip_member_labels),
        "decision_policy_id": locked.get("decision_policy_id"),
    }
    return None, _recorded_change_reason(
        game,
        on_the_board,
        locked,
        side_moved=side_moved,
        best_pick_note=best_pick_note,
        raw_home_cover_probability=raw_home_cover_probability,
    )


@dataclass(frozen=True)
class BoardContent:
    season: int | None
    week: int | None
    game_type: str
    week_label: str
    generated_at: datetime
    generated_at_text: str

    games: tuple[GameRow, ...]
    best_pick_game_id: str | None
    best_pick_note: str
    flip_count: int
    strong_count: int

    headline: HeadlineStats
    policy: PolicyNote
    dives: tuple[GameDive, ...]
    findings: tuple[Finding, ...]
    disclaimer: Disclaimer
    ticker_chrome: TickerChrome
    link_preview: LinkPreview
    calibrated_probability: bool = False
    season_record: SeasonRecordStrip | None = None
    pool_line_note: str = ""
    pool_outlook: PoolOutlook | None = None
    confidence_legend_text: str = ""
    injury_note: str = "Whether injury reports informed these picks was not recorded."
    injury_coverage_note: str = ""
    best_pick_ranking: tuple[BestPickRank, ...] = ()
    best_pick_ranking_as_of: str | None = None
    best_pick_gap_points: float | None = None
    week_timeline: WeekTimeline = field(default_factory=WeekTimeline)
    refresh_lines: tuple[str, ...] = ()
    source_policy: SourcePolicyView = field(default_factory=_default_source_policy_view)
    tiebreaker: TiebreakerView = field(default_factory=_default_tiebreaker_view)
    rivals: RivalRulesPanel = field(default_factory=_default_rival_rules)
    week_changes: WeekChangesPanel = field(default_factory=_default_week_changes)
    side_pot_text: str = ""
    side_pot_guess: int | None = None

    @property
    def pick_lock_note(self) -> str | None:
        return pick_lock_window_text(self.games)

    @property
    def injury_state_label(self) -> str:

        return injury_report_state(self.injury_note)[0]

    @property
    def injury_state_class(self) -> str:

        return injury_report_state(self.injury_note)[1]


def _load_overlay_subset_composition_summary(artifacts_root: Path) -> dict[str, Any] | None:
    directories = artifact_directories(artifacts_root / "overlay_subset_composition", "result.json")
    for directory in directories:
        try:
            return read_json(directory / "result.json")
        except (ValueError, OSError):
            continue
    return None


@dataclass(frozen=True)
class NumberProvenance:
    label: str
    source: str
    model_id: str | None
    matches_active: bool
    detail: str


class NumberProvenanceError(RuntimeError):
    pass


def verify_number_provenance(artifacts_root: Path) -> tuple[NumberProvenance, ...]:

    active = load_active_ats_model(artifacts_root)
    if not active:
        raise NumberProvenanceError(
            "No synchronized active model at artifacts/active_ats_model.json -- "
            "cannot verify any published number's provenance. Run the model "
            "activation step before publishing."
        )
    active_model_id = str(active.get("model_id") or "unknown")
    results: list[NumberProvenance] = []

    try:
        baseline = load_baseline_measurement(artifacts_root, active)
    except ValueError as exc:
        raise NumberProvenanceError(
            "The opener baseline has not been verified for the current model. "
            "Recompute the opener evaluation using the current model's recipe "
            "before publishing (docs/opener_evaluation.md)."
        ) from exc
    opener_directory = baseline.directory
    opener_source = str(opener_directory.resolve().relative_to(artifacts_root.resolve())).replace(
        "\\", "/"
    )
    results.append(
        NumberProvenance(
            label="opener baseline and interval",
            source=opener_source,
            model_id=active_model_id,
            matches_active=True,
            detail=f"opener evaluation {opener_directory.name}",
        )
    )

    composition_match = find_matching_overlay_composition(artifacts_root, active)
    if composition_match is None or baseline.played_accuracy is None:
        raise NumberProvenanceError(
            f"Composition artifact for opener evaluation {opener_directory.name} "
            f"has not been scored yet; active model is {active_model_id[:8]}… -- "
            "the played-policy archive score would fall back to a stale figure. "
            "Rerun scripts/overlay_subset_composition.py."
        )
    _composition_payload, composition_directory = composition_match
    composition_source = str(
        composition_directory.resolve().relative_to(artifacts_root.resolve())
    ).replace("\\", "/")
    results.append(
        NumberProvenance(
            label="played-policy archive score",
            source=composition_source,
            model_id=active_model_id,
            matches_active=True,
            detail=f"overlay subset composition {composition_directory.name}",
        )
    )

    try:
        load_public_board_artifacts(artifacts_root)
    except ValueError as exc:
        raise NumberProvenanceError(f"Per-pick probabilities: {exc}") from exc
    forecast_directory = active_artifact_path(artifacts_root, active, "weekly_forecast")
    forecast_source = (
        str(forecast_directory.relative_to(artifacts_root.resolve())).replace("\\", "/")
        if forecast_directory is not None
        else "weekly forecast"
    )
    results.append(
        NumberProvenance(
            label="per-pick probabilities",
            source=forecast_source,
            model_id=active_model_id,
            matches_active=True,
            detail="active model's own linked weekly forecast",
        )
    )

    return tuple(results)


def _served_path_loso_record(
    artifacts_root: Path, active: Mapping[str, Any]
) -> tuple[float, str] | None:
    pointer_path = Path(artifacts_root) / "active_pick_probability.json"
    if not pointer_path.is_file():
        return None
    try:
        pointer: Any = read_json(pointer_path)
    except (OSError, ValueError):
        return None
    if not isinstance(pointer, Mapping):
        return None
    if str(pointer.get("active_model_id") or "") != str(active.get("model_id") or ""):
        return None
    relative = str(pointer.get("artifact") or "")
    if not relative:
        return None
    try:
        metadata: Any = read_json(Path(artifacts_root) / relative / "metadata.json")
    except (OSError, ValueError):
        return None
    if not isinstance(metadata, Mapping):
        return None
    records = metadata.get("records")
    record = records.get("calibrated_out_of_season") if isinstance(records, Mapping) else None
    if not isinstance(record, str) or "-" not in record:
        return None
    wins_raw, _, losses_raw = record.partition("-")
    try:
        wins, losses = int(wins_raw), int(losses_raw)
    except ValueError:
        return None
    games = wins + losses
    if games <= 0:
        return None
    record = f"{wins:,}-{losses:,} across {count_noun(games, 'past game', grouped=True)}"
    return wins / games, record


def _served_path_decisive_record(
    artifacts_root: Path, active: Mapping[str, Any]
) -> tuple[int, int, int] | None:
    model_id = str(active.get("model_id") or "")
    if not model_id:
        return None
    root = Path(artifacts_root) / "pooled_signal"
    if not root.is_dir():
        return None
    for directory in sorted(root.iterdir(), reverse=True):
        results_path = directory / "results.json"
        if not results_path.is_file():
            continue
        try:
            payload: Any = read_json(results_path)
        except (OSError, ValueError):
            continue
        if not isinstance(payload, Mapping):
            continue
        provenance = payload.get("provenance")
        if not isinstance(provenance, Mapping):
            continue
        if str(provenance.get("active_model_id") or "") != model_id:
            continue
        try:
            cal_wins = int(payload["decisive_calibrated_wins"])
            model_wins = int(payload["decisive_model_wins"])
            games = int(payload["decisive_games"])
        except (KeyError, TypeError, ValueError):
            return None
        if games <= 0 or cal_wins < 0 or model_wins < 0:
            return None
        if cal_wins + model_wins != games:
            return None
        return cal_wins, model_wins, games
    return None


def _build_headline_stats(
    artifacts_root: Path,
    active: Mapping[str, Any],
    *,
    prospective_scoreboard: ProspectiveScoreboard,
    calibration: PickProbabilityModel | None = None,
) -> HeadlineStats:
    method = str(active.get("method") or "")
    feature_profile = active.get("feature_profile")
    regressor = str(active.get("regressor") or "")
    model_id = active.get("model_id")
    model_method_label = (
        f"{humanize_identifier(str(feature_profile))} "
        f"({humanize_identifier(method)} {humanize_identifier(regressor)})"
    ).strip()

    synced_at_text: str | None = None
    synced_raw = active.get("activated_at_utc")
    if isinstance(synced_raw, str):
        try:
            synced_at_text = datetime.fromisoformat(synced_raw).strftime("%Y-%m-%d %H:%M UTC")
        except ValueError:
            synced_at_text = None

    composition_match = find_matching_overlay_composition(artifacts_root, active)
    summary = composition_match[0] if composition_match is not None else None

    prior_chain_fraction = None
    if summary is not None:
        retired_members = {
            "coach_fade_overlay",
            "division_revenge_tilt_overlay",
            "player_arrests_back_side_policy",
            "spread_gap_zone_fade_overlay",
        }
        for subset in summary.get("subsets", []):
            if isinstance(subset, Mapping) and set(subset.get("members", [])) == retired_members:
                prior_chain_fraction = _number(subset.get("candidate_accuracy"))
                break
    prior_chain_pct = prior_chain_fraction * 100 if prior_chain_fraction is not None else None

    scored_games = _number((summary or {}).get("n_scored_games"))
    scored_games_int = int(scored_games) if scored_games is not None else None

    try:
        baseline = load_baseline_measurement(artifacts_root, active)
    except ValueError:
        baseline = None
    raw_model_ci = (
        (baseline.season_interval[0] * 100, baseline.season_interval[1] * 100)
        if baseline is not None and baseline.season_interval is not None
        else None
    )

    historical = active.get("historical_evaluation")
    historical = historical if isinstance(historical, Mapping) else {}
    close_accuracy = _number(historical.get("accuracy"))
    close_correct = _number(historical.get("correct"))
    close_games = _number(historical.get("games"))
    intervals = historical.get("intervals")
    week_interval = intervals.get("week") if isinstance(intervals, Mapping) else None
    close_ci: tuple[float, float] | None = None
    if isinstance(week_interval, Mapping):
        lower, upper = _number(week_interval.get("lower")), _number(week_interval.get("upper"))
        if lower is not None and upper is not None:
            close_ci = (lower * 100, upper * 100)
    close_grade_pct = close_accuracy * 100 if close_accuracy is not None else None

    served_union = load_served_union_measurement(artifacts_root, active)
    served_loso = _served_path_loso_record(artifacts_root, active)
    decisive = _served_path_decisive_record(artifacts_root, active)
    decisive_text = ""
    if served_loso is not None and decisive is not None:
        decisive_text = (
            f" When the card disagreed with the model alone "
            f"({count_noun(decisive[2], 'past game', grouped=True)}), "
            f"the card's side won {decisive[0]:,} of them."
        )
    if served_loso is not None:
        played_union_fraction, served_loso_text = served_loso
        played_card_pct = played_union_fraction * 100
        played_card_stale = False
        played_games_text = served_loso_text
    elif served_union is not None:
        played_union_fraction = served_union.accuracy
        played_card_pct = played_union_fraction * 100
        played_card_stale = False
        played_games_text = count_noun(served_union.scored_games, "game", grouped=True)
    else:
        played_card_pct = None
        played_card_stale = True
        played_games_text = "an unpublished count of games"
    games_text = (
        count_noun(scored_games_int, "paired game", grouped=True)
        if scored_games_int is not None
        else "an unpublished count of paired games"
    )
    played_card_caption = (
        (
            f"Opener-graded accuracy, {played_games_text} -- each past season scored "
            "by a model fit that had not seen it, the served adjustments only."
            f"{decisive_text}"
            if served_loso is not None
            else f"Opener-graded accuracy across {played_games_text} from the past -- "
            "the full set of adjustments that is actually on the board this week, "
            "not a hypothetical."
        )
        if not played_card_stale
        else "Archive score not recomputed for this model yet."
    )
    played_card_foot_text = (
        (
            f"{served_loso_text} · the served card held out, opener-graded"
            if served_loso is not None
            else f"{played_games_text} graded at the opener · the card as played"
        )
        if not played_card_stale
        else "archive score not recomputed for this model"
    )
    prior_chain_text = (
        f"{prior_chain_pct:.1f}%" if prior_chain_pct is not None else "not yet measured"
    )
    selection_caveat_text = (
        "This record holds each past season out in turn instead of naming the best "
        f"of {OVERLAY_UNION_SUBSET_COUNT} correlated subsets "
        "of the same adjustment rules. The spread-only adjustment was retired because "
        "it lacks an explained mechanism. This is not a prospective expectation. "
        f"The planning figure remains {PLAYED_CARD_EXPECTATION_PERCENT}%. The current "
        f"card is tracked on fresh paired games against the former four-adjustment card "
        f"({prior_chain_text} in this archive)."
    )
    gate_text = rule_gate_sentence(artifacts_root)
    if gate_text:
        selection_caveat_text = f"{selection_caveat_text} {gate_text}"
    if calibration is not None and calibration.consensus_gap is not None:
        from nfl_ats.consensus import release
        from nfl_ats.data import DataContractError

        if calibration.reference is None:
            raise DataContractError("Missing reference for the consensus evaluation")
        consensus = release(artifacts_root, calibration.reference)
        if consensus is None or consensus["artifact"] != calibration.artifact:
            raise DataContractError("The historical record and served consensus model differ")
        metrics = consensus["forward"]["metrics"]["challenger"]
        count = int(metrics["games"])
        wins = int(metrics["correct"])
        first, last = min(consensus["seasons"]), max(consensus["seasons"])
        played_card_pct = 100.0 * wins / count
        played_card_stale = False
        played_card_caption = (
            f"The broader market model picked {wins} of {count} games correctly at opening "
            f"spreads from {first} to {last}. Each season used only earlier seasons for training."
        )
        played_card_foot_text = f"{wins} of {count} at the opening spread · {first} to {last}"
        selection_caveat_text = (
            "Historical opening spreads can differ from the pool lines. "
            "This record measures past picks and does not predict any one game's chance."
        )
    prior_chain_caption = f"{games_text} · a reference point, no margin of error shown."
    season_count = 0
    seasons_above_coin_flip = None
    raw_model_season_note = None
    if raw_model_ci is not None:
        season_suffix = f" -- {raw_model_season_note}" if raw_model_season_note else ""
        raw_model_caption = (
            f"95% range [{raw_model_ci[0]:.2f}%, {raw_model_ci[1]:.2f}%]{season_suffix}."
        )
    else:
        raw_model_caption = (
            f"{count_noun(baseline.games, 'paired game', grouped=True)}."
            if baseline
            else "Baseline not recomputed for this model."
        )
    if close_ci is not None and close_correct is not None and close_games is not None:
        close_grade_caption = (
            f"{int(close_correct):,} right of {int(close_games):,} games that did not tie "
            "the line · 95% range "
            f"[{close_ci[0]:.2f}%, {close_ci[1]:.2f}%]."
        )
    else:
        close_grade_caption = "Close-graded evaluation not yet available."

    chain = load_refresh_chain_measurement(artifacts_root, active)
    if chain is None:
        refresh_chain_pct = None
        refresh_chain_value_text = "--"
        refresh_chain_caption = (
            "The through-the-week rules have not been scored on the archive yet."
        )
        refresh_chain_foot_text = "not yet measured"
    else:
        refresh_chain_pct = chain.refresh_chain_accuracy * 100
        refresh_chain_value_text = f"{refresh_chain_pct:.1f}%"
        first, last = chain.late_week_input_seasons[0], chain.late_week_input_seasons[-1]
        refresh_chain_caption = (
            "Every pick re-decided through the week the way it is now: follow the books when "
            "they move the line, follow the money when it piles on one side, and re-read the "
            "game when a new officiating crew is assigned. The same picks left alone after "
            f"Tuesday score {chain.tuesday_card_accuracy * 100:.1f}%."
        )
        refresh_chain_foot_text = (
            f"{count_noun(chain.scored_games, 'opener-graded game', grouped=True)} · "
            f"{count_noun(chain.picks_changed, 'pick', grouped=True)} moved · "
            f"the week rules only reach {first}-{last}, where hour-by-hour lines and injury "
            "news exist"
        )

    return HeadlineStats(
        model_id=str(model_id) if model_id else None,
        model_method_label=model_method_label,
        synced_at_text=synced_at_text,
        played_card_pct=played_card_pct,
        played_card_value_text=f"{played_card_pct:.1f}%" if played_card_pct is not None else "--",
        played_card_caption=played_card_caption,
        played_card_foot_text=played_card_foot_text,
        selection_caveat_text=selection_caveat_text,
        prior_chain_pct=prior_chain_pct,
        prior_chain_value_text=prior_chain_text if prior_chain_pct is not None else "--",
        prior_chain_caption=prior_chain_caption,
        raw_model_pct=baseline.accuracy * 100 if baseline else None,
        raw_model_value_text=f"{baseline.accuracy:.1%}" if baseline else "--",
        raw_model_ci=raw_model_ci,
        raw_model_caption=raw_model_caption,
        raw_model_season_count=season_count,
        raw_model_seasons_above_coin_flip=seasons_above_coin_flip,
        raw_model_season_note=raw_model_season_note,
        close_grade_pct=close_grade_pct,
        close_grade_value_text=f"{close_grade_pct:.2f}%" if close_grade_pct is not None else "--",
        close_grade_caption=close_grade_caption,
        prospective_scoreboard=prospective_scoreboard,
        refresh_chain_pct=refresh_chain_pct,
        refresh_chain_value_text=refresh_chain_value_text,
        refresh_chain_caption=refresh_chain_caption,
        refresh_chain_foot_text=refresh_chain_foot_text,
    )


_OUTCOME_COLUMNS: tuple[str, ...] = ("game_id", "result", "home_score", "away_score")


def _read_outcome_table(path: Path) -> pd.DataFrame:
    try:
        table = pd.read_parquet(path, columns=list(_OUTCOME_COLUMNS))
    except (OSError, ValueError):
        return pd.DataFrame(columns=_OUTCOME_COLUMNS)
    if not set(_OUTCOME_COLUMNS).issubset(table.columns):
        return pd.DataFrame(columns=_OUTCOME_COLUMNS)
    return table.loc[:, list(_OUTCOME_COLUMNS)]


def _load_game_outcomes(data_root: Path, artifacts_root: Path | None = None) -> pd.DataFrame:

    weekly = _read_outcome_table(data_root / "processed" / "game_features.parquet")
    if artifacts_root is None:
        return weekly
    settled = _read_outcome_table(results_artifact_path(artifacts_root))
    settled = settled.loc[pd.to_numeric(settled["result"], errors="coerce").notna()]
    if settled.empty:
        return weekly
    fresher = settled.drop_duplicates("game_id")
    kept = weekly.loc[~weekly["game_id"].astype(str).isin(set(fresher["game_id"].astype(str)))]
    return pd.concat([kept, fresher], ignore_index=True)


def _game_final_state(
    *,
    home: str,
    away: str,
    pick_team: str,
    market_spread: float,
    result: Any,
    home_score: Any,
    away_score: Any,
) -> tuple[bool, str | None, str | None]:

    result_value = _number(result)
    if result_value is None:
        return False, None, None
    margin = result_value - market_spread
    if margin == 0.0:
        cover = "push"
    else:
        covered_home = margin > 0.0
        cover = "win" if covered_home == (pick_team == home) else "loss"
    home_score_value = _number(home_score)
    away_score_value = _number(away_score)
    score_text = (
        f"{away} {int(away_score_value)} at {home} {int(home_score_value)}"
        if home_score_value is not None and away_score_value is not None
        else None
    )
    return True, cover, score_text


def _record_text(wins: int, losses: int, pushes: int) -> str:
    return f"{wins}-{losses}-{pushes}" if pushes else f"{wins}-{losses}"


def _grade_decisions(decisions: pd.DataFrame, outcomes: pd.DataFrame) -> tuple[int, int, int, int]:

    if decisions.empty or outcomes.empty:
        return 0, 0, 0, len(decisions)
    merged = decisions.merge(
        outcomes[["game_id", "result"]], on="game_id", how="left", suffixes=("", "_outcome")
    )
    result = pd.to_numeric(merged["result"], errors="coerce")
    line = pd.to_numeric(merged["decision_home_spread"], errors="coerce")
    margin = result - line
    pick_home = merged["pick_side"].astype(str).eq("HOME")
    settled = margin.notna()
    pushed = settled & margin.eq(0.0)
    decided = settled & ~pushed
    correct = pick_correct(pick_home, margin)
    wins = int((decided & correct.eq(1.0)).sum())
    losses = int((decided & correct.eq(0.0)).sum())
    pushes = int(pushed.sum())
    pending = int((~settled).sum())
    return wins, losses, pushes, pending


def _build_prospective_scoreboard(
    paper_decisions: pd.DataFrame,
    challenger_decisions: pd.DataFrame,
    outcomes: pd.DataFrame,
) -> ProspectiveScoreboard:

    played = paper_decisions
    prior = (
        challenger_decisions.loc[
            challenger_decisions["challenger_id"].astype(str).eq(INCUMBENT_CHALLENGER_ID)
        ]
        if "challenger_id" in challenger_decisions.columns
        else challenger_decisions.iloc[0:0]
    )
    if played.empty and prior.empty:
        return ProspectiveScoreboard(
            dormant=True,
            headline_text="Prospective tracking begins Week 1.",
            detail_text=None,
        )
    played_wins, played_losses, played_pushes, played_pending = _grade_decisions(played, outcomes)
    prior_wins, prior_losses, prior_pushes, _prior_pending = _grade_decisions(prior, outcomes)
    settled = played_wins + played_losses + played_pushes
    headline_text = (
        "Prospective record against the same games: the card as played "
        f"{_record_text(played_wins, played_losses, played_pushes)} vs. the previous pick method "
        f"{_record_text(prior_wins, prior_losses, prior_pushes)} -- "
        f"{settled} of {count_noun(len(played), 'recorded game')} settled."
    )
    detail_text = (
        f"{played_pending} recorded game{'s' if played_pending != 1 else ''} not yet kicked off."
        if played_pending
        else None
    )
    return ProspectiveScoreboard(
        dormant=False, headline_text=headline_text, detail_text=detail_text
    )


def _tiebreaker_season_error_text(
    artifacts_root: Path | None, *, season: float | None, outcomes: pd.DataFrame
) -> str:
    if artifacts_root is None or season is None:
        return ""
    rows = settled_tiebreakers(Path(artifacts_root), season=int(season), outcomes=outcomes)
    if not rows:
        return ""
    played = len(rows)
    game_word = "game" if played == 1 else "games"
    ours = sum(abs(row.guessed_total - row.actual_total) for row in rows) / played
    theirs = sum(abs(row.market_total - row.actual_total) for row in rows) / played
    return (
        f"Season through Week {max(row.week for row in rows)} ({played} {game_word}): "
        f"our combined-score guess has missed by {ours:.1f} points a game; "
        f"the sportsbook over/under line missed by {theirs:.1f}."
    )


@dataclass(frozen=True)
class PoolOutlook:
    rank_text: str
    points_text: str
    gap_text: str
    chance_text: str
    range_text: str
    assumption_text: str
    as_of_text: str
    stale_text: str = ""
    scenario_text: str = ""
    luck_text: str = ""
    luck_field_text: str = ""
    luck_axis: tuple[int, int] = (0, 0)
    luck_coin: tuple[int, int] = (0, 0)
    luck_field: tuple[int, int] = (0, 0)
    luck_ours: int = 0
    last_week_text: str = ""


def _percent_text(value: float) -> str:

    return f"{value * 100:.1f}%"


def _binomial_quantile(games: int, level: float) -> int:

    total = 0.0
    for wins in range(games + 1):
        total += comb(games, wins) / 2**games
        if total >= level:
            return wins
    return games


def _sample_quantile(values: list[int], level: float) -> int:

    ordered = sorted(values)
    return ordered[min(len(ordered), max(1, ceil(level * len(ordered)))) - 1]


POOL_STANDING_KEYS = ("points", "rank", "entries", "weeks_remaining")
POOL_REPLAY_QUANTITIES = ("our_points", "leader_score")


@dataclass(frozen=True)
class _RealisedPoolChance:
    mean: float
    low: float
    high: float
    wins: int
    games: int
    stated_rate: float
    realised_rate: float


def _chance_in_100_text(value: float) -> str:
    per_hundred = value * 100
    if per_hundred < 1:
        return "under 1 in 100"
    return f"about {round(per_hundred)} in 100"


def _realised_pool_chance(
    replay_root: Path, start: Mapping[str, Any], *, weeks_played: int, games_played: int
) -> _RealisedPoolChance | None:
    path = replay_root / "forward_sim_realised_cover_results.json"
    if not path.is_file():
        return None
    try:
        result = read_json(path)
        own = result["start"]
        games = int(own["games_played"])
        same_standing = (
            own["our_cover_assumption"] == "realised"
            and int(own["weeks_played"]) == weeks_played
            and games == games_played
            and all(int(own[key]) == int(start[key]) for key in POOL_STANDING_KEYS)
        )
        if not same_standing:
            return None
        chance = result["p_first_served"]
        low, high = chance["interval_95"]
        realised_rate = float(own["our_realised_cover_rate"])
        return _RealisedPoolChance(
            mean=float(chance["mean"]),
            low=float(low),
            high=float(high),
            wins=round(realised_rate * games),
            games=games,
            stated_rate=float(own["our_stated_cover_chance"]),
            realised_rate=realised_rate,
        )
    except (KeyError, ValueError, TypeError, OSError):
        return None


def _pool_replay_text(replay_root: Path, *, weeks_played: int, points: int) -> str:
    path = replay_root / "pool04_forward_backtest.json"
    if not path.is_file():
        return ""
    try:
        result = read_json(path)
        if int(result["last_week"]) != weeks_played or int(result["our_points_on_page"]) != points:
            return ""
        by_start = result["modes"]["panel"]["by_start_week"]
        ran_high: list[int] = []
        for quantity in POOL_REPLAY_QUANTITIES:
            gaps = [
                float(cells[quantity]["sim_mean"]) - float(cells[quantity]["observed"])
                for cells in by_start.values()
            ]
            if not gaps or min(gaps) <= 0:
                return ""
            ran_high.append(round(sum(gaps) / len(gaps)))
        starts = len(by_start)
    except (KeyError, ValueError, TypeError, OSError, AttributeError):
        return ""
    ours, leader = ran_high
    if min(ours, leader) < 1:
        return ""
    return (
        f"Replayed from {starts} earlier {'week' if starts == 1 else 'weeks'}, the estimate "
        f"ran high every time: about {ours} pool {'point' if ours == 1 else 'points'} too many "
        f"for us and about {leader} for the leader, on average."
    )


def _load_pool_outlook(
    artifacts_root: Path, data_root: Path | None, *, week: float | None
) -> PoolOutlook | None:

    replay_root = artifacts_root / "pool_rank_replay"
    path = replay_root / "forward_sim_real_rivals_results.json"
    field_path = replay_root / "weekly_points_field.json"
    raw_path = (data_root or _default_data_root()) / "splash" / "field"
    raw_files = sorted(raw_path.glob("2026_weekly_points_w01-*_raw.txt"))
    if not (path.is_file() and field_path.is_file() and raw_files):
        return None
    try:
        result = read_json(path)
        field_weeks = read_json(field_path)["weeks"]
        weeks_played = len(field_weeks)
        games_played = sum(int(week_row["games"]) for week_row in field_weeks)
        start = result["start"]
        chance = result["p_first_served"]
        low, high = chance["interval_95"]
        rows = [
            [int(value) for value in entry.split()]
            for line in raw_files[-1].read_text(encoding="utf-8").splitlines()
            if not line.startswith("#")
            for entry in line.split("|")
            if entry.strip()
        ]
        totals = [sum(row) for row in rows]
        last_week = field_weeks[-1]
        last_week_scores = [row[-1] for row in rows if len(row) == weeks_played]
        last_week_text = (
            f"In Week {int(last_week['week'])} the pool's entries averaged "
            f"{float(last_week['mean']):.1f} right out of {int(last_week['games'])}; "
            f"the best scored {max(last_week_scores)}."
            if last_week_scores and len(last_week_scores) == len(rows)
            else ""
        )
        points = int(start["points"])
        rank = int(start["rank"])
        entries = int(start["entries"])
        remaining = int(start["weeks_remaining"])
        mean = float(chance["mean"])
        stated = start.get("our_stated_cover_chance")
        realised = start.get("our_realised_cover_rate")
        our_side_text = (
            "our card picking as it has against the opening line."
            if stated is None or realised is None
            else (
                "our card covering as often as its stated chances say, about "
                f"{float(stated):.0%} of the time. So far this season those picks have "
                f"covered {float(realised):.0%}, so read this as the hopeful case."
            )
        )
    except (KeyError, ValueError, TypeError, OSError):
        return None
    if not totals:
        return None
    leader = max(totals)
    gap = leader - points
    stale = ""
    if week is not None and int(week) - 1 != weeks_played:
        stale = (
            f"This outlook is from after Week {weeks_played} and has not been "
            "refreshed for later games."
        )
    ahead = sum(1 for total in totals if total > points)
    level = sum(1 for total in totals if total == points) - 1
    level_text = (
        ""
        if level <= 0
        else f" and {level} {'other is' if level == 1 else 'others are'} level with us"
    )
    gap_text = (
        "We lead the entries counted."
        if gap <= 0
        else (
            f"{gap} {'point' if gap == 1 else 'points'} behind the leader, who has {leader}. "
            f"{ahead} {'entry is' if ahead == 1 else 'entries are'} ahead of us{level_text}."
        )
    )
    coin_low = _binomial_quantile(games_played, 0.05)
    coin_high = _binomial_quantile(games_played, 0.95)
    field_low = _sample_quantile(totals, 0.05)
    field_high = _sample_quantile(totals, 0.95)
    axis = (min(coin_low, field_low, points), max(coin_high, field_high, points))
    luck_text = (
        f"A coin-flipper finishes between {coin_low} and {coin_high} wins over "
        f"{games_played} games; we are at {points}."
    )
    luck_field_text = (
        f"Most of the pool sits between {field_low} and {field_high} wins, "
        "about the same spread as pure luck."
        if field_low >= coin_low - 1 and field_high <= coin_high + 1
        else f"Most of the pool sits between {field_low} and {field_high} wins."
    )
    record = _realised_pool_chance(
        replay_root, start, weeks_played=weeks_played, games_played=games_played
    )
    model_case = (
        f"Our chance of finishing first is {_chance_in_100_text(mean)} if our picks win as "
        "often as the model expects"
    )
    played_out = (
        f"This plays out the remaining {remaining} weeks many times, with every rival "
        "picking like the real field has so far"
    )
    if record is None:
        chance_text = _percent_text(mean)
        scenario_text = f"{model_case}."
        range_text = (
            f"Roughly {_percent_text(low)} to {_percent_text(high)} once the simulation's "
            "own sampling noise is accounted for."
        )
        assumption_text = f"{played_out} and {our_side_text}"
    else:
        lower_text, higher_text = (_percent_text(value) for value in sorted((record.mean, mean)))
        chance_text = lower_text if lower_text == higher_text else f"{lower_text} to {higher_text}"
        never_first = max(mean, high, record.mean, record.high) == 0
        if never_first:
            chance_text = "Under 1%"
        replay_text = _pool_replay_text(replay_root, weeks_played=weeks_played, points=points)
        scenario_text = (
            f"{model_case}, and {_chance_in_100_text(record.mean)} if they keep winning at the "
            f"rate they have so far ({record.wins} of {record.games}). {replay_text}"
        ).strip()
        range_text = (
            "The simulation's own sampling noise leaves the first chance at roughly "
            f"{_percent_text(low)} to {_percent_text(high)} and the second at roughly "
            f"{_percent_text(record.low)} to {_percent_text(record.high)}."
            if not never_first
            else "We finished first in none of the simulated seasons at either rate."
        )
        assumption_text = (
            f"{played_out}. Our picks either win as often as the model's stated chances say, "
            f"about {record.stated_rate:.0%} of the time, or at the rate they have so far, "
            f"about {record.realised_rate:.0%}."
        )
    return PoolOutlook(
        luck_text=luck_text,
        luck_field_text=luck_field_text,
        luck_axis=axis,
        luck_coin=(coin_low, coin_high),
        luck_field=(field_low, field_high),
        luck_ours=points,
        rank_text=f"{rank} of {entries}",
        points_text=f"{points} points after Week {weeks_played}",
        gap_text=gap_text,
        chance_text=chance_text,
        scenario_text=scenario_text,
        range_text=range_text,
        assumption_text=assumption_text,
        as_of_text=f"After Week {weeks_played}",
        stale_text=stale,
        last_week_text=last_week_text,
    )


def _build_pool_line_note(
    data_root: Path | None,
    *,
    season: float | None,
    week: float | None,
) -> str:

    if data_root is None or season is None or week is None:
        return ""
    from nfl_ats.data import DataContractError
    from nfl_ats.splash_lines import load_splash_capture

    try:
        capture = load_splash_capture(Path(data_root), int(season), int(week))
    except DataContractError:
        return ""
    if capture is None:
        return ""
    return (
        f"Every spread here is the number the pool posted for Week {int(week)} and locked. "
        "It will not move before kickoff, whatever the sportsbooks do."
    )


def _with_forecast_chips(
    games: list[GameRow],
    data_root: Path | None,
    season: float | None,
    week: float | None,
    generated: datetime,
) -> list[GameRow]:
    from dataclasses import replace

    from nfl_ats.board_forecast import build_forecast_chips

    if data_root is None or season is None or week is None:
        return games
    open_ids = {game.game_id for game in games if not game.final}
    try:
        chips = build_forecast_chips(
            Path(data_root),
            season=int(season),
            week=int(week),
            game_ids=open_ids,
            now=generated,
        )
    except Exception:
        return games
    return [
        replace(game, forecast_text=chips[game.game_id]) if game.game_id in chips else game
        for game in games
    ]


def _with_schedule_facts(
    games: list[GameRow], data_root: Path | None, season: float | None, week: float | None
) -> list[GameRow]:
    from dataclasses import replace

    from nfl_ats.board_schedule_facts import build_schedule_facts

    if data_root is None or season is None or week is None:
        return games
    try:
        facts = build_schedule_facts(
            Path(data_root),
            season=int(season),
            week=int(week),
            game_ids={game.game_id for game in games if not game.final},
        )
    except Exception:
        return games
    return [
        replace(game, schedule_text=facts[game.game_id]) if game.game_id in facts else game
        for game in games
    ]


def _with_team_records(
    games: list[GameRow],
    artifacts_root: Path,
    decisions: pd.DataFrame,
    outcomes: pd.DataFrame,
    season: float | None,
    week: float | None,
) -> list[GameRow]:
    from dataclasses import replace

    from nfl_ats.board_team_record import build_team_record_lines, team_record_text

    if season is None or week is None:
        return games
    try:
        records = build_team_record_lines(
            Path(artifacts_root),
            decisions,
            outcomes,
            season=int(season),
            week=int(week),
            picks={
                game.game_id: (
                    game.pick_team,
                    game.away if game.pick_team == game.home else game.home,
                )
                for game in games
            },
        )
    except Exception:
        return games
    return [
        replace(
            game,
            team_record_text=team_record_text(records[game.game_id]),
            team_record_lines=records[game.game_id],
        )
        if game.game_id in records
        else game
        for game in games
    ]


def _with_move_reasons(
    games: list[GameRow], data_root: Path | None, season: float | None, week: float | None
) -> list[GameRow]:
    from dataclasses import replace

    from nfl_ats.board_move_reason import build_move_reasons

    if data_root is None or season is None or week is None:
        return games
    moves = {
        game.game_id: (game.home, game.away, game.pick_team, game.market_now)
        for game in games
        if not game.final and game.market_now is not None
    }
    if not moves:
        return games
    first_gameday = min(game.gameday for game in games)
    try:
        reasons = build_move_reasons(
            Path(data_root),
            season=int(season),
            week=int(week),
            moves=moves,
            first_gameday=first_gameday,
        )
    except Exception:
        return games
    return [
        replace(
            game,
            move_reason=reasons[game.game_id].sentence,
            move_reason_evidence=reasons[game.game_id].evidence,
            market_move_toward_pick=reasons[game.game_id].toward_pick_points,
        )
        if game.game_id in reasons
        else game
        for game in games
    ]


def _pool_hook_effect(model: Any, row: pd.Series, pick_is_home: bool) -> float | None:
    model = model.for_game(row)
    if not model.has_pool_hook:
        return None
    base = pd.Series([_number(row.get(MARKET_LINE_PROBABILITY_COLUMN))], dtype=float)
    if base.isna().any():
        return None
    inputs = [
        pd.Series([_number(row.get(column)) or 0.0], dtype=float)
        for column in (FLAG_SUM_COLUMN, MOVE_COLUMN, MOVE_AVAILABLE_COLUMN)
    ]
    hook = pd.Series([_number(row.get(HOOK_COLUMN)) or 0.0], dtype=float)
    gap = (
        pd.Series([row.get(CONSENSUS_GAP_COLUMN)], dtype=float)
        if model.consensus_gap is not None
        else None
    )
    served = float(model.home_probability(base, *inputs, hook, gap).iloc[0])
    without = float(model.home_probability(base, *inputs, hook * 0.0, gap).iloc[0])
    return (served - without) * (1.0 if pick_is_home else -1.0)


def _tuesday_market_by_game(
    data_root: Path | None, *, season: float | None, week: float | None, ordered: pd.DataFrame
) -> dict[str, float]:
    if data_root is None or season is None or week is None or ordered.empty:
        return {}
    from nfl_ats.pool_hook import tuesday_market_lines

    ids = ordered["game_id"].astype(str).tolist()
    try:
        market = tuesday_market_lines(Path(data_root), int(season), int(week), ids)
    except Exception:
        return {}
    return market


def _pool_board_order(
    data_root: Path | None,
    *,
    season: Any,
    week: Any,
) -> dict[str, int]:

    if data_root is None or season is None or week is None:
        return {}
    from nfl_ats.data import DataContractError
    from nfl_ats.splash_lines import load_splash_capture

    try:
        capture = load_splash_capture(Path(data_root), int(season), int(week))
    except DataContractError:
        return {}
    if capture is None:
        return {}
    return {game.game_id: index for index, game in enumerate(capture.games)}


def _opener_week_record(
    decisions: pd.DataFrame, outcomes: pd.DataFrame, week: int
) -> tuple[int, int, int] | None:
    if decisions.empty or "week" not in decisions.columns:
        return None
    rows = decisions.loc[pd.to_numeric(decisions["week"], errors="coerce").eq(float(week))]
    if rows.empty:
        return None
    settled = settle_prospective_picks(rows, outcomes)
    status = settled[f"status_at_{DECISION_GRADE}"].astype(str)
    correct = pd.to_numeric(settled[f"correct_at_{DECISION_GRADE}"], errors="coerce")
    wins = int((status.eq("settled") & correct.eq(1.0)).sum())
    losses = int((status.eq("settled") & correct.eq(0.0)).sum())
    pushes = int(status.eq("push").sum())
    if wins + losses + pushes == 0:
        return None
    return wins, losses, pushes


def _build_season_record(
    paper_decisions: pd.DataFrame,
    outcomes: pd.DataFrame,
    *,
    season: int | None,
    week: int | None,
    first_posted: pd.DataFrame | None = None,
) -> SeasonRecordStrip | None:

    if paper_decisions.empty or season is None or "season" not in paper_decisions.columns:
        return None
    season_rows = paper_decisions.loc[
        pd.to_numeric(paper_decisions["season"], errors="coerce").eq(float(season))
    ]
    if season_rows.empty:
        return None
    season_wins, season_losses, season_pushes, _season_pending = _grade_decisions(
        season_rows, outcomes
    )
    if season_wins + season_losses + season_pushes == 0:
        return None

    week_rows = (
        season_rows.loc[pd.to_numeric(season_rows["week"], errors="coerce").eq(float(week))]
        if week is not None and "week" in season_rows.columns
        else season_rows.iloc[0:0]
    )
    week_wins, week_losses, week_pushes, week_pending = _grade_decisions(week_rows, outcomes)
    week_tail = (
        f" so far · {week_pending} game{'s' if week_pending != 1 else ''} left"
        if week_pending
        else ""
    )
    week_record_text = f"This week: {_record_text(week_wins, week_losses, week_pushes)}{week_tail}"
    last_week_rows = (
        season_rows.loc[pd.to_numeric(season_rows["week"], errors="coerce").eq(float(week) - 1)]
        if week is not None and "week" in season_rows.columns
        else season_rows.iloc[0:0]
    )
    last_wins, last_losses, last_pushes, _last_pending = _grade_decisions(last_week_rows, outcomes)
    last_week_record_text = (
        f"Last week: {_record_text(last_wins, last_losses, last_pushes)}"
        if last_wins + last_losses + last_pushes > 0
        else None
    )
    if last_week_record_text and first_posted is not None and week is not None:
        final_graded = _opener_week_record(season_rows, outcomes, week - 1)
        early_graded = _opener_week_record(
            first_posted.loc[
                pd.to_numeric(first_posted["season"], errors="coerce").eq(float(season))
            ]
            if "season" in first_posted.columns
            else first_posted.iloc[0:0],
            outcomes,
            week - 1,
        )
        if final_graded is not None and early_graded is not None:
            last_week_record_text = f"Last week: {_record_text(*final_graded)}"
            if early_graded != final_graded:
                last_week_record_text += (
                    f" (as first posted Tuesday: {_record_text(*early_graded)})"
                )
    season_record_text = (
        f"Season to date: {_record_text(season_wins, season_losses, season_pushes)}"
    )
    if first_posted is not None and week is not None and "season" in first_posted.columns:
        early_rows = first_posted.loc[
            pd.to_numeric(first_posted["season"], errors="coerce").eq(float(season))
        ]
        paired_weeks = [
            (final_week, early_week)
            for final_week, early_week in (
                (
                    _opener_week_record(season_rows, outcomes, played_week),
                    _opener_week_record(early_rows, outcomes, played_week),
                )
                for played_week in range(1, int(week) + 1)
            )
            if final_week is not None and early_week is not None
        ]
        final_total = tuple(sum(final_week[i] for final_week, _ in paired_weeks) for i in range(3))
        early_total = tuple(sum(early_week[i] for _, early_week in paired_weeks) for i in range(3))
        if paired_weeks and early_total != final_total:
            if final_total == (season_wins, season_losses, season_pushes):
                season_record_text += f" (as first posted Tuesday: {_record_text(*early_total)})"
            else:
                season_record_text += (
                    f" (in the {len(paired_weeks)} weeks with a Tuesday card on file: "
                    f"{_record_text(*final_total)} as played, "
                    f"{_record_text(*early_total)} as first posted Tuesday)"
                )

    best_pick_rows = (
        season_rows.loc[season_rows["is_best_pick"].fillna(False).astype(bool)]
        if "is_best_pick" in season_rows.columns
        else season_rows.iloc[0:0]
    )
    best_wins, best_losses, best_pushes, _best_pending = _grade_decisions(best_pick_rows, outcomes)
    best_pick_record_text = (
        f"Best Pick: {_record_text(best_wins, best_losses, best_pushes)}"
        if best_wins + best_losses + best_pushes > 0
        else None
    )
    return SeasonRecordStrip(
        week_record_text=week_record_text,
        season_record_text=season_record_text,
        best_pick_record_text=best_pick_record_text,
        last_week_record_text=last_week_record_text,
    )


_MAX_ATTRIBUTION_CHANNELS = 4

_PROBABILITY_RULE_LABEL = "Fitted on past seasons, then shifted to match recent results"

_HOME_SIDE_OFFSET_LABEL = "Home-side correction on big spreads"

_WATERFALL_FEED_REBUILD_COMMAND = ".\\.tools\\uv.exe run --no-sync python scripts/waterfall_feed.py"


def _plain_family_label(family: str) -> str:

    phrase = FAMILY_PHRASES.get(family)
    return _sentence_case(phrase) if phrase else _sentence_case(family.replace("_", " "))


class StaleWaterfallFeedError(ValueError):
    pass


def require_active_waterfall_feed(
    feed: Mapping[str, Any] | None, active: Mapping[str, Any] | None
) -> None:

    if not feed or not active:
        return
    expected_model = str(active.get("model_id") or "")
    expected_digest = str(active.get("feature_table_sha256") or "")
    feed_model = str(feed.get("active_model_id") or "")
    feed_digest = str(feed.get("feature_table_sha256") or "")
    if expected_model and feed_model != expected_model:
        raise StaleWaterfallFeedError(
            f"The per-game attribution feed was built for model {feed_model or 'unknown'!r}, "
            f"but the active model is {expected_model!r}. Rebuild it before publishing: "
            f"{_WATERFALL_FEED_REBUILD_COMMAND}"
        )
    if expected_digest and feed_digest != expected_digest:
        raise StaleWaterfallFeedError(
            "The per-game attribution feed was built from feature table "
            f"{feed_digest[:8] or 'unknown'}, but the active model's table is "
            f"{expected_digest[:8]}. Rebuild it before publishing: "
            f"{_WATERFALL_FEED_REBUILD_COMMAND}"
        )


def _build_attribution(
    entry: Mapping[str, Any] | None,
    game: GameRow | None,
    *,
    feed: Mapping[str, Any] | None = None,
    active: Mapping[str, Any] | None = None,
) -> AttributionPanel:

    require_active_waterfall_feed(feed, active)
    if game is None or not isinstance(entry, Mapping):
        return AttributionPanel(available=False)
    picked_side = str(entry.get("picked_side") or "").upper()
    if picked_side not in ("HOME", "AWAY"):
        return AttributionPanel(available=False)
    sign = 1.0 if picked_side == "HOME" else -1.0
    steps_raw = entry.get("steps")
    if not isinstance(steps_raw, list) or not steps_raw:
        return AttributionPanel(available=False)

    family_oriented: list[tuple[str, float]] = []
    for step in steps_raw:
        if not isinstance(step, Mapping) or step.get("kind") != "family":
            continue
        raw_delta = _number(step.get("delta_points"))
        family = step.get("family")
        if raw_delta is None or not isinstance(family, str) or not family:
            continue
        family_oriented.append((family, raw_delta * sign))
    if not family_oriented:
        return AttributionPanel(available=False)

    family_oriented.sort(key=lambda item: abs(item[1]), reverse=True)
    shown, rest = (
        family_oriented[:_MAX_ATTRIBUTION_CHANNELS],
        family_oriented[_MAX_ATTRIBUTION_CHANNELS:],
    )
    max_abs = max((abs(value) for _, value in family_oriented), default=0.0) or 1.0

    def _row(label: str, value: float) -> AttributionRow:
        return AttributionRow(
            label=label,
            delta_points=value,
            cumulative_points=None,
            bar_width_pct=min(50.0, abs(value) / max_abs * 50.0),
        )

    rows = [_row(_plain_family_label(family), value) for family, value in shown]
    if rest:
        rows.append(_row(f"Everything else ({len(rest)} more factors)", sum(v for _, v in rest)))

    for kind, label in (
        ("home_side_offset", _HOME_SIDE_OFFSET_LABEL),
        ("probability_rule", _PROBABILITY_RULE_LABEL),
    ):
        step = next(
            (item for item in steps_raw if isinstance(item, Mapping) and item.get("kind") == kind),
            None,
        )
        if step is None:
            continue
        raw_delta = _number(step.get("delta_points"))
        if raw_delta is not None and raw_delta != 0.0:
            rows.append(_row(label, raw_delta * sign))

    net_points = sum(row.delta_points for row in rows if row.delta_points is not None)
    matchup_label = f"{game.pick_team} {game.pick_spread_text} at {game.home}"
    return AttributionPanel(
        available=True,
        game_id=game.game_id,
        matchup_label=matchup_label,
        probability_text=game.probability_text,
        rows=tuple(rows),
        net_points=net_points,
        net_label=(
            "Our adjustments vs the market line, "
            f"{'toward' if net_points >= 0 else 'away from'} {game.pick_team}"
        ),
    )


_COVER_CURVE_FALLBACK_OFFSETS: tuple[float, ...] = tuple(
    round(-SWEEP_HALF_WIDTH + step_index * SPREAD_EXPLORER_STEP, 1)
    for step_index in range(round(2 * SWEEP_HALF_WIDTH / SPREAD_EXPLORER_STEP) + 1)
)


def _build_cover_curve(
    sweep: pd.DataFrame,
    game: GameRow | None,
    spread_explorer_params: Mapping[str, SpreadExplorerGameParams] | None = None,
) -> tuple[CoverCurvePoint, ...]:

    if game is None:
        return ()
    params = (spread_explorer_params or {}).get(game.game_id)
    if params is not None:
        pick_is_home = game.pick_team == game.home
        points = []
        for offset in _COVER_CURVE_FALLBACK_OFFSETS:
            if params.discrete_reader is not None:
                home_probability = spread_explorer_home_cover_probability(
                    params, params.card_line + offset
                )
            else:
                home_probability = widget_home_cover_probability(
                    params.card_line + offset,
                    params.center,
                    params.residual_mean,
                    params.residual_std,
                )
                if offset == 0.0 and params.key_line_pinned:
                    home_probability = params.card_home_cover_probability
            points.append(
                CoverCurvePoint(
                    offset=offset,
                    probability=home_probability if pick_is_home else 1.0 - home_probability,
                )
            )
        return tuple(points)
    if not sweep.empty and {"game_id", "line_offset", "home_cover_probability"}.issubset(
        sweep.columns
    ):
        rows = sweep.loc[
            sweep["game_id"].astype(str).eq(game.game_id)
            & sweep["line_offset"].abs().le(SWEEP_HALF_WIDTH)
        ].sort_values("line_offset")
        if not rows.empty:
            pick_is_home = game.pick_team == game.home
            return tuple(
                CoverCurvePoint(
                    offset=float(offset),
                    probability=float(probability) if pick_is_home else 1.0 - float(probability),
                )
                for offset, probability in zip(
                    rows["line_offset"], rows["home_cover_probability"], strict=True
                )
            )
    return ()


def count_noun(count: int, singular: str, *, grouped: bool = False) -> str:
    word = singular if count == 1 else f"{singular}s"
    number = f"{count:,}" if grouped else str(count)
    return f"{number} {word}"


def _flip_line(
    game_id: str,
    home: str,
    pick_team: str,
    quoted_line: float,
    flip_member_ids: tuple[str, ...],
    sweep: pd.DataFrame,
    spread_explorer_params: Mapping[str, SpreadExplorerGameParams],
) -> tuple[float | None, bool, str | None]:

    pick_is_home = pick_team == home
    pin_fired = any(member != SPREAD_GAP_ZONE_FADE for member in flip_member_ids)
    raw_home_at_card = pick_is_home != pin_fired

    def played_is_home(raw_is_home: bool, line: float) -> bool:
        fires = pin_fired and raw_is_home == raw_home_at_card
        return raw_is_home != fires

    params = spread_explorer_params.get(game_id)
    if params is not None:
        if played_is_home(raw_home_at_card, params.card_line) != pick_is_home:
            return None, False, None
        steps = round(SWEEP_HALF_WIDTH / SPREAD_EXPLORER_STEP)
        adverse = 1.0 if pick_is_home else -1.0
        for step_index in range(1, steps + 1):
            line = params.card_line + adverse * step_index * SPREAD_EXPLORER_STEP
            if not SPREAD_EXPLORER_MIN_LINE <= line <= SPREAD_EXPLORER_MAX_LINE:
                continue
            raw_is_home = (
                spread_explorer_home_cover_probability(params, line)
                if params.discrete_reader is not None
                else widget_home_cover_probability(
                    line, params.center, params.residual_mean, params.residual_std
                )
            ) >= 0.5
            if played_is_home(raw_is_home, line) != pick_is_home:
                return round(line, 1), False, "model"
        return None, True, None
    required = {"game_id", "line_offset", "alternative_line", "home_cover_probability"}
    if sweep.empty or not required.issubset(sweep.columns):
        return None, False, None
    rows = sweep.loc[
        sweep["game_id"].astype(str).eq(game_id) & sweep["line_offset"].abs().le(SWEEP_HALF_WIDTH)
    ].sort_values("line_offset", key=lambda offsets: offsets.abs(), kind="stable")
    adverse_sign = 1.0 if pick_is_home else -1.0
    for _, row in rows.iterrows():
        if float(row["line_offset"]) == 0.0:
            continue
        if float(row["line_offset"]) * adverse_sign < 0:
            continue
        line = float(row["alternative_line"])
        raw_is_home = float(row["home_cover_probability"]) >= 0.5
        if played_is_home(raw_is_home, line) != pick_is_home:
            return round(line, 1), False, "model"
    return None, not rows.empty, None


_COVER_CURVE_DISAGREEMENT_THRESHOLD_POINTS = 0.5


def _cover_curve_offset_zero_note(
    cover_curve: tuple[CoverCurvePoint, ...], game: GameRow | None
) -> str | None:

    if game is None:
        return None
    current = next((point for point in cover_curve if point.offset == 0.0), None)
    if current is None:
        return None
    gap_points = (current.probability - game.pick_probability) * 100
    if abs(gap_points) < _COVER_CURVE_DISAGREEMENT_THRESHOLD_POINTS:
        return None
    return (
        f"This chart is the model's own read at each line: it puts {current.probability:.1%} on "
        f"this side at the quoted number. The {game.probability_text} beside the pick is the "
        "chance after the week's situational tilts and the late-week line move are counted in, "
        "and that is the number the card plays."
    )


def _build_adjuster(
    game: GameRow, spread_explorer_params: Mapping[str, SpreadExplorerGameParams]
) -> SpreadAdjusterParams | None:

    params = spread_explorer_params.get(game.game_id)
    if params is None:
        return None
    return SpreadAdjusterParams(
        center=params.center,
        residual_mean=params.residual_mean,
        residual_std=params.residual_std,
        card_line=params.card_line,
        pick_is_home=game.pick_team == game.home,
        pinned_home_cover_probability=(
            params.card_home_cover_probability if params.key_line_pinned else None
        ),
    )


def _flip_member_labels(view: Any, game_id: str) -> tuple[str, ...]:

    if view is None:
        return ()
    if view.production_overlay is not None:
        provenance = next(
            (game for game in view.production_overlay.games if game.game_id == game_id), None
        )
        if provenance is None:
            return ()
        return tuple(
            MEMBER_LABELS.get(member, member.replace("_", " ")) for member in provenance.member_ids
        )
    labels: list[str] = []
    if any(flip.game_id == game_id for flip in view.overlay.flips):
        labels.append(MEMBER_LABELS[COACH_FADE])
    if view.arrest_overlay.enabled and any(
        flip.game_id == game_id for flip in view.arrest_overlay.flips
    ):
        labels.append(MEMBER_LABELS[PLAYER_ARRESTS_BACK_SIDE_POLICY])
    return tuple(labels)


def _flip_note(game: GameRow, raw_home_cover_probability: float | None) -> str | None:

    if not game.flip_member_labels or raw_home_cover_probability is None:
        return None
    raw_pick_team = game.home if raw_home_cover_probability >= 0.5 else game.away
    if raw_pick_team == game.pick_team:
        return None
    members = " + ".join(game.flip_member_labels)
    return (
        f"The computer's first read favored {raw_pick_team} to cover this line; the played "
        f"card flips to {game.pick_team} via {members}."
    )


def _build_dive(
    game: GameRow,
    *,
    sweep: pd.DataFrame,
    waterfall_feed: Mapping[str, Mapping[str, Any]],
    waterfall_document: Mapping[str, Any],
    active: Mapping[str, Any] | None,
    spread_explorer_params: Mapping[str, SpreadExplorerGameParams],
    raw_home_cover_probability: float | None,
    lineups: Mapping[str, tuple[TeamLineup, TeamLineup]],
    sim_margins: Mapping[str, Any] | None = None,
) -> GameDive:

    attribution = _build_attribution(
        waterfall_feed.get(game.game_id), game, feed=waterfall_document, active=active
    )
    cover_curve = _build_cover_curve(sweep, game, spread_explorer_params)
    cover_curve_offset_zero_note = _cover_curve_offset_zero_note(cover_curve, game)
    adjuster = _build_adjuster(game, spread_explorer_params)
    game_lineups = lineups.get(game.game_id)
    home_lineup = away_lineup = None
    if game_lineups is not None:
        home_lineup, away_lineup = game_lineups
        qb_family_points = next(
            (
                row.delta_points
                for row in attribution.rows
                if "quarterback" in row.label.lower() or "qb" in row.label.lower()
            ),
            None,
        )
        home_lineup = home_lineup.with_model_impact(
            family_points=qb_family_points
            if game.pick_team == game.home
            else -qb_family_points
            if qb_family_points is not None
            else None,
            model_qb_id=next(
                (p.gsis_id for p in home_lineup.players if p.model_role == "base_model"), None
            ),
        )
        away_lineup = away_lineup.with_model_impact(
            family_points=qb_family_points
            if game.pick_team == game.away
            else -qb_family_points
            if qb_family_points is not None
            else None,
            model_qb_id=next(
                (p.gsis_id for p in away_lineup.players if p.model_role == "base_model"), None
            ),
        )
    return GameDive(
        game_id=game.game_id,
        matchup_label=f"{game.pick_team} {game.pick_spread_text} at {game.home}",
        pick_team=game.pick_team,
        pick_spread_text=game.pick_spread_text,
        home=game.home,
        kickoff_group_label=game.kickoff_group_label,
        probability_text=game.probability_text,
        is_best=game.is_best,
        attribution=attribution,
        cover_curve=cover_curve,
        cover_curve_offset_zero_note=cover_curve_offset_zero_note,
        adjuster=adjuster,
        flip_note=_flip_note(game, raw_home_cover_probability),
        home_lineup=home_lineup,
        away_lineup=away_lineup,
        lock_text=game.lock_text,
        sim_margin=_build_sim_margin(game, (sim_margins or {}).get(game.game_id)),
    )


def _load_sim_margins(artifacts_root: Path) -> dict[str, Any]:
    for candidate in sorted((artifacts_root / "sim04_week").glob("*/margins.json"), reverse=True):
        try:
            parsed = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        games = parsed.get("games") if isinstance(parsed, dict) else None
        if isinstance(games, dict) and games:
            return games
    return {}


def _build_sim_margin(game: GameRow, raw: Any) -> SimMarginChart | None:
    if not isinstance(raw, Mapping) or isnan(game.market_spread):
        return None
    try:
        pick_is_home = game.pick_team == game.home
        counts: dict[int, int] = {}
        for margin_text, count in raw["home_margin_histogram"].items():
            home_margin = int(margin_text)
            pick_margin = home_margin if pick_is_home else -home_margin
            counts[pick_margin] = counts.get(pick_margin, 0) + int(count)
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    total = sum(counts.values())
    if total <= 0:
        return None
    sign = -1.0 if pick_is_home else 1.0
    return SimMarginChart(
        histogram=tuple(sorted(counts.items())),
        break_even=-(game.market_spread * sign),
        n=total,
    )


def _best_pick_note(nomination: Any) -> str:

    if nomination is None or nomination.active_game_id is None:
        return ""
    if nomination.active_rule in {"v2", "served_probability"}:
        return f"This pick was {nomination.method_note}"
    tie = f" {nomination.active_tie_note}" if nomination.active_tie_note else ""
    return (
        "This is the pick whose edge survives the widest range of line movement -- the "
        "best-measured lever among forced picks, budgeted at roughly +0.9 points, not the "
        f"+8.7 once recorded before a tie-break audit.{tie}"
    )


def _best_pick_probability_gap(
    predictions: pd.DataFrame,
    *,
    active_game_id: str | None,
    active_rule: str,
    locked_game_id: str | None,
    as_of: datetime,
) -> float | None:
    column = CALIBRATED_PICK_PROBABILITY_COLUMN
    if active_rule != "served_probability" or active_game_id is None or predictions.empty:
        return None
    if not {"game_id", column}.issubset(predictions.columns):
        return None
    if (
        "game_type" in predictions.columns
        and not predictions["game_type"].astype(str).eq("REG").all()
    ):
        return None
    game_ids = predictions["game_id"].astype(str)
    if game_ids.duplicated().any():
        return None
    if locked_game_id is not None:
        return None
    deadlines = game_deadlines(predictions)
    if len(deadlines) != len(predictions):
        return None
    instant = pd.Timestamp(as_of).tz_convert("UTC")
    kickoff = pd.to_datetime(game_ids.map(deadlines), utc=True, errors="coerce")
    if kickoff.isna().any():
        return None
    candidates = predictions.loc[kickoff.gt(instant)]
    probability = pd.to_numeric(candidates[column], errors="coerce")
    eligible = probability.between(0.5, 1.0)
    if not eligible.all():
        return None
    eligible_probabilities = probability.loc[eligible]
    if len(eligible_probabilities) < 2:
        return None
    nominee_mask = candidates["game_id"].astype(str).loc[eligible].eq(active_game_id)
    nominee = eligible_probabilities.loc[nominee_mask]
    if len(nominee) != 1:
        return None
    highest = eligible_probabilities.max()
    if nominee.iloc[0] != highest:
        return None
    runner_up = eligible_probabilities.loc[~nominee_mask].max()
    return float((highest - runner_up) * 100)


def _build_policy_note(view: Any, strong_count: int, n_games: int) -> tuple[PolicyNote, int]:

    if view is None:
        return (
            PolicyNote(
                composition_text="Synchronized with the active model.",
                rich_narrative=None,
                policy_id=None,
                policy_fingerprint=None,
                members_text=None,
            ),
            0,
        )
    composition = ["Synchronized with the active model"]
    if strong_count:
        composition.append(f"{strong_count} strong lean{'s' if strong_count != 1 else ''}")
    production_overlay = view.production_overlay
    if production_overlay is not None:
        flip_count = production_overlay.flip_count
        composition.append(
            f"{flip_count} pick{'s' if flip_count != 1 else ''} flipped by the fix-up rules"
        )
        held = {
            member.member_id
            for member in production_overlay.members
            if member.status == OWNER_HOLD_STATUS
        }
        serving = [m for m in production_overlay.composition_order if m not in held]
        paused = [m for m in production_overlay.composition_order if m in held]
        members_text = ", ".join(MEMBER_LABELS.get(m, m.replace("_", " ")) for m in serving)
        member_count = len(serving)
        paused_text = (
            " Paused for now: "
            + ", ".join(MEMBER_LABELS.get(m, m.replace("_", " ")) for m in paused)
            + "."
            if paused
            else ""
        )
        rich_narrative = (
            f"{member_count} situational adjustment{'s' if member_count != 1 else ''} "
            f"switched on: {members_text}. They changed {flip_count} of this week's "
            f"{n_games} pick{'s' if n_games != 1 else ''}.{paused_text}"
        )
        return (
            PolicyNote(
                composition_text=" · ".join(composition),
                rich_narrative=rich_narrative,
                policy_id=production_overlay.policy_id,
                policy_fingerprint=production_overlay.policy_fingerprint,
                members_text=members_text,
            ),
            flip_count,
        )
    flip_count = view.overlay.flip_count + (
        view.arrest_overlay.flip_count if view.arrest_overlay.enabled else 0
    )
    if view.overlay.flip_count:
        composition.append(
            f"{view.overlay.flip_count} pick{'s' if view.overlay.flip_count != 1 else ''} "
            "flipped by the coach-fade overlay"
        )
    if view.arrest_overlay.enabled:
        composition.append(
            f"player-arrest policy active · {view.arrest_overlay.flip_count} pick"
            f"{'s' if view.arrest_overlay.flip_count != 1 else ''} flipped this week"
        )
    return (
        PolicyNote(
            composition_text=" · ".join(composition),
            rich_narrative=None,
            policy_id=None,
            policy_fingerprint=None,
            members_text=None,
        ),
        flip_count,
    )


def _build_findings(
    games: tuple[GameRow, ...], flip_count: int, *, calibrated: bool = False
) -> tuple[Finding, ...]:

    if not games:
        return ()
    most_confident = max(games, key=lambda g: (g.pick_probability, g.game_id))
    shape_finding = Finding(
        tag="NOTE // CONFIDENCE SHAPE",
        text=(
            f"This week's most confident call is {most_confident.pick_team} "
            f"{most_confident.pick_spread_text} at {most_confident.probability_text} cover "
            "probability -- the strongest lean on the board. Most other games cluster just "
            "above the coin flip, which is the honest, expected shape for a market this "
            "efficient."
        ),
    )
    if calibrated:
        return (shape_finding,)
    overlay_finding = Finding(
        tag="NOTE // OVERLAY REACH",
        text=(
            "The overlay nudges picks, it doesn't rebuild them. This week's active overlay "
            f"policy touched {flip_count} of this week's {count_noun(len(games), 'pick')} -- "
            "small, deliberate, and reported separately from the computer's first read so each "
            "layer's contribution stays visible."
        ),
    )
    return (shape_finding, overlay_finding)


def _load_spread_explorer_params(
    metadata: Mapping[str, Any], predictions: pd.DataFrame, data_root: Path
) -> dict[str, SpreadExplorerGameParams]:

    if (
        str(metadata.get("probability_method")) not in ("gaussian", "gaussian_median")
        or predictions.empty
    ):
        return {}
    features = load_feature_table_for_forecast(metadata, data_root)
    params = compute_spread_explorer_params(
        predictions,
        features,
        regressor=str(metadata.get("regressor")),
        ridge_alpha=float(metadata.get("ridge_alpha", 10.0)),
        feature_profile=str(metadata.get("feature_profile")),
        min_train_games=int(metadata.get("min_train_games", 500)),
        probability_method=str(metadata["probability_method"]),
        center_offsets=center_offsets_from_metadata(metadata, predictions),
        pick_overrides=pick_overrides_from_metadata(metadata),
    )
    assert_spread_explorer_matches_card(params, predictions)
    return params


def _build_refresh_lines(
    games: tuple[GameRow, ...],
    artifacts_root: Path,
    *,
    season: Any,
    week: Any,
) -> tuple[str, ...]:

    try:
        revisions = load_pick_revisions(artifacts_root)
    except (ValueError, OSError):
        return ()
    triples = tuple((game.game_id, game.away, game.home) for game in games)
    return describe_week_revisions(revisions, triples, season=season, week=week)


_KNOWN_SOURCE_POLICY_CARD_STATES = {COMPLETE, DEGRADED, BLOCKED}


def _market_now_by_game(
    data_root: Path, *, now: datetime
) -> dict[str, tuple[float, int, str, float, float]]:
    from nfl_ats.market_data import current_spread_quotes, load_quote_history

    try:
        quotes = load_quote_history(
            data_root / "market" / "raw",
            since=pd.Timestamp(now) - pd.Timedelta(days=21),
        )
        if quotes.empty:
            return {}
        current = current_spread_quotes(quotes, as_of=now, coverage_window=pd.Timedelta(hours=6))
    except Exception:
        return {}
    if current.empty:
        return {}
    observed = pd.to_datetime(current["observed_at_utc"], utc=True, errors="coerce")
    current = current.loc[observed.ge(pd.Timestamp(now) - pd.Timedelta(hours=48))]
    result: dict[str, tuple[float, int, str, float, float]] = {}
    for _, row in current.iterrows():
        game_id = str(row.get("nflverse_game_id") or "")
        value = _number(row.get("home_spread_mean"))
        low = _number(row.get("home_spread_min"))
        high = _number(row.get("home_spread_max"))
        books = int(_number(row.get("bookmakers")) or 0)
        if game_id and value is not None and low is not None and high is not None:
            label = "1 book" if books == 1 else f"{books} books"
            result[game_id] = (value, books, label, low, high)
    return result


def _waterfall_qb_points(artifacts_root: Path) -> dict[str, tuple[float, int, str]]:
    latest = artifacts_root / "waterfall_feed" / "latest.json"
    try:
        pointer = read_json(latest)
        feed = read_json(
            artifacts_root / "waterfall_feed" / str(pointer.get("latest")) / "feed.json"
        )
    except (OSError, ValueError, TypeError):
        return {}
    games = feed.get("games")
    if isinstance(games, Mapping):
        entries: list[Any] = list(games.values())
    elif isinstance(games, list):
        entries = games
    else:
        entries = []
    result: dict[str, tuple[float, int, str]] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        picked_side = str(entry.get("picked_side") or "").upper()
        for step in entry.get("steps") or []:
            if isinstance(step, Mapping) and step.get("family") == "player_qb":
                delta = _number(step.get("delta_points"))
                direction = int(_number(step.get("direction")) or 0)
                if delta is not None:
                    result[str(entry.get("game_id"))] = (abs(delta), direction, picked_side)
    return result


def _quarterback_notes(artifacts_root: Path, ordered: pd.DataFrame) -> dict[str, str]:
    lineup_path = artifacts_root / "lineups" / "current" / "lineups.json"
    try:
        payload = read_json(lineup_path)
    except (OSError, ValueError):
        return {}
    games = payload.get("games") if isinstance(payload, Mapping) else None
    if not isinstance(games, Mapping):
        return {}
    qb_points = _waterfall_qb_points(artifacts_root)
    notes: dict[str, str] = {}
    for _, row in ordered.iterrows():
        game_id = str(row["game_id"])
        block = games.get(game_id)
        if not isinstance(block, Mapping):
            continue
        sentences: list[str] = []
        for side in ("away", "home"):
            team_block = block.get(side)
            if not isinstance(team_block, Mapping):
                continue
            team = str(team_block.get("team") or row.get(f"{side}_team") or "")
            quarterbacks = [
                player
                for player in team_block.get("players") or []
                if isinstance(player, Mapping) and str(player.get("position")) == "QB"
            ]
            if not quarterbacks:
                continue
            listed = sorted(
                quarterbacks,
                key=lambda p: int(_number(p.get("listed_depth") or p.get("depth")) or 99),
            )
            starter = listed[0]
            status = str(starter.get("injury_status") or "")
            if not status.lower().startswith(("out", "doubtful")):
                continue
            text = f"{team}'s listed starter {starter.get('name')} is {status}"
            others_out = [
                p for p in listed[1:] if str(p.get("injury_status") or "").lower().startswith("out")
            ]
            projected = [
                p
                for p in listed
                if p not in others_out
                and p is not starter
                and _number(p.get("play_probability")) not in (None, 0.0)
            ]
            if others_out:
                text += (
                    f"; the listed backup {others_out[0].get('name')} is Out as well, so the "
                    "model has no read on the quarterback who will actually start"
                )
            elif projected:
                text += f"; {projected[0].get('name')} is the projected starter"
            start_probability = _number(row.get(f"{side}_qb_start_probability"))
            if start_probability is not None:
                text += (
                    ". The model priced this game with a backup at quarterback "
                    f"({start_probability:.0%} chance the listed starter plays)"
                )
            points = qb_points.get(game_id)
            if points is not None and points[2] in {"HOME", "AWAY"}:
                home_team = str(row.get("home_team"))
                away_team = str(row.get("away_team"))
                picked_home = points[2] == "HOME"
                picked = home_team if picked_home else away_team
                other = away_team if picked_home else home_team
                toward = picked if points[1] >= 0 else other
                text += (
                    f"; its quarterback inputs move this game {points[0]:.1f} points toward "
                    f"{toward}"
                )
            sentences.append(text + ".")
        if sentences:
            notes[game_id] = "Quarterback: " + " ".join(sentences)
    return notes


def _quarterback_practice_flags(
    artifacts_root: Path, ordered: pd.DataFrame
) -> dict[str, tuple[str, str]]:
    try:
        payload = read_json(artifacts_root / "lineups" / "current" / "lineups.json")
    except (OSError, ValueError):
        return {}
    games = payload.get("games") if isinstance(payload, Mapping) else None
    if not isinstance(games, Mapping):
        return {}
    flags: dict[str, tuple[str, str]] = {}
    for _, row in ordered.iterrows():
        game_id = str(row["game_id"])
        block = games.get(game_id)
        if not isinstance(block, Mapping):
            continue
        labels: list[str] = []
        sentences: list[str] = []
        for side in ("away", "home"):
            team_block = block.get(side)
            if not isinstance(team_block, Mapping):
                continue
            team = str(team_block.get("team") or row.get(f"{side}_team") or "")
            quarterbacks = [
                player
                for player in team_block.get("players") or []
                if isinstance(player, Mapping) and str(player.get("position")) == "QB"
            ]
            if not quarterbacks:
                continue
            starter = min(
                quarterbacks,
                key=lambda p: int(_number(p.get("listed_depth") or p.get("depth")) or 99),
            )
            status = str(starter.get("injury_status") or "").lower()
            if "did not participate" in status:
                labels.append(f"{team} QB1 missed practice")
                sentences.append(f"{starter.get('name')} ({team}) did not practice")
            elif "limited participation" in status:
                labels.append(f"{team} QB1 limited")
                sentences.append(f"{starter.get('name')} ({team}) was limited in practice")
        if labels:
            flags[game_id] = (
                " · ".join(labels),
                "Latest practice report: "
                + "; ".join(sentences)
                + ". No game status has been issued yet.",
            )
    return flags


STATUS_SCENARIO_DIRECTORY = "ui33_scenarios"
STATUS_SCENARIO_BASIS = "served_qb_input"


@dataclass(frozen=True)
class StatusScenario:
    line: str
    players: tuple[str, ...]
    pick_team: str
    card_published_at_utc: pd.Timestamp


def _status_scenarios(
    scenario_root: Path,
    artifacts_root: Path,
    *,
    active: Mapping[str, Any],
    forecast_artifact: str,
    season: float | None,
    week: float | None,
) -> dict[str, StatusScenario]:
    if season is None or week is None:
        return {}
    paths = sorted(scenario_root.glob(f"{int(season)}_week{int(week):02d}_*.json"))
    if not paths:
        return {}
    try:
        payload: Any = read_json(paths[-1])
        pointer: Any = read_json(artifacts_root / "active_pick_probability.json")
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, Mapping) or not isinstance(pointer, Mapping):
        return {}
    model_id = str(active.get("model_id") or "")
    pick_probability_artifact = str(pointer.get("artifact") or "")
    keys_match = (
        payload.get("basis") == STATUS_SCENARIO_BASIS
        and bool(model_id)
        and bool(pick_probability_artifact)
        and str(payload.get("active_model_id") or "") == model_id
        and str(pointer.get("active_model_id") or "") == model_id
        and str(payload.get("pick_probability_artifact") or "") == pick_probability_artifact
        and str(payload.get("active_forecast_artifact") or "") == forecast_artifact
    )
    if not keys_match:
        return {}
    scenarios: dict[str, StatusScenario] = {}
    for game in payload.get("games") or []:
        if not isinstance(game, Mapping) or game.get("card_from_active_forecast") is not True:
            continue
        line = str(game.get("board_line") or "").strip()
        players = tuple(str(player) for player in game.get("flagged_players") or [] if player)
        if not line or not players:
            continue
        try:
            published = pd.Timestamp(str(game.get("card_published_at_utc") or ""))
        except ValueError:
            continue
        if pd.isna(published) or published.tzinfo is None:
            continue
        scenarios[str(game.get("game_id"))] = StatusScenario(
            line=line,
            players=players,
            pick_team=str(game.get("pick_team") or ""),
            card_published_at_utc=published,
        )
    return scenarios


def _shown_status(
    scenario: StatusScenario | None,
    card: FrozenPick | None,
    *,
    pick_team: str,
    market_spread: float,
    probability: float,
    word: str,
) -> StatusScenario | None:
    if scenario is None or card is None:
        return None
    same_card = (
        card.published_at_utc == scenario.card_published_at_utc
        and card.pick_team == pick_team == scenario.pick_team
        and card.market_spread == market_spread
        and round(card.displayed_score, SCORE_PLACES) == round(probability, SCORE_PLACES)
        and card.strength_word == word
    )
    return scenario if same_card else None


def week_status_scenarios(
    artifacts_root: Path,
    *,
    active: Mapping[str, Any],
    forecast_artifact: str,
    season: float | None,
    week: float | None,
    now: datetime,
) -> tuple[dict[str, StatusScenario], dict[str, FrozenPick]]:
    scenarios = _status_scenarios(
        artifacts_root / STATUS_SCENARIO_DIRECTORY,
        artifacts_root,
        active=active,
        forecast_artifact=forecast_artifact,
        season=season,
        week=week,
    )
    if not scenarios or season is None or week is None:
        return {}, {}
    open_cards = frozen_picks(
        artifacts_root, now=now, season=int(season), week=int(week), include_open=True
    )
    return scenarios, open_cards


def card_status_lines(
    artifacts_root: Path,
    predictions: pd.DataFrame,
    *,
    active: dict[str, Any],
    season: int,
    week: int,
    now: datetime,
    pick_probability: PickProbabilityModel | None,
) -> dict[str, str]:
    forecast_dir = active_artifact_path(artifacts_root, active, "weekly_forecast")
    if forecast_dir is None:
        return {}
    scenarios, open_cards = week_status_scenarios(
        artifacts_root,
        active=active,
        forecast_artifact=forecast_dir.relative_to(artifacts_root.resolve()).as_posix(),
        season=season,
        week=week,
        now=now,
    )
    if not scenarios:
        return {}
    locked = frozen_picks(artifacts_root, now=now, season=season, week=week)
    bands = (
        StrengthBands(
            lean_min=pick_probability.lean_minimum, strong_min=pick_probability.strong_minimum
        )
        if pick_probability is not None
        else None
    )
    lines: dict[str, str] = {}
    for _, row in predictions.iterrows():
        game_id = str(row["game_id"])
        if game_id in locked:
            continue
        team, probability = pick_side(row)
        shown = _shown_status(
            scenarios.get(game_id),
            open_cards.get(game_id),
            pick_team=team,
            market_spread=float(row["spread_line"]),
            probability=probability,
            word=row_confidence_word(row, bands),
        )
        if shown is not None:
            lines[game_id] = shown.line
    return lines


def _played_side_explanation(explanation: str, *, pick_team: str, model_team: str) -> str:
    if pick_team == model_team:
        return explanation
    return (
        f"{pick_team} is the card's pick after the latest line and injury check. "
        f"The model's own read: {explanation}"
    )


KEY_NUMBER_NOTE_REACH = 0.5


def _key_number_note(
    sweep: pd.DataFrame, game_id: str, pick_team: str, home: str, market_spread: float
) -> str | None:
    required = {"game_id", "alternative_line", "push_probability"}
    if sweep.empty or not required.issubset(sweep.columns) or isnan(market_spread):
        return None
    rows = sweep.loc[sweep["game_id"].astype(str).eq(game_id)]
    pick_line = market_spread * (-1.0 if pick_team == home else 1.0)
    size = abs(market_spread)
    for key in KEY_LINE_ATOMS:
        gap = size - key
        if abs(gap) > KEY_NUMBER_NOTE_REACH:
            continue
        target = key if market_spread >= 0 else -key
        matches = [
            float(push)
            for line, push in zip(rows["alternative_line"], rows["push_probability"], strict=True)
            if isclose(float(line), target)
        ]
        if len(matches) != 1:
            return None
        chance = matches[0]
        if not isfinite(chance):
            return None
        landing = f"about {chance:.0%} of games like this land exactly on {key:g}"
        if gap == 0:
            return f"This line is {key:g}, a common winning margin: {landing}, which is a push."
        helps = pick_line * gap > 0
        side = "your side" if helps else "the other side"
        return (
            f"This line sits next to {key:g}, a common winning margin: {landing}, "
            f"which lands on {side}."
        )
    return None


def _explanation_with_qb_note(explanation: str, qb_note: str | None) -> str:
    if not qb_note:
        return explanation
    if explanation == EXPLANATION_NOT_RECORDED_TEXT:
        return qb_note
    return f"{qb_note} {explanation}"


def _load_pick_explanation_sides(forecast_dir: Path | None) -> dict[str, str]:

    if forecast_dir is None:
        return {}
    path = forecast_dir / "explanations.json"
    if not path.is_file():
        return {}
    try:
        payload = read_json(path)
    except (ValueError, OSError):
        return {}
    sides: dict[str, str] = {}
    for item in payload.get("explanations") or []:
        if not isinstance(item, Mapping):
            continue
        try:
            explanation = PickExplanation.from_dict(item)
        except Exception:
            continue
        if explanation.game_id and explanation.model_probability.pick_side:
            sides[explanation.game_id] = explanation.model_probability.pick_side
    return sides


def _load_pick_explanations(forecast_dir: Path | None) -> dict[str, str]:

    if forecast_dir is None:
        return {}
    path = forecast_dir / "explanations.json"
    if not path.is_file():
        return {}
    try:
        payload = read_json(path)
    except (ValueError, OSError):
        return {}
    texts: dict[str, str] = {}
    for item in payload.get("explanations") or []:
        if not isinstance(item, Mapping):
            continue
        try:
            explanation = PickExplanation.from_dict(item)
        except Exception:
            continue
        if explanation.game_id and explanation.text:
            texts[explanation.game_id] = explanation.text
    return texts


def _load_tiebreaker_view(
    forecast_dir: Path | None,
    metadata: Mapping[str, Any],
    *,
    active: Mapping[str, Any] | None = None,
) -> TiebreakerView:

    block: dict[str, Any] | None = None
    if forecast_dir is not None:
        path = forecast_dir / "tiebreaker.json"
        if path.is_file():
            try:
                on_disk = read_json(path)
            except (ValueError, OSError):
                on_disk = None
            if isinstance(on_disk, dict):
                block = on_disk
    if block is None:
        from_metadata = metadata.get("tiebreaker")
        if isinstance(from_metadata, dict):
            block = from_metadata
    if block is None:
        return _default_tiebreaker_view()

    expected_model = (
        active.get("model_id") if active is not None else metadata.get("active_model_id")
    )
    if not expected_model or block.get("model_id") != expected_model:
        return _default_tiebreaker_view()
    if active is not None and block.get("forecast_artifact") != active.get(
        "weekly_forecast", {}
    ).get("artifact"):
        return _default_tiebreaker_view()
    for key in ("season", "week"):
        expected = metadata.get(key)
        if expected is None or block.get(key) != expected:
            return _default_tiebreaker_view()
        if active is not None and active.get("weekly_forecast", {}).get(key) != expected:
            return _default_tiebreaker_view()

    home = str(block.get("home") or "")
    away = str(block.get("away") or "")
    market_total = _number(block.get("current_median_total", block.get("market_total")))
    blended_total = _number(block.get("blended_total"))
    if not home or not away or market_total is None or blended_total is None:
        return _default_tiebreaker_view()
    guess_home_raw = block.get("guess_home")
    guess_away_raw = block.get("guess_away")
    guess_home = int(guess_home_raw) if isinstance(guess_home_raw, (int, float)) else None
    guess_away = int(guess_away_raw) if isinstance(guess_away_raw, (int, float)) else None
    return TiebreakerView(
        recorded=True,
        home_team=home,
        away_team=away,
        market_total=market_total,
        blended_total=blended_total,
        implied_margin=_number(block.get("lattice_centre_margin", block.get("implied_margin"))),
        guess_home=guess_home,
        guess_away=guess_away,
        note=(
            "The score guess follows changes in the market total before picks lock. "
            "It stays consistent with our pick."
            if block.get("total_move_status") == "adjusted"
            else TIEBREAKER_NUDGE_NOTE
        ),
    )


def _live_source_policy_view(
    *,
    data_root: Path | None,
    artifacts_root: Path | None,
    now: datetime,
    arrest_snapshot_at: Any,
    arrest_snapshot_id: str | None,
) -> SourcePolicyView | None:

    try:
        live_report = report_for_publication(
            data_root=data_root,
            artifacts_root=artifacts_root,
            now=now,
            arrest_snapshot_at=arrest_snapshot_at,
            arrest_snapshot_id=arrest_snapshot_id,
        )
    except Exception:
        return None
    evaluated_dt = _parse_iso_utc(live_report.evaluated_at_utc)
    rows: list[SourcePolicyRow] = []
    for source_state in live_report.sources:
        observed_at = None
        if evaluated_dt is not None and source_state.age_minutes is not None:
            observed_at = (evaluated_dt - timedelta(minutes=source_state.age_minutes)).isoformat()
        rows.append(
            SourcePolicyRow(
                source_id=source_state.source_id,
                state=source_state.state,
                observed_at=observed_at,
                budget_minutes=source_state.budget_minutes,
                reason=source_state.reason,
                due_at_utc=source_state.due_at_utc,
            )
        )
    for source_id in live_report.unobserved:
        rows.append(
            SourcePolicyRow(
                source_id=source_id,
                state="unobserved",
                observed_at=None,
                budget_minutes=None,
                reason="no observation was supplied for this source",
            )
        )
    return SourcePolicyView(
        card_state=live_report.state,
        evaluated_at=live_report.evaluated_at_utc,
        rows=tuple(rows),
        recorded=False,
        computed_live=True,
    )


def _load_source_policy_view(
    metadata: Mapping[str, Any],
    forecast_dir: Path | None,
    *,
    data_root: Path | None = None,
    artifacts_root: Path | None = None,
    now: datetime | None = None,
    arrest_snapshot_at: Any = None,
    arrest_snapshot_id: str | None = None,
) -> SourcePolicyView:

    block: dict[str, Any] | None = None
    if forecast_dir is not None:
        source_policy_path = forecast_dir / "source_policy.json"
        if source_policy_path.is_file():
            try:
                on_disk = read_json(source_policy_path)
            except (ValueError, OSError):
                on_disk = None
            if isinstance(on_disk, dict):
                block = on_disk
    if block is None:
        from_metadata = metadata.get("source_policy")
        if isinstance(from_metadata, dict):
            block = from_metadata
    if block is None:
        if data_root is not None or artifacts_root is not None:
            live_view = _live_source_policy_view(
                data_root=data_root,
                artifacts_root=artifacts_root,
                now=now or datetime.now(UTC),
                arrest_snapshot_at=arrest_snapshot_at,
                arrest_snapshot_id=arrest_snapshot_id,
            )
            if live_view is not None:
                return live_view
        return _default_source_policy_view()

    evaluated_at_raw = block.get("evaluated_at_utc")
    evaluated_at = (
        evaluated_at_raw if isinstance(evaluated_at_raw, str) and evaluated_at_raw else None
    )
    evaluated_dt = _parse_iso_utc(evaluated_at) if evaluated_at is not None else None

    rows: list[SourcePolicyRow] = []
    sources = block.get("sources")
    if isinstance(sources, Mapping):
        for source_id in sorted(str(key) for key in sources):
            entry = sources[source_id]
            if not isinstance(entry, Mapping):
                continue
            age_minutes = _number(entry.get("age_minutes"))
            observed_at = None
            if evaluated_dt is not None and age_minutes is not None:
                observed_at = (evaluated_dt - timedelta(minutes=age_minutes)).isoformat()
            budget_raw = entry.get("budget_minutes")
            budget_minutes = int(budget_raw) if isinstance(budget_raw, (int, float)) else None
            rows.append(
                SourcePolicyRow(
                    source_id=source_id,
                    state=str(entry.get("state") or SOURCE_POLICY_NOT_RECORDED),
                    observed_at=observed_at,
                    budget_minutes=budget_minutes,
                    reason=str(entry.get("reason") or ""),
                    due_at_utc=str(entry.get("due_at_utc") or "") or None,
                )
            )
    unobserved = block.get("unobserved")
    if isinstance(unobserved, list):
        for source_id in unobserved:
            rows.append(
                SourcePolicyRow(
                    source_id=str(source_id),
                    state="unobserved",
                    observed_at=None,
                    budget_minutes=None,
                    reason="no observation was supplied for this source",
                )
            )

    state_raw = str(block.get("state") or "")
    card_state = (
        state_raw if state_raw in _KNOWN_SOURCE_POLICY_CARD_STATES else SOURCE_POLICY_NOT_RECORDED
    )
    return SourcePolicyView(
        card_state=card_state, evaluated_at=evaluated_at, rows=tuple(rows), recorded=True
    )


def _confidence_legend_text(bands: StrengthBands | None, landing_sentence: str) -> str:
    if bands is None:
        return landing_sentence
    lean_pct = f"{bands.lean_min:.1%}"
    strong_pct = f"{bands.strong_min:.1%}"
    legend = (
        "Slight, Lean and Strong split the chances into thirds of the card's own record: "
        f"Lean from {lean_pct}, Strong from {strong_pct}."
    )
    return f"{legend} {landing_sentence}".strip()


def _load_side_pot(
    artifacts_root: Path, season: float | None, week: float | None
) -> tuple[str, int | None]:
    if season is None or week is None:
        return "", None
    path = artifacts_root / "thanksgiving_total" / f"{int(season)}_week{int(week)}.json"
    if not path.is_file():
        return "", None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        guess = int(payload["combined_guess"])
        low, high = (int(value) for value in payload["middle_half"])
        games = [dict(game) for game in payload["games"]]
    except (OSError, ValueError, KeyError, TypeError):
        return "", None
    if payload.get("status") != "ok" or not games:
        return "", None
    matchups = [str(game["matchup"]) for game in games]
    picks = [str(game["card_pick"]) for game in games if game.get("card_pick")]
    games_text = ", ".join(matchups[:-1]) + f" and {matchups[-1]}"
    text = (
        f"A separate pool prize goes to whoever gets all three Thanksgiving games right "
        f"({games_text}) and comes closest to their combined final score. Our combined "
        f"score guess is {guess} points, the middle of what the sportsbook totals expect "
        f"in the games where all three of our picks win; half of such outcomes land "
        f"between {low} and {high}."
    )
    if len(picks) == len(games):
        text += f" It assumes {', '.join(picks[:-1])} and {picks[-1]} all cover."
    return text, guess


def load_board_content(
    artifacts_root: Path,
    *,
    data_root: Path | None = None,
    generated_at: datetime | None = None,
    require_fresh_arrest_overlay: bool = False,
) -> BoardContent:

    generated = (generated_at or datetime.now(UTC)).astimezone(UTC)
    resolved_data_root = data_root if data_root is not None else _default_data_root()
    artifacts = load_public_board_artifacts(artifacts_root)

    game_type = (
        str(artifacts.predictions["game_type"].iloc[0])
        if "game_type" in artifacts.predictions and not artifacts.predictions.empty
        else "REG"
    )
    week_label = _WEEK_LABELS.get(game_type, f"Week {artifacts.metadata.get('week')}")

    locked_best_pick_id = (
        locked_best_pick(
            artifacts_root,
            season=int(artifacts.metadata.get("season") or 0),
            week=int(artifacts.metadata.get("week") or 0),
            now=generated,
        )
        if game_type == "REG" and not artifacts.predictions.empty
        else None
    )
    view = (
        resolve_card_view(
            artifacts.predictions,
            artifacts.sweep,
            artifacts.metadata,
            data_root=resolved_data_root,
            now=generated,
            require_fresh_arrest_overlay=require_fresh_arrest_overlay,
            renominated_game_id=served_best_pick(
                artifacts_root,
                season=int(artifacts.metadata.get("season") or 0),
                week=int(artifacts.metadata.get("week") or 0),
            ),
            locked_game_id=locked_best_pick_id,
            artifacts_root=artifacts_root,
        )
        if game_type == "REG" and not artifacts.predictions.empty
        else None
    )

    final = view.predictions if view is not None else artifacts.predictions
    pick_probability = view.pick_probability if view is not None else None
    calibrated_mass = (
        pick_probability is not None
        and pick_probability.base_probability_policy == BASE_PROBABILITY_POLICY
    )
    served_sweep = (
        calibrated_discrete_sweep(artifacts.sweep, final) if calibrated_mass else artifacts.sweep
    )
    if pick_probability is None:
        strength_bands = None
        final = attach_displayed_confidence(final, None)
    else:
        strength_bands = StrengthBands(
            lean_min=pick_probability.lean_minimum, strong_min=pick_probability.strong_minimum
        )
    pool_order = _pool_board_order(
        resolved_data_root,
        season=artifacts.metadata.get("season"),
        week=artifacts.metadata.get("week"),
    )
    if pool_order and "game_id" in final:
        final = final.assign(_pool_order=final["game_id"].astype(str).map(pool_order))
    sort_columns = [column for column in ("_pool_order", "kickoff", "game_id") if column in final]
    ordered = final.sort_values(sort_columns, na_position="last") if sort_columns else final
    ordered = ordered.drop(columns="_pool_order", errors="ignore")

    flip_member_ids_by_game: dict[str, tuple[str, ...]] = {}
    if view is not None and view.production_overlay is not None:
        flip_member_ids_by_game = {
            game.game_id: tuple(game.member_ids) for game in view.production_overlay.games
        }
    elif view is not None:
        for flip in view.overlay.flips:
            flip_member_ids_by_game[str(flip.game_id)] = (COACH_FADE,)
        for arrest_flip in view.arrest_overlay.flips:
            existing = flip_member_ids_by_game.get(str(arrest_flip.game_id), ())
            flip_member_ids_by_game[str(arrest_flip.game_id)] = (
                *existing,
                PLAYER_ARRESTS_BACK_SIDE_POLICY,
            )
    flipped_game_ids = set() if calibrated_mass else set(flip_member_ids_by_game)

    best_pick_id = view.nomination.active_game_id if view is not None else None
    best_pick_note = _best_pick_note(view.nomination) if view is not None else ""
    best_pick_gap_points = (
        _best_pick_probability_gap(
            final,
            active_game_id=best_pick_id,
            active_rule=view.nomination.active_rule,
            locked_game_id=locked_best_pick_id,
            as_of=generated,
        )
        if view is not None
        else None
    )

    raw_probability_by_game: dict[str, float] = {}
    baseline_home_spread_by_game: dict[str, float] = {}
    if {"game_id", "home_cover_probability"}.issubset(artifacts.predictions.columns):
        for _, raw_row in artifacts.predictions.iterrows():
            raw_value = _number(raw_row.get("home_cover_probability"))
            if raw_value is not None:
                raw_probability_by_game[str(raw_row["game_id"])] = raw_value
            baseline_line = _number(raw_row.get("spread_line"))
            if baseline_line is not None:
                baseline_home_spread_by_game[str(raw_row["game_id"])] = baseline_line

    outcomes = _load_game_outcomes(resolved_data_root, artifacts_root)
    outcome_by_game_id: dict[str, tuple[Any, Any, Any]] = {}
    if not outcomes.empty:
        for _, outcome_row in outcomes.iterrows():
            outcome_by_game_id[str(outcome_row["game_id"])] = (
                outcome_row.get("result"),
                outcome_row.get("home_score"),
                outcome_row.get("away_score"),
            )

    spread_explorer_params = (
        {}
        if calibrated_mass
        else _load_spread_explorer_params(
            artifacts.metadata, artifacts.predictions, resolved_data_root
        )
    )

    forecast_dir = active_artifact_path(artifacts_root, artifacts.active, "weekly_forecast")
    if forecast_dir is None:
        raise ValueError("Active ATS model has no linked weekly forecast")
    baseline_recommendations_path = forecast_dir / "recommendations.csv"
    baseline_metadata_path = forecast_dir / "metadata.json"
    baseline_forecast_artifact = forecast_dir.relative_to(artifacts_root.resolve()).as_posix()
    if not pd.read_csv(baseline_recommendations_path).equals(artifacts.predictions):
        raise ValueError("Weekly forecast changed while the published card was built")
    if read_json(baseline_metadata_path) != artifacts.metadata:
        raise ValueError("Weekly forecast metadata changed while the published card was built")
    baseline_recommendations_sha256 = sha256_file(baseline_recommendations_path)
    baseline_metadata_sha256 = sha256_file(baseline_metadata_path)
    baseline_created_text = artifacts.metadata.get("created_at_utc")
    if not isinstance(baseline_created_text, str) or not baseline_created_text.strip():
        raise ValueError("Weekly forecast metadata has no valid creation time")
    try:
        baseline_created = datetime.fromisoformat(baseline_created_text.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("Weekly forecast metadata has no valid creation time") from error
    if baseline_created.tzinfo is None or baseline_created.utcoffset() is None:
        raise ValueError("Weekly forecast metadata creation time has no timezone")
    baseline_created_at_utc = pd.Timestamp(baseline_created.astimezone(UTC))
    source_policy_view = _load_source_policy_view(
        artifacts.metadata,
        forecast_dir,
        data_root=resolved_data_root,
        artifacts_root=artifacts_root,
        now=generated,
        arrest_snapshot_at=(
            view.arrest_overlay.snapshot_fetched_at_utc if view is not None else None
        ),
        arrest_snapshot_id=(view.arrest_overlay.snapshot_id if view is not None else None),
    )
    pick_explanations = _load_pick_explanations(forecast_dir)
    pick_explanation_sides = _load_pick_explanation_sides(forecast_dir)
    tiebreaker_view = _load_tiebreaker_view(
        forecast_dir, artifacts.metadata, active=artifacts.active
    )
    tiebreaker_view = replace(
        tiebreaker_view,
        season_error_text=_tiebreaker_season_error_text(
            artifacts_root, season=_number(artifacts.metadata.get("season")), outcomes=outcomes
        ),
    )

    games: list[GameRow] = []
    week_sunday_lock = _week_sunday_lock(ordered)
    deadlines = game_deadlines(ordered)
    season_number = _number(artifacts.metadata.get("season"))
    week_number = _number(artifacts.metadata.get("week"))
    side_pot_text, side_pot_guess = _load_side_pot(artifacts_root, season_number, week_number)
    frozen = frozen_picks(
        artifacts_root,
        now=generated,
        season=int(season_number) if season_number is not None else None,
        week=int(week_number) if week_number is not None else None,
    )
    published_rows: list[dict[str, Any]] = []
    played_overrides = _played_side_overrides(
        artifacts_root, season=season_number, week=week_number
    )
    market_now_by_game = _market_now_by_game(resolved_data_root, now=generated)
    tuesday_market = _tuesday_market_by_game(
        resolved_data_root, season=season_number, week=week_number, ordered=ordered
    )
    qb_notes = _quarterback_notes(artifacts_root, ordered)
    qb_practice_flags = _quarterback_practice_flags(artifacts_root, ordered)
    status_scenarios, open_cards = week_status_scenarios(
        artifacts_root,
        active=artifacts.active,
        forecast_artifact=baseline_forecast_artifact,
        season=season_number,
        week=week_number,
        now=generated,
    )
    best_pick_ranking, best_pick_ranking_as_of = load_best_pick_ranking(
        artifacts_root, season=season_number, week=week_number, now=generated
    )
    for _, row in ordered.iterrows():
        game_id = str(row["game_id"])
        team, probability = pick_side(row)
        model_team = team
        word = row_confidence_word(row, strength_bands)
        played = (
            _played_pick(row, played_overrides[game_id], strength_bands)
            if not calibrated_mass and game_id in played_overrides
            else None
        )
        if played is not None:
            team, probability, word = played
        lock_label, locks_before_kickoff = pick_lock_label(row.get("kickoff"), week_sunday_lock)
        lock_deadline = deadlines.get(game_id)
        lock_deadline_utc = (
            lock_deadline.isoformat()
            if lock_deadline is not None and not pd.isna(lock_deadline)
            else None
        )
        home_team = str(row["home_team"])
        away_team = str(row["away_team"])
        market_spread = float(row["spread_line"])
        frozen_pick = frozen.get(game_id)
        if frozen_pick is not None:
            team = frozen_pick.pick_team
            probability = frozen_pick.displayed_score
            word = frozen_pick.strength_word
            market_spread = frozen_pick.market_spread
        elif game_id in deadlines:
            baseline_home_spread = baseline_home_spread_by_game.get(game_id)
            if baseline_home_spread is None or abs(baseline_home_spread - market_spread) > 1e-10:
                raise ValueError(f"Weekly forecast baseline line mismatch for {game_id}")
            published_rows.append(
                {
                    "season": artifacts.metadata.get("season"),
                    "week": artifacts.metadata.get("week"),
                    "game_id": game_id,
                    "away_team": away_team,
                    "home_team": home_team,
                    "kickoff": pd.Timestamp(str(row.get("kickoff"))),
                    "pick_deadline_utc": deadlines[game_id],
                    "pick_team": team,
                    "market_spread": market_spread,
                    "displayed_score": probability,
                    "strength_word": word,
                    "baseline_forecast_artifact": baseline_forecast_artifact,
                    "baseline_created_at_utc": baseline_created_at_utc,
                    "baseline_home_spread": baseline_home_spread,
                    "baseline_recommendations_sha256": baseline_recommendations_sha256,
                    "baseline_metadata_sha256": baseline_metadata_sha256,
                }
            )
        result, home_score, away_score = outcome_by_game_id.get(game_id, (None, None, None))
        if calibrated_mass and frozen_pick is not None:
            flip_line_value, flip_held_value, flip_reason_value = None, False, None
        else:
            flip_line_value, flip_held_value, flip_reason_value = _flip_line(
                game_id,
                home_team,
                team,
                market_spread,
                () if calibrated_mass else flip_member_ids_by_game.get(game_id, ()),
                served_sweep,
                spread_explorer_params,
            )
        is_game_final, cover_result, final_score_text = _game_final_state(
            home=home_team,
            away=away_team,
            pick_team=team,
            market_spread=market_spread,
            result=result,
            home_score=home_score,
            away_score=away_score,
        )
        status_scenario = (
            None
            if frozen_pick is not None or is_game_final
            else _shown_status(
                status_scenarios.get(game_id),
                open_cards.get(game_id),
                pick_team=team,
                market_spread=market_spread,
                probability=probability,
                word=word,
            )
        )
        market_now = market_now_by_game.get(game_id)
        tuesday_line = tuesday_market.get(game_id)
        pool_hook_effect = (
            _pool_hook_effect(pick_probability, row, team == home_team)
            if calibrated_mass and pick_probability is not None
            else None
        )
        pool_edge = (
            None
            if tuesday_line is None
            else (tuesday_line - market_spread)
            if team == home_team
            else (market_spread - tuesday_line)
        )
        games.append(
            GameRow(
                game_id=game_id,
                gameday=_parse_gameday(row.get("gameday"), date(1970, 1, 1)),
                weekday_name=str(row.get("weekday") or ""),
                home=home_team,
                away=away_team,
                market_spread=market_spread,
                pick_team=team,
                pick_probability=probability,
                confidence_word=word,
                is_best=best_pick_id is not None and game_id == best_pick_id,
                is_flipped=game_id in flipped_game_ids,
                flip_member_labels=() if calibrated_mass else _flip_member_labels(view, game_id),
                final=is_game_final,
                cover_result=cover_result,
                final_score_text=final_score_text,
                lock_label=lock_label,
                locks_before_kickoff=locks_before_kickoff,
                lock_deadline_utc=lock_deadline_utc,
                flip_line=flip_line_value,
                flip_held=flip_held_value,
                flip_reason=flip_reason_value,
                explanation_text=" ".join(
                    part
                    for part in (
                        (
                            f"{team} was the side on the board when picks locked, "
                            "so that remains the pick."
                            if calibrated_mass and frozen_pick is not None
                            else _explanation_with_qb_note(
                                _played_side_explanation(
                                    pick_explanations.get(game_id, EXPLANATION_NOT_RECORDED_TEXT),
                                    pick_team=team,
                                    model_team=pick_explanation_sides.get(game_id, model_team),
                                ),
                                qb_notes.get(game_id),
                            )
                        ),
                        _key_number_note(served_sweep, game_id, team, home_team, market_spread)
                        if calibrated_mass
                        else None,
                    )
                    if part
                ),
                market_now=market_now[0] if market_now is not None else None,
                market_now_books=market_now[1] if market_now is not None else 0,
                market_now_book_label=market_now[2] if market_now is not None else "",
                market_now_low=market_now[3] if market_now is not None else None,
                market_now_high=market_now[4] if market_now is not None else None,
                qb_note=qb_notes.get(game_id),
                qb_practice_flag=qb_practice_flags.get(game_id),
                status_line=status_scenario.line if status_scenario is not None else "",
                status_players=status_scenario.players if status_scenario is not None else (),
                pool_edge=pool_edge,
                pool_hook_effect=pool_hook_effect,
            )
        )

    games = _with_move_reasons(games, resolved_data_root, season_number, week_number)
    games = _with_forecast_chips(games, resolved_data_root, season_number, week_number, generated)
    games = _with_schedule_facts(games, resolved_data_root, season_number, week_number)

    if require_fresh_arrest_overlay and published_rows:
        record_published_picks(artifacts_root, published_rows, published_at=generated)

    strong_count = sum(1 for game in games if game.confidence_word == "strong")
    if calibrated_mass:
        policy = PolicyNote(
            composition_text="Calibrated cover chances guide every pick.",
            rich_narrative="Situational evidence is weighed within each game's cover chance.",
            policy_id=None,
            policy_fingerprint=None,
            members_text=None,
        )
        flip_count = 0
    else:
        policy, flip_count = _build_policy_note(view, strong_count, len(games))

    paper_decisions = load_paper_decisions(artifacts_root)
    served_decisions = served_paper_decisions(artifacts_root)
    games = _with_team_records(
        games, artifacts_root, served_decisions, outcomes, season_number, week_number
    )
    challenger_decisions = load_challenger_decisions(artifacts_root)
    prospective_scoreboard = _build_prospective_scoreboard(
        served_decisions, challenger_decisions, outcomes
    )
    headline = _build_headline_stats(
        artifacts_root,
        artifacts.active,
        prospective_scoreboard=prospective_scoreboard,
        calibration=pick_probability,
    )
    season_record = _build_season_record(
        served_decisions,
        outcomes,
        season=artifacts.metadata.get("season"),
        week=artifacts.metadata.get("week"),
        first_posted=paper_decisions,
    )
    pool_line_note = _build_pool_line_note(
        resolved_data_root,
        season=_number(artifacts.metadata.get("season")),
        week=_number(artifacts.metadata.get("week")),
    )

    pool_outlook = _load_pool_outlook(
        artifacts_root, resolved_data_root, week=_number(artifacts.metadata.get("week"))
    )

    waterfall_document = load_waterfall_feed_document(artifacts_root)
    require_active_waterfall_feed(waterfall_document, artifacts.active)
    waterfall_feed = waterfall_games_by_id(waterfall_document)
    lineups = load_lineups(artifacts_root)
    sim_margins = _load_sim_margins(artifacts_root)
    dives = tuple(
        _build_dive(
            game,
            sweep=pd.DataFrame() if calibrated_mass and game.game_id in frozen else served_sweep,
            waterfall_feed=waterfall_feed,
            waterfall_document=waterfall_document,
            active=artifacts.active,
            spread_explorer_params=(
                {} if calibrated_mass and game.game_id in frozen else spread_explorer_params
            ),
            raw_home_cover_probability=(
                None if calibrated_mass else raw_probability_by_game.get(game.game_id)
            ),
            lineups=lineups,
            sim_margins=sim_margins,
        )
        for game in games
    )
    findings = _build_findings(tuple(games), flip_count, calibrated=calibrated_mass)
    refresh_lines = _build_refresh_lines(
        tuple(games),
        artifacts_root,
        season=artifacts.metadata.get("season"),
        week=artifacts.metadata.get("week"),
    )

    ticker_chrome = TickerChrome(
        games=tuple(games),
        best_pick_game_id=best_pick_id,
        season=artifacts.metadata.get("season"),
        week=artifacts.metadata.get("week"),
        model_method_label=headline.model_method_label,
        page_command_suffix="",
    )
    link_preview = LinkPreview(
        title=f"ATS Terminal — {week_label}",
        description=f"This week's forced-pick board: {headline.played_card_foot_text}.",
    )

    return BoardContent(
        season=artifacts.metadata.get("season"),
        week=artifacts.metadata.get("week"),
        game_type=game_type,
        week_label=week_label,
        generated_at=generated,
        generated_at_text=generated.strftime("%Y-%m-%d %H:%M:%S UTC"),
        games=tuple(games),
        week_timeline=build_week_timeline(
            ordered, tuple(games), generated, _card_publication_time(forecast_dir)
        ),
        best_pick_game_id=best_pick_id,
        best_pick_note=best_pick_note,
        flip_count=flip_count,
        strong_count=strong_count,
        calibrated_probability=calibrated_mass,
        confidence_legend_text=_confidence_legend_text(
            strength_bands, landing_rate_sentence(pick_probability)
        ),
        headline=headline,
        policy=policy,
        dives=dives,
        findings=findings,
        disclaimer=Disclaimer(short=DISCLAIMER_SHORT, full=DISCLAIMER_FULL),
        source_policy=source_policy_view,
        injury_note=injury_pick_note(artifacts.metadata, source_policy_view),
        best_pick_ranking=best_pick_ranking,
        best_pick_ranking_as_of=best_pick_ranking_as_of,
        best_pick_gap_points=best_pick_gap_points,
        injury_coverage_note=injury_feed_coverage_note(
            resolved_data_root,
            season=season_number,
            week=week_number,
            teams_still_to_play=[
                team
                for _, pending_row in ordered.iterrows()
                if _number(outcome_by_game_id.get(str(pending_row["game_id"]), (None,))[0]) is None
                for team in (str(pending_row["home_team"]), str(pending_row["away_team"]))
            ],
            now=generated,
        ),
        tiebreaker=tiebreaker_view,
        side_pot_text=side_pot_text,
        side_pot_guess=side_pot_guess,
        rivals=_build_rival_rules(
            paper_decisions,
            challenger_decisions,
            outcomes,
            season=artifacts.metadata.get("season"),
            week=artifacts.metadata.get("week"),
        ),
        week_changes=_build_week_changes(
            tuple(games),
            paper_decisions,
            artifacts_root,
            season=artifacts.metadata.get("season"),
            week=artifacts.metadata.get("week"),
            best_pick_note=best_pick_note,
            published_at=_card_publication_time(forecast_dir),
            data_root=resolved_data_root,
            raw_probabilities=raw_probability_by_game,
            calibrated=calibrated_mass,
        ),
        ticker_chrome=ticker_chrome,
        link_preview=link_preview,
        season_record=season_record,
        pool_line_note=pool_line_note,
        pool_outlook=pool_outlook,
        refresh_lines=refresh_lines,
    )


__all__ = [
    "BANNED_BOILERPLATE",
    "CADENCE_NOTE",
    "INJURY_STATE_NAME",
    "RIVAL_RULES_METHOD_NOTE",
    "RIVAL_RULES_NONE_RECORDED",
    "RIVAL_RULES_RECORD_PENDING",
    "RIVAL_RULES_TITLE",
    "SOURCE_POLICY_LEGEND",
    "SOURCE_POLICY_NOT_RECORDED",
    "TIEBREAKER_NOT_PUBLISHED_TEXT",
    "TIEBREAKER_NUDGE_NOTE",
    "WEEK_CHANGES_METHOD_NOTE",
    "WEEK_CHANGES_NONE",
    "WEEK_CHANGES_NO_LOCK",
    "WEEK_CHANGES_TITLE",
    "AttributionPanel",
    "AttributionRow",
    "BoardContent",
    "CoverCurvePoint",
    "Disclaimer",
    "Finding",
    "GameDive",
    "GameRow",
    "HeadlineStats",
    "LinkPreview",
    "NumberProvenance",
    "NumberProvenanceError",
    "PolicyNote",
    "PoolOutlook",
    "ProspectiveScoreboard",
    "RivalRuleRow",
    "RivalRulesPanel",
    "SeasonRecordStrip",
    "SourcePolicyRow",
    "SourcePolicyView",
    "SpreadAdjusterParams",
    "TickerChrome",
    "TiebreakerView",
    "WeekChangeRow",
    "WeekChangesPanel",
    "injury_report_state",
    "late_week_change_reason",
    "load_board_content",
    "verify_number_provenance",
]
