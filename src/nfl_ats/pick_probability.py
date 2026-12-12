from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from nfl_ats.active_model import ACTIVE_ATS_MODEL_FILENAME, load_active_ats_model
from nfl_ats.bye_edge_fade_overlay import bye_edge_flag_by_game
from nfl_ats.coach_fade_overlay import OVERLAY_WEEK_MAX as COACH_WEEK_MAX
from nfl_ats.coach_fade_overlay import year_one_by_game
from nfl_ats.data import DataContractError
from nfl_ats.division_revenge_tilt_overlay import division_revenge_side_by_game
from nfl_ats.forecast_cold_visitor_tilt_overlay import forecast_cold_visitor_flag_by_game
from nfl_ats.four_overlay_composition import (
    BYE_EDGE_FADE,
    COACH_FADE,
    COMPOSITION_ORDER,
    DIVISION_REVENGE_TILT,
    FORECAST_COLD_VISITOR_TILT,
    INTERIM_HC_FIRST_GAME_TILT,
    OWNER_HELD_MEMBERS,
    PBP08_PROTECTION_MISMATCH_TILT,
    PLAYER_ARRESTS_BACK_SIDE_POLICY,
    PRECIP_HIGH_TOTAL_TILT,
    TANK_ZONE_FADE_TILT,
)
from nfl_ats.mass_preserving_lattice import BASE_PROBABILITY_POLICY
from nfl_ats.player_arrests_back_side_overlay import _broad_side_flags
from nfl_ats.pool_hook import HOOK_COLUMN
from nfl_ats.tank_zone_fade_tilt_overlay import OVERLAY_WEEK_MAX as TANK_ZONE_WEEK_MAX
from nfl_ats.tank_zone_fade_tilt_overlay import OVERLAY_WEEK_MIN as TANK_ZONE_WEEK_MIN
from nfl_ats.tank_zone_fade_tilt_overlay import tank_zone_flag_by_game

PICK_PROBABILITY_ARTIFACT_ROOT = "pick_probability"
ACTIVE_PICK_PROBABILITY_FILENAME = "active_pick_probability.json"
COEFFICIENTS_FILENAME = "coefficients.json"
METADATA_FILENAME = "metadata.json"
SCHEMA_VERSION = 1
PICK_PROBABILITY_POLICY = "four_term_pick_probability_v1"
MARKET_MOVE_FEATURE_LEGACY = "leader_median_pre_sunday_v1"
MARKET_MOVE_FEATURE_SUNDAY = "leader_median_through_sunday_prekick_v1"
MARKET_MOVE_FEATURE_VERSIONS = (MARKET_MOVE_FEATURE_LEGACY, MARKET_MOVE_FEATURE_SUNDAY)
MARKET_MOVE_FEATURE_VERSION_COLUMN = "market_move_feature_version"

MODEL_LOGIT_TERM = "model_logit"
FLAG_SUM_TERM = "flag_sum"
MOVE_TERM = "move_toward_home"
MOVE_AVAILABLE_TERM = "move_available"
INTERCEPT_TERM = "intercept"
HOOK_TERM = "pool_hook"
CONSENSUS_GAP_COLUMN = "consensus_gap"
CONSENSUS_BOOKS_COLUMN = "consensus_books"
CONSENSUS_POLICY = "ats_consensus_gap_v1"
COEFFICIENT_TERMS = (
    INTERCEPT_TERM,
    MODEL_LOGIT_TERM,
    FLAG_SUM_TERM,
    MOVE_TERM,
    MOVE_AVAILABLE_TERM,
)

MEMBER_FLAG_COLUMNS: dict[str, str] = {
    COACH_FADE: "flag_coach",
    DIVISION_REVENGE_TILT: "flag_division",
    PLAYER_ARRESTS_BACK_SIDE_POLICY: "flag_arrests",
    BYE_EDGE_FADE: "flag_bye",
    FORECAST_COLD_VISITOR_TILT: "flag_cold_visitor",
    PBP08_PROTECTION_MISMATCH_TILT: "flag_protection",
    INTERIM_HC_FIRST_GAME_TILT: "flag_interim_hc",
    TANK_ZONE_FADE_TILT: "flag_tank_zone",
    PRECIP_HIGH_TOTAL_TILT: "flag_precip",
}
FLAG_COLUMNS: tuple[str, ...] = tuple(MEMBER_FLAG_COLUMNS[member] for member in COMPOSITION_ORDER)
COUNTED_FLAG_COLUMNS: tuple[str, ...] = tuple(
    MEMBER_FLAG_COLUMNS[member] for member in COMPOSITION_ORDER if member not in OWNER_HELD_MEMBERS
)
MEMBER_DISCOVERY_DATES: dict[str, str] = {
    COACH_FADE: "2026-08-18",
    DIVISION_REVENGE_TILT: "2026-08-19",
    PLAYER_ARRESTS_BACK_SIDE_POLICY: "2026-08-20",
    FORECAST_COLD_VISITOR_TILT: "2026-08-20",
    PBP08_PROTECTION_MISMATCH_TILT: "2026-08-25",
    BYE_EDGE_FADE: "2026-09-02",
    TANK_ZONE_FADE_TILT: "2026-09-02",
}
FLAG_DISCOVERY_DATES: dict[str, str] = {
    MEMBER_FLAG_COLUMNS[member]: date for member, date in MEMBER_DISCOVERY_DATES.items()
}

FLAG_SUM_COLUMN = "composition_flag_sum"
MOVE_COLUMN = "market_move_toward_home"
MOVE_AVAILABLE_COLUMN = "market_move_available"
MODEL_HOME_PROBABILITY_COLUMN = "model_home_cover_probability"
MARKET_LINE_PROBABILITY_COLUMN = "market_line_home_cover_probability"
CALIBRATED_HOME_PROBABILITY_COLUMN = "calibrated_home_cover_probability"
CALIBRATED_PICK_PROBABILITY_COLUMN = "calibrated_pick_probability"
CALIBRATED_PICK_SIDE_COLUMN = "calibrated_pick_side"
CALIBRATED_STRENGTH_WORD_COLUMN = "calibrated_strength_word"

STRENGTH_WORDS = ("slight", "lean", "strong")
STRENGTH_BAND_QUANTILES = (1.0 / 3.0, 2.0 / 3.0)
STRENGTH_ROUNDING_PLACES = 3
CONFIDENCE_BAND_EDGES = (0.50, 0.52, 0.55, 0.58, 0.62, 1.0)
PICK_SIDE_FLOOR = 0.5
PROBABILITY_EPSILON = 1e-6


class PickProbabilitySourceError(RuntimeError):
    pass


@dataclass(frozen=True)
class ConfidenceBand:
    lower: float
    upper: float
    games: int
    accuracy: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "lower": self.lower,
            "upper": self.upper,
            "games": self.games,
            "accuracy": self.accuracy,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ConfidenceBand:
        accuracy = payload.get("accuracy")
        return cls(
            lower=float(payload["lower"]),
            upper=float(payload["upper"]),
            games=int(payload["games"]),
            accuracy=None if accuracy is None else float(accuracy),
        )


@dataclass(frozen=True)
class StrengthBand:
    word: str
    minimum: float
    games: int
    accuracy: float | None
    tuesday_games: int | None = None
    tuesday_accuracy: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "word": self.word,
            "minimum": self.minimum,
            "games": self.games,
            "accuracy": self.accuracy,
            "tuesday_games": self.tuesday_games,
            "tuesday_accuracy": self.tuesday_accuracy,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> StrengthBand:
        accuracy = payload.get("accuracy")
        tuesday_games = payload.get("tuesday_games")
        tuesday_accuracy = payload.get("tuesday_accuracy")
        return cls(
            word=str(payload["word"]),
            minimum=float(payload["minimum"]),
            games=int(payload["games"]),
            accuracy=None if accuracy is None else float(accuracy),
            tuesday_games=None if tuesday_games is None else int(tuesday_games),
            tuesday_accuracy=None if tuesday_accuracy is None else float(tuesday_accuracy),
        )


@dataclass(frozen=True)
class PickProbabilityModel:
    intercept: float
    model_logit: float
    flag_sum: float
    move_toward_home: float
    move_available: float
    strength_bands: tuple[StrengthBand, ...]
    confidence_bands: tuple[ConfidenceBand, ...]
    fitted_games: int
    fitted_seasons: tuple[int, ...]
    artifact: str
    policy: str = PICK_PROBABILITY_POLICY
    base_probability_policy: str | None = None
    market_move_feature_version: str = MARKET_MOVE_FEATURE_LEGACY
    counted_flag_columns: tuple[str, ...] = COUNTED_FLAG_COLUMNS
    pool_hook: float = 0.0
    hook_push_mass: tuple[tuple[float, float], ...] = ()
    consensus_gap: float | None = None
    reference: PickProbabilityModel | None = None

    def for_game(self, row: Mapping[str, Any] | pd.Series) -> PickProbabilityModel:
        if self.reference is not None and pd.isna(row.get(CONSENSUS_GAP_COLUMN)):
            return self.reference
        return self

    @property
    def has_pool_hook(self) -> bool:
        return bool(self.hook_push_mass)

    @property
    def lean_minimum(self) -> float:
        return self._minimum_for("lean")

    @property
    def strong_minimum(self) -> float:
        return self._minimum_for("strong")

    def _minimum_for(self, word: str) -> float:
        for band in self.strength_bands:
            if band.word == word:
                return band.minimum
        return PICK_SIDE_FLOOR

    def home_probability(
        self,
        model_home_probability: pd.Series,
        flag_sum: pd.Series,
        move_toward_home: pd.Series,
        move_available: pd.Series,
        pool_hook: pd.Series | None = None,
        consensus_gap: pd.Series | None = None,
    ) -> pd.Series:

        stated = pd.to_numeric(model_home_probability, errors="coerce").clip(
            PROBABILITY_EPSILON, 1.0 - PROBABILITY_EPSILON
        )
        logit = np.log(stated / (1.0 - stated))
        z = (
            self.intercept
            + self.model_logit * logit
            + self.flag_sum * pd.to_numeric(flag_sum, errors="coerce").fillna(0.0)
            + self.move_toward_home * pd.to_numeric(move_toward_home, errors="coerce").fillna(0.0)
            + self.move_available * pd.to_numeric(move_available, errors="coerce").fillna(0.0)
        )
        if pool_hook is not None:
            z = z + self.pool_hook * pd.to_numeric(pool_hook, errors="coerce").fillna(0.0)
        if self.consensus_gap is not None:
            if consensus_gap is None or not np.isfinite(consensus_gap).all():
                raise DataContractError("Consensus calibration requires a finite spread gap")
            z = z + self.consensus_gap * consensus_gap
        bounded = np.clip(z.to_numpy(dtype=float), -35.0, 35.0)
        return pd.Series(1.0 / (1.0 + np.exp(-bounded)), index=stated.index, dtype=float)

    def strength_word(self, pick_probability: float) -> str:
        shown = round(float(pick_probability), STRENGTH_ROUNDING_PLACES)
        if shown >= self.strong_minimum:
            return STRENGTH_WORDS[2]
        if shown >= self.lean_minimum:
            return STRENGTH_WORDS[1]
        return STRENGTH_WORDS[0]

    def strength_words(self, pick_probability: pd.Series) -> pd.Series:
        value = pd.to_numeric(pick_probability, errors="coerce").round(STRENGTH_ROUNDING_PLACES)
        return pd.Series(
            np.select(
                [value.ge(self.strong_minimum), value.ge(self.lean_minimum)],
                [STRENGTH_WORDS[2], STRENGTH_WORDS[1]],
                default=STRENGTH_WORDS[0],
            ),
            index=pick_probability.index,
            dtype=object,
        ).where(value.notna())

    def landing_rate(self, word: str, *, move_used: bool = True) -> float | None:
        for band in self.strength_bands:
            if band.word == word:
                return band.accuracy if move_used else band.tuesday_accuracy
        return None

    def graded_games(self, *, move_used: bool = True) -> int:
        if move_used:
            return sum(band.games for band in self.strength_bands)
        return sum(band.tuesday_games or 0 for band in self.strength_bands)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "policy": self.policy,
            "base_probability_policy": self.base_probability_policy,
            "market_move_feature_version": self.market_move_feature_version,
            "coefficients": {
                INTERCEPT_TERM: self.intercept,
                MODEL_LOGIT_TERM: self.model_logit,
                FLAG_SUM_TERM: self.flag_sum,
                MOVE_TERM: self.move_toward_home,
                MOVE_AVAILABLE_TERM: self.move_available,
                **({HOOK_TERM: self.pool_hook} if self.has_pool_hook else {}),
                **(
                    {CONSENSUS_GAP_COLUMN: self.consensus_gap}
                    if self.consensus_gap is not None
                    else {}
                ),
            },
            "hook_push_mass": [list(pair) for pair in self.hook_push_mass],
            "strength_bands": [band.to_dict() for band in self.strength_bands],
            "confidence_bands": [band.to_dict() for band in self.confidence_bands],
            "counted_flag_columns": list(self.counted_flag_columns),
            "held_members": sorted(OWNER_HELD_MEMBERS),
            "fitted_games": self.fitted_games,
            "fitted_seasons": list(self.fitted_seasons),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, artifact: str) -> PickProbabilityModel:
        if int(payload.get("schema_version", 0)) != SCHEMA_VERSION:
            raise PickProbabilitySourceError(
                f"pick probability artifact {artifact} has schema version "
                f"{payload.get('schema_version')!r}, expected {SCHEMA_VERSION}"
            )
        feature_version = payload.get("market_move_feature_version", MARKET_MOVE_FEATURE_LEGACY)
        if feature_version not in MARKET_MOVE_FEATURE_VERSIONS:
            raise PickProbabilitySourceError(
                f"pick probability artifact {artifact} has unsupported market move version"
            )
        raw = payload.get("coefficients")
        if not isinstance(raw, Mapping):
            raise PickProbabilitySourceError(
                f"pick probability artifact {artifact} has no coefficients block"
            )
        missing = [term for term in COEFFICIENT_TERMS if term not in raw]
        if missing:
            raise PickProbabilitySourceError(
                f"pick probability artifact {artifact} is missing coefficients: "
                + ", ".join(missing)
            )
        try:
            values = {term: float(raw[term]) for term in COEFFICIENT_TERMS}
        except (TypeError, ValueError) as error:
            raise PickProbabilitySourceError(
                f"pick probability artifact {artifact} has a non-numeric coefficient: {error}"
            ) from error
        if not all(np.isfinite(value) for value in values.values()):
            raise PickProbabilitySourceError(
                f"pick probability artifact {artifact} has a non-finite coefficient"
            )
        hook_raw = payload.get("hook_push_mass") or []
        hook_mass = tuple((float(pair[0]), float(pair[1])) for pair in hook_raw)
        hook_coefficient = float(raw[HOOK_TERM]) if hook_mass and HOOK_TERM in raw else 0.0
        gap = float(raw[CONSENSUS_GAP_COLUMN]) if CONSENSUS_GAP_COLUMN in raw else None
        if (payload.get("policy") == CONSENSUS_POLICY) != (gap is not None) or (
            gap is not None and not np.isfinite(gap)
        ):
            raise PickProbabilitySourceError("Inconsistent consensus coefficients")
        strength_raw = payload.get("strength_bands")
        if not isinstance(strength_raw, Sequence) or len(strength_raw) != len(STRENGTH_WORDS):
            raise PickProbabilitySourceError(
                f"pick probability artifact {artifact} must carry "
                f"{len(STRENGTH_WORDS)} strength bands"
            )
        strength = tuple(ConfidenceLoader.strength(entry) for entry in strength_raw)
        if [band.word for band in strength] != list(STRENGTH_WORDS):
            raise PickProbabilitySourceError(
                f"pick probability artifact {artifact} names unexpected strength words"
            )
        confidence_raw = payload.get("confidence_bands")
        confidence = (
            tuple(ConfidenceLoader.confidence(entry) for entry in confidence_raw)
            if isinstance(confidence_raw, Sequence)
            else ()
        )
        counted = counted_flag_columns_or_raise(
            payload.get("counted_flag_columns", list(COUNTED_FLAG_COLUMNS)), artifact=artifact
        )
        return cls(
            intercept=values[INTERCEPT_TERM],
            model_logit=values[MODEL_LOGIT_TERM],
            flag_sum=values[FLAG_SUM_TERM],
            move_toward_home=values[MOVE_TERM],
            move_available=values[MOVE_AVAILABLE_TERM],
            strength_bands=strength,
            confidence_bands=confidence,
            fitted_games=int(payload.get("fitted_games") or 0),
            fitted_seasons=tuple(int(value) for value in payload.get("fitted_seasons") or ()),
            artifact=artifact,
            policy=str(payload.get("policy") or PICK_PROBABILITY_POLICY),
            base_probability_policy=(
                str(payload["base_probability_policy"])
                if payload.get("base_probability_policy")
                else None
            ),
            market_move_feature_version=str(feature_version),
            counted_flag_columns=counted,
            pool_hook=hook_coefficient,
            hook_push_mass=hook_mass,
            consensus_gap=gap,
        )


def counted_flag_columns_or_raise(value: Any, *, artifact: str) -> tuple[str, ...]:

    if not isinstance(value, Sequence) or isinstance(value, str):
        raise PickProbabilitySourceError(
            f"pick probability artifact {artifact} counts incompatible situational terms"
        )
    columns = tuple(str(column) for column in value)
    ordered = tuple(column for column in COUNTED_FLAG_COLUMNS if column in columns)
    if columns != ordered or len(set(columns)) != len(columns):
        raise PickProbabilitySourceError(
            f"pick probability artifact {artifact} counts incompatible situational terms"
        )
    return columns


class ConfidenceLoader:
    @staticmethod
    def strength(entry: Any) -> StrengthBand:
        if not isinstance(entry, Mapping):
            raise PickProbabilitySourceError("strength band entries must be objects")
        try:
            return StrengthBand.from_dict(entry)
        except (KeyError, TypeError, ValueError) as error:
            raise PickProbabilitySourceError(f"unusable strength band: {error}") from error

    @staticmethod
    def confidence(entry: Any) -> ConfidenceBand:
        if not isinstance(entry, Mapping):
            raise PickProbabilitySourceError("confidence band entries must be objects")
        try:
            return ConfidenceBand.from_dict(entry)
        except (KeyError, TypeError, ValueError) as error:
            raise PickProbabilitySourceError(f"unusable confidence band: {error}") from error


def active_pick_probability_path(artifacts_root: Path) -> Path:
    return artifacts_root / ACTIVE_PICK_PROBABILITY_FILENAME


def active_market_move_feature_version(artifacts_root: Path) -> str:
    pointer_path = active_pick_probability_path(artifacts_root)
    if not pointer_path.is_file():
        return MARKET_MOVE_FEATURE_LEGACY
    try:
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        relative = pointer["artifact"]
        directory = (artifacts_root / relative).resolve()
        if not directory.is_relative_to(
            (artifacts_root / PICK_PROBABILITY_ARTIFACT_ROOT).resolve()
        ):
            raise ValueError("Invalid active artifact path")
        coefficients = json.loads((directory / COEFFICIENTS_FILENAME).read_text(encoding="utf-8"))
        metadata = json.loads((directory / METADATA_FILENAME).read_text(encoding="utf-8"))
        versions = (
            pointer.get("market_move_feature_version", MARKET_MOVE_FEATURE_LEGACY),
            coefficients.get("market_move_feature_version", MARKET_MOVE_FEATURE_LEGACY),
            metadata.get("market_move_feature_version", MARKET_MOVE_FEATURE_LEGACY),
        )
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        raise PickProbabilitySourceError(
            f"Active pick probability market move version is unreadable: {error}"
        ) from error
    if len(set(versions)) != 1 or versions[0] not in MARKET_MOVE_FEATURE_VERSIONS:
        raise PickProbabilitySourceError("Active pick probability market move versions disagree")
    return str(versions[0])


def load_pick_probability_model(artifacts_root: Path) -> PickProbabilityModel:

    pointer_path = active_pick_probability_path(artifacts_root)
    if not pointer_path.is_file():
        raise PickProbabilitySourceError(
            f"no active pick probability artifact at {pointer_path}; run "
            "`nfl-ats fit-pick-probability` before serving a per-game chance"
        )
    try:
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PickProbabilitySourceError(
            f"active pick probability pointer {pointer_path} is unreadable: {error}"
        ) from error
    if not isinstance(pointer, Mapping):
        raise PickProbabilitySourceError(
            f"active pick probability pointer {pointer_path} is not an object"
        )
    relative = str(pointer.get("artifact") or "")
    if not relative:
        raise PickProbabilitySourceError(
            f"active pick probability pointer {pointer_path} names no artifact"
        )
    directory = (artifacts_root / relative).resolve()
    if not directory.is_relative_to((artifacts_root / PICK_PROBABILITY_ARTIFACT_ROOT).resolve()):
        raise PickProbabilitySourceError(
            f"active pick probability pointer {pointer_path} names an invalid artifact path"
        )
    coefficients_path = directory / COEFFICIENTS_FILENAME
    if not coefficients_path.is_file():
        raise PickProbabilitySourceError(
            f"active pick probability artifact {relative} has no {COEFFICIENTS_FILENAME}"
        )
    try:
        payload = json.loads(coefficients_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PickProbabilitySourceError(
            f"pick probability artifact {relative} is unreadable: {error}"
        ) from error
    if not isinstance(payload, Mapping):
        raise PickProbabilitySourceError(f"pick probability artifact {relative} is not an object")
    versions = (
        pointer.get("market_move_feature_version", MARKET_MOVE_FEATURE_LEGACY),
        payload.get("market_move_feature_version", MARKET_MOVE_FEATURE_LEGACY),
    )
    if any(version not in MARKET_MOVE_FEATURE_VERSIONS for version in versions):
        raise PickProbabilitySourceError(
            f"pick probability artifact {relative} names an unsupported market move version"
        )
    if versions[0] != versions[1]:
        raise PickProbabilitySourceError(
            f"pick probability artifact {relative} has inconsistent market move versions"
        )
    if (
        payload.get("policy") != PICK_PROBABILITY_POLICY
        or type(payload.get("schema_version")) is not int
        or payload.get("schema_version") != SCHEMA_VERSION
    ):
        raise PickProbabilitySourceError(
            f"pick probability artifact {relative} names an unsupported policy or schema"
        )
    coefficients = payload.get("coefficients")
    allowed_terms = (
        (frozenset(COEFFICIENT_TERMS), frozenset((*COEFFICIENT_TERMS, HOOK_TERM)))
        if payload.get("hook_push_mass")
        else (frozenset(COEFFICIENT_TERMS),)
    )
    if not isinstance(coefficients, Mapping) or set(coefficients) not in allowed_terms:
        raise PickProbabilitySourceError(
            f"pick probability artifact {relative} names unexpected coefficient terms"
        )
    try:
        active = load_active_ats_model(artifacts_root)
    except (OSError, ValueError, AttributeError) as error:
        raise PickProbabilitySourceError(f"active ATS model is unreadable: {error}") from error
    if active is not None:
        model_id = active.get("model_id")
        if not isinstance(model_id, str) or not model_id:
            raise PickProbabilitySourceError("active ATS model has no model id")
        try:
            metadata = json.loads((directory / METADATA_FILENAME).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise PickProbabilitySourceError(
                f"pick probability artifact {relative} has unreadable metadata: {error}"
            ) from error
        if not isinstance(metadata, Mapping):
            raise PickProbabilitySourceError(
                f"pick probability artifact {relative} metadata is not an object"
            )
        if metadata.get("market_move_feature_version", MARKET_MOVE_FEATURE_LEGACY) != versions[0]:
            raise PickProbabilitySourceError(
                f"pick probability artifact {relative} metadata has an "
                "incompatible market move version"
            )
        expected = {
            "schema_version": SCHEMA_VERSION,
            "policy": PICK_PROBABILITY_POLICY,
            "base_probability_policy": BASE_PROBABILITY_POLICY,
            "active_model_id": model_id,
        }
        for source_name, source in (("pointer", pointer), ("metadata", metadata)):
            for key, value in expected.items():
                if source.get(key) != value or type(source.get(key)) is not type(value):
                    raise PickProbabilitySourceError(
                        f"pick probability {source_name} {relative} has incompatible {key}: "
                        f"{source.get(key)!r}, expected {value!r}"
                    )
        if metadata.get("opener_evaluation_model_id") != model_id:
            raise PickProbabilitySourceError(
                f"pick probability artifact {relative} opener evaluation names another model"
            )
        expected_features = [MODEL_LOGIT_TERM, FLAG_SUM_COLUMN, MOVE_COLUMN, MOVE_AVAILABLE_COLUMN]
        if metadata.get("features") != expected_features:
            raise PickProbabilitySourceError(
                f"pick probability artifact {relative} names unexpected features"
            )
        if payload.get("base_probability_policy") != BASE_PROBABILITY_POLICY:
            raise PickProbabilitySourceError(
                f"pick probability artifact {relative} uses an incompatible base probability"
            )
        counted = [
            list(
                counted_flag_columns_or_raise(source.get("counted_flag_columns"), artifact=relative)
            )
            for source in (metadata, payload)
        ]
        if counted[0] != counted[1]:
            raise PickProbabilitySourceError(
                f"pick probability artifact {relative} counts incompatible situational terms"
            )
        if payload.get("held_members") != sorted(OWNER_HELD_MEMBERS):
            raise PickProbabilitySourceError(
                f"pick probability artifact {relative} has incompatible held members"
            )
    try:
        return PickProbabilityModel.from_dict(payload, artifact=relative)
    except (TypeError, ValueError, OverflowError) as error:
        raise PickProbabilitySourceError(
            f"pick probability artifact {relative} is malformed: {error}"
        ) from error


def load_pick_probability_model_or_none(artifacts_root: Path) -> PickProbabilityModel | None:

    if (
        not active_pick_probability_path(artifacts_root).is_file()
        and not (artifacts_root / ACTIVE_ATS_MODEL_FILENAME).exists()
    ):
        return None
    return load_pick_probability_model(artifacts_root)


def _empty_flags(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = pd.DataFrame({"game_id": predictions["game_id"].astype(str)})
    for column in FLAG_COLUMNS:
        frame[column] = 0
    frame[FLAG_SUM_COLUMN] = 0.0
    return frame.reset_index(drop=True)


def signed_composition_flags(
    predictions: pd.DataFrame,
    schedules: pd.DataFrame,
    *,
    incidents: pd.DataFrame | None = None,
    forecasts_tuesday_noon: pd.DataFrame | None = None,
    protection_back_side: pd.DataFrame | None = None,
) -> pd.DataFrame:

    required = {"game_id", "season", "week", "gameday", "home_team", "away_team"}
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise DataContractError(
            f"Predictions are missing composition-flag columns: {', '.join(missing)}"
        )
    frame = predictions.reset_index(drop=True).copy()
    frame["game_id"] = frame["game_id"].astype(str)
    flags = pd.DataFrame({"game_id": frame["game_id"]})
    week = pd.to_numeric(frame["week"], errors="coerce").fillna(0).astype(int)

    coach = year_one_by_game(schedules)
    merged = frame.merge(coach, on=["game_id", "season"], how="left")
    year_one_home = merged["year_one_home"].fillna(False).to_numpy()
    year_one_away = merged["year_one_away"].fillna(False).to_numpy()
    eligible_coach = week.le(COACH_WEEK_MAX).to_numpy()
    flags["flag_coach"] = np.where(
        eligible_coach & year_one_away & ~year_one_home,
        1,
        np.where(eligible_coach & year_one_home & ~year_one_away, -1, 0),
    )

    revenge = division_revenge_side_by_game(schedules)
    merged = frame.merge(revenge, on=["game_id", "season"], how="left")
    revenge_home = merged["revenge_home"].fillna(False).to_numpy()
    revenge_away = merged["revenge_away"].fillna(False).to_numpy()
    flags["flag_division"] = np.where(
        revenge_home & ~revenge_away, 1, np.where(revenge_away & ~revenge_home, -1, 0)
    )

    if incidents is None or incidents.empty:
        flags["flag_arrests"] = 0
    else:
        home_flags, away_flags = _broad_side_flags(
            frame[["game_id", "gameday", "home_team", "away_team"]].copy(), incidents
        )
        home_side = home_flags.to_numpy()
        away_side = away_flags.to_numpy()
        flags["flag_arrests"] = np.where(
            home_side & ~away_side, 1, np.where(away_side & ~home_side, -1, 0)
        )

    bye = bye_edge_flag_by_game(schedules)
    merged = frame.merge(bye, on=["game_id", "season"], how="left")
    home_off_bye = merged["home_off_bye"].fillna(False).to_numpy()
    away_off_bye = merged["away_off_bye"].fillna(False).to_numpy()
    flags["flag_bye"] = np.where(
        away_off_bye & ~home_off_bye, 1, np.where(home_off_bye & ~away_off_bye, -1, 0)
    )

    if forecasts_tuesday_noon is None or forecasts_tuesday_noon.empty:
        flags["flag_cold_visitor"] = 0
    else:
        cold = forecast_cold_visitor_flag_by_game(schedules, forecasts_tuesday_noon)
        merged = frame.merge(
            cold[["game_id", "forecast_cold_visitor_flag"]], on="game_id", how="left"
        )
        flags["flag_cold_visitor"] = (
            merged["forecast_cold_visitor_flag"].fillna(False).astype(int).to_numpy()
        )

    if protection_back_side is None or protection_back_side.empty:
        flags["flag_protection"] = 0
    else:
        table = protection_back_side[["game_id", "back_side"]].copy()
        table["game_id"] = table["game_id"].astype(str)
        merged = frame.merge(table.drop_duplicates("game_id"), on="game_id", how="left")
        back_side = merged["back_side"].fillna("").astype(str).to_numpy()
        flags["flag_protection"] = np.where(
            back_side == "HOME", 1, np.where(back_side == "AWAY", -1, 0)
        )

    tank = tank_zone_flag_by_game(schedules)
    merged = frame.merge(tank, on=["game_id", "season"], how="left")
    tank_home = merged["tank_zone_home"].fillna(False).to_numpy()
    tank_away = merged["tank_zone_away"].fillna(False).to_numpy()
    eligible_tank = week.between(TANK_ZONE_WEEK_MIN, TANK_ZONE_WEEK_MAX).to_numpy()
    flags["flag_tank_zone"] = np.where(
        eligible_tank & tank_away & ~tank_home,
        1,
        np.where(eligible_tank & tank_home & ~tank_away, -1, 0),
    )

    flags["flag_interim_hc"] = 0
    flags["flag_precip"] = 0
    flags[FLAG_SUM_COLUMN] = (
        flags[list(COUNTED_FLAG_COLUMNS)].astype(float).sum(axis=1).astype(float)
    )
    return flags.reset_index(drop=True)


def signed_composition_flags_fail_open(
    predictions: pd.DataFrame,
    schedules: pd.DataFrame,
    *,
    incidents: pd.DataFrame | None = None,
    forecasts_tuesday_noon: pd.DataFrame | None = None,
    protection_back_side: pd.DataFrame | None = None,
) -> pd.DataFrame:

    try:
        return signed_composition_flags(
            predictions,
            schedules,
            incidents=incidents,
            forecasts_tuesday_noon=forecasts_tuesday_noon,
            protection_back_side=protection_back_side,
        )
    except (KeyError, OSError, ValueError, DataContractError):
        return _empty_flags(predictions)


def _empty_move(predictions: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": predictions["game_id"].astype(str),
            MOVE_COLUMN: 0.0,
            MOVE_AVAILABLE_COLUMN: 0.0,
            MARKET_MOVE_FEATURE_VERSION_COLUMN: MARKET_MOVE_FEATURE_LEGACY,
        }
    ).reset_index(drop=True)


def market_move_toward_home(
    predictions: pd.DataFrame,
    data_root: Path | None,
    *,
    now: datetime | None = None,
    feature_version: str = MARKET_MOVE_FEATURE_LEGACY,
    strict: bool = False,
) -> pd.DataFrame:

    if feature_version not in MARKET_MOVE_FEATURE_VERSIONS:
        raise DataContractError("Unsupported market move feature version")
    empty = _empty_move(predictions)
    empty[MARKET_MOVE_FEATURE_VERSION_COLUMN] = feature_version
    if data_root is None or "kickoff" not in predictions.columns:
        return empty
    try:
        from nfl_ats.clv import LIVE_CAPTURE_KIND, load_decision_quotes
        from nfl_ats.sharp_book_movement_features import sharp_book_movement_features

        quotes = load_decision_quotes(data_root / "market" / "raw", capture_kind=LIVE_CAPTURE_KIND)
        if quotes.empty:
            if strict:
                raise DataContractError("The live spread archive has no usable quotes")
            return empty
        kickoff = pd.to_datetime(predictions["kickoff"], utc=True, errors="coerce")
        if kickoff.isna().all():
            return empty
        anchor = kickoff.min()
        games = pd.DataFrame(
            {
                "game_id": predictions["game_id"].astype(str),
                "commence_time_utc": kickoff,
                "week_first_commence_utc": anchor,
            }
        ).dropna(subset=["commence_time_utc"])
        if now is not None:
            games["cutoff_utc"] = pd.Timestamp(now).tz_convert("UTC")
        exposure = sharp_book_movement_features(
            quotes,
            games.drop_duplicates("game_id"),
            include_sunday=feature_version == MARKET_MOVE_FEATURE_SUNDAY,
        )
    except (ImportError, KeyError, OSError, ValueError, DataContractError):
        if strict:
            raise
        return empty
    move = pd.to_numeric(exposure["leader_median_net_move"], errors="coerce").fillna(0.0)
    available = pd.to_numeric(exposure["leader_books"], errors="coerce").fillna(0.0).gt(0)
    table = pd.DataFrame(
        {
            "game_id": exposure["game_id"].astype(str),
            MOVE_COLUMN: move.where(available, 0.0),
            MOVE_AVAILABLE_COLUMN: available.astype(float),
        }
    )
    merged = (
        _empty_move(predictions)
        .drop(columns=[MOVE_COLUMN, MOVE_AVAILABLE_COLUMN])
        .merge(table, on="game_id", how="left")
    )
    merged[MOVE_COLUMN] = merged[MOVE_COLUMN].fillna(0.0)
    merged[MOVE_AVAILABLE_COLUMN] = merged[MOVE_AVAILABLE_COLUMN].fillna(0.0)
    merged[MARKET_MOVE_FEATURE_VERSION_COLUMN] = feature_version
    return merged


def calibrated_pick_probability(
    predictions: pd.DataFrame,
    model: PickProbabilityModel,
    *,
    flags: pd.DataFrame | None = None,
    move: pd.DataFrame | None = None,
    hook: pd.DataFrame | None = None,
) -> pd.DataFrame:

    required = {"game_id", "home_team", "away_team", "home_cover_probability"}
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise DataContractError(
            f"Predictions are missing pick-probability columns: {', '.join(missing)}"
        )
    frame = predictions.reset_index(drop=True).copy()
    frame["game_id"] = frame["game_id"].astype(str)
    if model.base_probability_policy == BASE_PROBABILITY_POLICY:
        if (
            "base_probability_policy" not in frame
            or not frame["base_probability_policy"].eq(BASE_PROBABILITY_POLICY).all()
        ):
            raise DataContractError("Calibration requires the fitted discrete probability source")
        mass_columns = (
            "home_cover_probability_excluding_push",
            "push_probability",
            "home_loss_probability",
        )
        if not set(mass_columns).issubset(frame.columns):
            raise DataContractError(
                "Calibrated serving requires discrete cover, push and loss mass"
            )
        mass = frame[list(mass_columns)].apply(pd.to_numeric, errors="coerce")
        if (
            not np.isfinite(mass.to_numpy()).all()
            or (mass < 0).any().any()
            or not np.allclose(mass.sum(axis=1), 1.0)
        ):
            raise DataContractError("Calibrated serving received invalid discrete margin mass")
        if mass.iloc[:, 0].le(0.0).any() or mass.iloc[:, 2].le(0.0).any():
            raise DataContractError("Calibrated serving requires cover and loss margin support")
        non_push = mass.iloc[:, 0] + mass.iloc[:, 2]
        conditional = mass.iloc[:, 0].div(non_push).fillna(0.5)
        if not np.allclose(
            conditional, pd.to_numeric(frame["home_cover_probability"], errors="coerce")
        ):
            raise DataContractError(
                "Calibration input differs from the discrete non-push probability"
            )
    resolved_flags = _empty_flags(frame) if flags is None else flags.reset_index(drop=True).copy()
    resolved_flags["game_id"] = resolved_flags["game_id"].astype(str)
    if set(model.counted_flag_columns).issubset(resolved_flags.columns):
        resolved_flags[FLAG_SUM_COLUMN] = (
            resolved_flags[list(model.counted_flag_columns)]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0.0)
            .sum(axis=1)
            .astype(float)
        )
    resolved_move = _empty_move(frame) if move is None else move.reset_index(drop=True).copy()
    resolved_move["game_id"] = resolved_move["game_id"].astype(str)
    if model.market_move_feature_version == MARKET_MOVE_FEATURE_SUNDAY and (
        MARKET_MOVE_FEATURE_VERSION_COLUMN not in resolved_move
        or not resolved_move[MARKET_MOVE_FEATURE_VERSION_COLUMN]
        .eq(MARKET_MOVE_FEATURE_SUNDAY)
        .all()
    ):
        raise DataContractError("Sunday-trained probability requires Sunday market movement")

    joined = frame[["game_id", "home_team", "away_team", "home_cover_probability"]].merge(
        resolved_flags[["game_id", FLAG_SUM_COLUMN]], on="game_id", how="left"
    )
    move_columns = ["game_id", MOVE_COLUMN, MOVE_AVAILABLE_COLUMN]
    if model.consensus_gap is not None:
        move_columns.extend([CONSENSUS_GAP_COLUMN, CONSENSUS_BOOKS_COLUMN])
    joined = joined.merge(resolved_move[move_columns], on="game_id", how="left")
    if len(joined) != len(frame):
        raise DataContractError("Pick-probability inputs dropped or duplicated games")
    joined[FLAG_SUM_COLUMN] = joined[FLAG_SUM_COLUMN].fillna(0.0)
    joined[MOVE_COLUMN] = joined[MOVE_COLUMN].fillna(0.0)
    joined[MOVE_AVAILABLE_COLUMN] = joined[MOVE_AVAILABLE_COLUMN].fillna(0.0)

    model_home = pd.to_numeric(joined["home_cover_probability"], errors="coerce")
    joined[HOOK_COLUMN] = 0.0
    base_home = model_home
    if model.has_pool_hook and hook is not None:
        resolved_hook = hook.reset_index(drop=True).copy()
        resolved_hook["game_id"] = resolved_hook["game_id"].astype(str)
        applied = (
            joined[["game_id"]]
            .merge(resolved_hook[["game_id", HOOK_COLUMN]], on="game_id", how="left")
            .fillna(0.0)
        )
        joined[HOOK_COLUMN] = applied[HOOK_COLUMN].to_numpy(dtype=float)
    inputs = (
        base_home,
        joined[FLAG_SUM_COLUMN],
        joined[MOVE_COLUMN],
        joined[MOVE_AVAILABLE_COLUMN],
        joined[HOOK_COLUMN] if model.has_pool_hook else None,
    )
    gap = joined.get(CONSENSUS_GAP_COLUMN)
    home_probability = model.home_probability(
        *inputs, consensus_gap=gap.fillna(0.0) if gap is not None else None
    )
    if gap is not None and gap.isna().any():
        if model.reference is None:
            raise DataContractError("Missing market coverage without a reference calibration")
        home_probability = home_probability.where(
            gap.notna(), model.reference.home_probability(*inputs)
        )
    pick_home = home_probability.ge(0.5)
    pick_probability = home_probability.where(pick_home, 1.0 - home_probability)
    result = pd.DataFrame(
        {
            "game_id": joined["game_id"],
            MODEL_HOME_PROBABILITY_COLUMN: model_home,
            FLAG_SUM_COLUMN: joined[FLAG_SUM_COLUMN],
            MOVE_COLUMN: joined[MOVE_COLUMN],
            MOVE_AVAILABLE_COLUMN: joined[MOVE_AVAILABLE_COLUMN],
            HOOK_COLUMN: joined[HOOK_COLUMN],
            MARKET_LINE_PROBABILITY_COLUMN: base_home.to_numpy(dtype=float),
            CALIBRATED_HOME_PROBABILITY_COLUMN: home_probability,
            CALIBRATED_PICK_PROBABILITY_COLUMN: pick_probability.clip(lower=PICK_SIDE_FLOOR),
            CALIBRATED_PICK_SIDE_COLUMN: np.where(pick_home, "HOME", "AWAY"),
        }
    )
    result[CALIBRATED_STRENGTH_WORD_COLUMN] = model.strength_words(
        result[CALIBRATED_PICK_PROBABILITY_COLUMN]
    )
    if gap is not None:
        result[CONSENSUS_GAP_COLUMN] = gap
        result[CONSENSUS_BOOKS_COLUMN] = joined[CONSENSUS_BOOKS_COLUMN]
        if model.reference is not None:
            result.loc[gap.isna(), CALIBRATED_STRENGTH_WORD_COLUMN] = (
                model.reference.strength_words(
                    result.loc[gap.isna(), CALIBRATED_PICK_PROBABILITY_COLUMN]
                )
            )
    result["pick_team"] = np.where(pick_home, joined["home_team"], joined["away_team"])
    return result


def attach_pick_probability(
    predictions: pd.DataFrame,
    model: PickProbabilityModel | None,
    *,
    flags: pd.DataFrame | None = None,
    move: pd.DataFrame | None = None,
    hook: pd.DataFrame | None = None,
) -> pd.DataFrame:

    if model is None:
        return predictions
    from nfl_ats.displayed_confidence import (
        DISPLAYED_PICK_PROBABILITY_COLUMN,
        DISPLAYED_STRENGTH_WORD_COLUMN,
    )

    served = calibrated_pick_probability(predictions, model, flags=flags, move=move, hook=hook)
    frame = predictions.reset_index(drop=True).copy()
    frame["game_id"] = frame["game_id"].astype(str)
    lookup = served.set_index("game_id")
    if model.consensus_gap is not None:
        for name in (CONSENSUS_GAP_COLUMN, CONSENSUS_BOOKS_COLUMN):
            frame[name] = frame["game_id"].map(lookup[name])
    frame[MODEL_HOME_PROBABILITY_COLUMN] = (
        frame["game_id"].map(lookup[MODEL_HOME_PROBABILITY_COLUMN]).astype(float)
    )
    for column in (
        FLAG_SUM_COLUMN,
        MOVE_COLUMN,
        MOVE_AVAILABLE_COLUMN,
        HOOK_COLUMN,
        MARKET_LINE_PROBABILITY_COLUMN,
        CALIBRATED_HOME_PROBABILITY_COLUMN,
        CALIBRATED_PICK_PROBABILITY_COLUMN,
    ):
        frame[column] = frame["game_id"].map(lookup[column]).astype(float)
    frame[CALIBRATED_PICK_SIDE_COLUMN] = frame["game_id"].map(lookup[CALIBRATED_PICK_SIDE_COLUMN])
    frame[CALIBRATED_STRENGTH_WORD_COLUMN] = frame["game_id"].map(
        lookup[CALIBRATED_STRENGTH_WORD_COLUMN]
    )
    if model.base_probability_policy == BASE_PROBABILITY_POLICY:
        for column in (
            "home_cover_probability_excluding_push",
            "push_probability",
            "home_loss_probability",
        ):
            frame[f"uncalibrated_{column}"] = frame[column]
        available = 1.0 - pd.to_numeric(frame["push_probability"], errors="raise")
        frame["home_cover_probability_excluding_push"] = (
            frame[CALIBRATED_HOME_PROBABILITY_COLUMN] * available
        )
        frame["home_loss_probability"] = (
            1.0 - frame[CALIBRATED_HOME_PROBABILITY_COLUMN]
        ) * available
    frame["home_cover_probability"] = frame[CALIBRATED_HOME_PROBABILITY_COLUMN]
    for column, served_values in (
        ("pick_probability", frame[CALIBRATED_PICK_PROBABILITY_COLUMN]),
        ("confidence", frame[CALIBRATED_PICK_PROBABILITY_COLUMN] - 0.5),
    ):
        if column in frame:
            frame[f"uncalibrated_{column}"] = frame[column]
            frame[column] = served_values
    frame[DISPLAYED_PICK_PROBABILITY_COLUMN] = frame[CALIBRATED_PICK_PROBABILITY_COLUMN]
    frame[DISPLAYED_STRENGTH_WORD_COLUMN] = frame[CALIBRATED_STRENGTH_WORD_COLUMN]
    return frame


def calibrated_discrete_sweep(sweep: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    if sweep.empty:
        return sweep
    columns = ("home_cover_probability_excluding_push", "push_probability", "home_loss_probability")
    required = {
        "game_id",
        "base_probability_policy",
        CALIBRATED_HOME_PROBABILITY_COLUMN,
        *(f"uncalibrated_{column}" for column in columns),
    }
    sweep_required = {"game_id", "line_offset", "base_probability_policy", *columns}
    if not required.issubset(predictions.columns) or not sweep_required.issubset(sweep.columns):
        raise DataContractError("Calibrated line sweep requires the served discrete mass")
    if not all(
        frame["base_probability_policy"].eq(BASE_PROBABILITY_POLICY).all()
        for frame in (predictions, sweep)
    ):
        raise DataContractError("Calibrated line sweep has an incompatible probability source")
    anchors = predictions.assign(game_id=predictions["game_id"].astype(str)).set_index("game_id")
    if not anchors.index.is_unique:
        raise DataContractError("Calibrated line sweep requires one anchor per game")
    result = sweep.copy()
    mass = result[list(columns)].to_numpy(dtype=float)
    if not np.isfinite(mass).all() or (mass < 0.0).any() or not np.allclose(mass.sum(axis=1), 1.0):
        raise DataContractError("Calibrated line sweep received invalid discrete mass")
    for identifier, positions in result.groupby("game_id").groups.items():
        game_id = str(identifier)
        if game_id not in anchors.index:
            raise DataContractError(f"No calibrated margin anchor for {game_id}")
        anchor = cast("pd.Series[Any]", anchors.loc[game_id])
        cover = float(anchor[f"uncalibrated_{columns[0]}"])
        push = float(anchor[f"uncalibrated_{columns[1]}"])
        loss = float(anchor[f"uncalibrated_{columns[2]}"])
        probability = float(anchor[CALIBRATED_HOME_PROBABILITY_COLUMN])
        anchor_mass = np.array([cover, push, loss])
        zero = result.loc[positions].loc[
            np.isclose(result.loc[positions, "line_offset"].to_numpy(dtype=float), 0.0)
        ]
        if (
            not np.isfinite(anchor_mass).all()
            or (anchor_mass < 0.0).any()
            or not np.isclose(anchor_mass.sum(), 1.0)
            or not np.isfinite(probability)
            or not 0.0 <= probability <= 1.0
            or len(zero) != 1
            or not np.allclose(zero[list(columns)].to_numpy(dtype=float)[0], anchor_mass)
        ):
            raise DataContractError(
                f"Discrete line sweep differs from its served anchor for {game_id}"
            )
        if cover <= 0.0 or loss <= 0.0:
            raise DataContractError(f"Discrete margin support cannot be reweighted for {game_id}")
        home_weight = probability * (1.0 - push) / cover
        away_weight = (1.0 - probability) * (1.0 - push) / loss

        old_cover = result.loc[positions, columns[0]].to_numpy(dtype=float)
        old_push = result.loc[positions, columns[1]].to_numpy(dtype=float)
        tails = np.column_stack([old_cover, old_cover + old_push])
        home_mass = np.minimum(tails, cover)
        push_mass = np.clip(tails - cover, 0.0, push)
        away_mass = np.maximum(tails - cover - push, 0.0)
        reweighted = home_mass * home_weight + push_mass + away_mass * away_weight
        new_cover, new_upper = reweighted[:, 0], reweighted[:, 1]
        new_push = np.clip(new_upper - new_cover, 0.0, 1.0)
        new_loss = np.clip(1.0 - new_upper, 0.0, 1.0)
        result.loc[positions, columns[0]] = new_cover
        result.loc[positions, columns[1]] = new_push
        result.loc[positions, columns[2]] = new_loss
        non_push = new_cover + new_loss
        if (non_push <= 0.0).any():
            raise DataContractError(f"Discrete line sweep has only push mass for {game_id}")
        result.loc[positions, "home_cover_probability"] = new_cover / non_push
    sweep_probability = result["home_cover_probability"].to_numpy(dtype=float)
    picked_probability = np.maximum(sweep_probability, 1.0 - sweep_probability)
    if "pick_probability" in result:
        result["pick_probability"] = picked_probability
    if "confidence" in result:
        result["confidence"] = picked_probability - 0.5
    return result


FLAG_READER_NAMES: dict[str, str] = {
    "flag_coach": "year-one coach fade",
    "flag_division": "division-revenge tilt",
    "flag_arrests": "player-arrest rule",
    "flag_bye": "bye-week rest-edge fade",
    "flag_cold_visitor": "cold-visitor weather tilt",
    "flag_protection": "protection-mismatch tilt",
    "flag_tank_zone": "tank-zone fade",
}


def rule_gate_sentence(artifacts_root: Path) -> str:

    try:
        pointer = json.loads(
            active_pick_probability_path(artifacts_root).read_text(encoding="utf-8")
        )
        directory = (artifacts_root / str(pointer["artifact"])).resolve()
        metadata = json.loads((directory / METADATA_FILENAME).read_text(encoding="utf-8"))
        records = metadata["post_discovery_flag_records"]
        counted = set(metadata["counted_flag_columns"])
    except (OSError, KeyError, TypeError, ValueError):
        return ""
    if not isinstance(records, Mapping):
        return ""

    def named(column: str) -> str:
        return f"{FLAG_READER_NAMES.get(column, column)} ({records[column]})"

    fired = [column for column in COUNTED_FLAG_COLUMNS if str(records.get(column, "0-0")) != "0-0"]
    playing = [named(column) for column in fired if column in counted]
    resting = [named(column) for column in fired if column not in counted]
    waiting = [
        FLAG_READER_NAMES.get(column, column)
        for column in COUNTED_FLAG_COLUMNS
        if column in records and column not in fired
    ]
    parts = [
        "A situational rule counts toward a pick only after it has won more than it lost "
        "on games played since it was found."
    ]
    if playing:
        parts.append("Counting now: " + ", ".join(playing) + ".")
    if resting:
        parts.append("Sitting out: " + ", ".join(resting) + ".")
    if waiting:
        parts.append("Not yet tested on a new game: " + ", ".join(waiting) + ".")
    return " ".join(parts)


def landing_rate_sentence(model: PickProbabilityModel | None, *, move_used: bool = True) -> str:

    if model is None:
        return ""
    if model.consensus_gap is not None:
        return (
            "Cover chances exclude ties. When enough lines are available, we compare the "
            "middle spread across sportsbooks with the pool spread and account for line "
            "moves already reflected in the pick."
        )
    graded = model.graded_games(move_used=move_used)
    strong = model.landing_rate("strong", move_used=move_used)
    slight = model.landing_rate("slight", move_used=move_used)
    if not graded or strong is None or slight is None:
        return (
            "Cover chance is a fitted estimate, excluding games that tie the spread. "
            "A higher estimate does not establish that one game is substantially safer."
        )
    tuesday_strong = model.landing_rate("strong", move_used=False) if move_used else None
    tuesday_slight = model.landing_rate("slight", move_used=False) if move_used else None
    if tuesday_strong is not None and tuesday_slight is not None:
        return (
            "Cover chance is a fitted estimate, excluding ties. "
            f"Across {graded:,} past games with each season held out of fitting, strong "
            f"estimates won {tuesday_strong:.0%} using only Tuesday's information and "
            f"{strong:.0%} once later line moves were known; slight estimates won "
            f"{tuesday_slight:.0%} and {slight:.0%}. These broad groups do not establish a "
            "large advantage for the single highest estimate."
        )
    basis = "" if move_used else " using only Tuesday's information"
    return (
        "Cover chance is a fitted estimate, excluding ties. "
        f"Across {graded:,} past games with each season held out of fitting{basis}, strong "
        f"estimates won {strong:.0%} and slight estimates won {slight:.0%}. These broad groups "
        "do not establish a large advantage for the single highest estimate."
    )


__all__ = [
    "ACTIVE_PICK_PROBABILITY_FILENAME",
    "BASE_PROBABILITY_POLICY",
    "CALIBRATED_HOME_PROBABILITY_COLUMN",
    "CALIBRATED_PICK_PROBABILITY_COLUMN",
    "CALIBRATED_PICK_SIDE_COLUMN",
    "CALIBRATED_STRENGTH_WORD_COLUMN",
    "COEFFICIENTS_FILENAME",
    "COEFFICIENT_TERMS",
    "CONFIDENCE_BAND_EDGES",
    "COUNTED_FLAG_COLUMNS",
    "FLAG_COLUMNS",
    "FLAG_SUM_COLUMN",
    "METADATA_FILENAME",
    "MODEL_HOME_PROBABILITY_COLUMN",
    "MOVE_AVAILABLE_COLUMN",
    "MOVE_COLUMN",
    "PICK_PROBABILITY_ARTIFACT_ROOT",
    "PICK_PROBABILITY_POLICY",
    "PICK_SIDE_FLOOR",
    "SCHEMA_VERSION",
    "STRENGTH_BAND_QUANTILES",
    "STRENGTH_WORDS",
    "ConfidenceBand",
    "PickProbabilityModel",
    "PickProbabilitySourceError",
    "StrengthBand",
    "active_pick_probability_path",
    "attach_pick_probability",
    "calibrated_discrete_sweep",
    "calibrated_pick_probability",
    "landing_rate_sentence",
    "load_pick_probability_model",
    "load_pick_probability_model_or_none",
    "market_move_toward_home",
    "rule_gate_sentence",
    "signed_composition_flags",
    "signed_composition_flags_fail_open",
]
