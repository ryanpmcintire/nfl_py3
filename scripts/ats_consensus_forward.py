from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from ats_consensus_gap import (
    ARMS,
    BASE,
    CONFIDENCE_EDGES,
    EASTERN,
    HASHES,
    KICKOFF_HASH,
    PROTOCOL,
    SUNDAY_CUTOFF,
    build,
    paired,
    summary,
)
from independent_combination_replay import fit_matrix, predict_matrix, reliability
from scipy.special import expit, logit

from nfl_ats.active_model import load_active_ats_model
from nfl_ats.clv import current_played_card_view
from nfl_ats.independent_validation import RECIPE_KEYS, _digest, _sources
from nfl_ats.io import atomic_json, file_lock
from nfl_ats.market_data import NFL_TEAM_NAMES
from nfl_ats.pick_probability import (
    BASE_PROBABILITY_POLICY,
    CALIBRATED_HOME_PROBABILITY_COLUMN,
    FLAG_SUM_COLUMN,
    MODEL_HOME_PROBABILITY_COLUMN,
    MOVE_AVAILABLE_COLUMN,
    MOVE_COLUMN,
    PickProbabilityModel,
    load_pick_probability_model,
)
from nfl_ats.pick_probability_fit import FIT_RIDGE
from nfl_ats.pick_refresh import sunday_pick_lock
from nfl_ats.pool_hook import HOOK_COLUMN
from nfl_ats.provenance import sha256_file
from nfl_ats.sharp_book_movement_features import LEADER_BOOKS, LEADERSHIP_WEIGHTS
from nfl_ats.splash_lines import load_splash_capture, splash_decision_lines
from nfl_ats.tiebreaker import newest_schedules_path

STUDY = "ats_consensus_forward_2026"
SEASON = 2026
WEEKS = (14, 15, 16, 17, 18)
DATA = Path("data")
ARTIFACTS = Path("artifacts")
OUT = ARTIFACTS / "prospective" / STUDY
PIN = Path("registry/studies") / f"{STUDY}.json"
ENROLLMENT = OUT / "enrollment.json"
CAPTURES = OUT / "captures"
IDENTITY = ["game_id", "season", "week", "home_team", "away_team"]
INPUTS = [
    MODEL_HOME_PROBABILITY_COLUMN,
    FLAG_SUM_COLUMN,
    MOVE_COLUMN,
    MOVE_AVAILABLE_COLUMN,
    HOOK_COLUMN,
]
NAMES = {
    "composition_flag_sum": "flag_sum",
    "market_move_toward_home": "move_toward_home",
    "market_move_available": "move_available",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_once(path, payload):
    tmp = path.with_name(f".{uuid4().hex}.tmp")
    try:
        atomic_json(payload, tmp)
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def sources():
    pinned = _sources()
    scripts = Path("scripts")
    for file in (Path(__file__).name, "ats_consensus_gap.py", "independent_combination_replay.py"):
        pinned[file] = sha256_file(scripts / file)
    return pinned


def timestamp(value):
    t = pd.Timestamp(value)
    if pd.isna(t) or t.tzinfo is None:
        raise ValueError("A verified timestamp with timezone is required")
    return t.tz_convert("UTC")


def schedule():
    path = newest_schedules_path(DATA)
    frame = pd.read_parquet(path, columns=[*IDENTITY, "game_type", "gameday", "gametime"])
    f = frame.loc[
        frame.season.eq(SEASON) & frame.week.isin(WEEKS) & frame.game_type.eq("REG")
    ].copy()
    f["kickoff"] = (
        pd.to_datetime(f.gameday.astype(str) + " " + f.gametime)
        .dt.tz_localize(EASTERN)
        .dt.tz_convert("UTC")
    )
    if not f.game_id.is_unique or set(f.week) != set(WEEKS) or f.isna().any(axis=None):
        raise ValueError("Incomplete or ambiguous study schedule")
    for _, week in f.groupby("week"):
        sunday = sunday_pick_lock(week.kickoff).tz_convert(EASTERN).normalize()
        f.loc[week.index, "start"] = (sunday - pd.Timedelta(days=6)).tz_convert("UTC")
        lock = (sunday + SUNDAY_CUTOFF).tz_convert("UTC")
        f.loc[week.index, "deadline"] = week.kickoff.clip(upper=lock)
    return path, f.sort_values("game_id").set_index("game_id", drop=False)


def forecast():
    active = load_active_ats_model(ARTIFACTS)
    directory = ARTIFACTS / active["weekly_forecast"]["artifact"]
    metadata = read(directory / "metadata.json")
    hashes = {
        name: sha256_file(directory / name) for name in ("metadata.json", "recommendations.csv")
    }
    return directory, metadata, hashes


def enroll(dry):
    if ENROLLMENT.exists() or PIN.exists() or CAPTURES.exists():
        raise ValueError("Enrollment already exists")
    directory, metadata, hashes = forecast()
    model = load_pick_probability_model(ARTIFACTS)
    reference = read(BASE.with_name("coefficients.json"))
    if model.to_dict() != reference:
        raise ValueError("Active fitted model differs from the historical reference")
    active = (
        ARTIFACTS
        / read(ARTIFACTS / "active_pick_probability.json")["artifact"]
        / "per_game.parquet"
    )
    frame, _ = build()
    compare = [
        *ARMS["current"],
        "model_probability",
        "home_covered",
        "tue_open_home_spread",
        "in_sample_home_probability",
    ]
    train, live = [
        pd.read_parquet(path).set_index("game_id")[compare].sort_index() for path in (BASE, active)
    ]
    pd.testing.assert_frame_equal(train, live, check_exact=True)
    fitted = {
        arm: fit_matrix(frame[keys], frame.home_covered, FIT_RIDGE) for arm, keys in ARMS.items()
    }
    np.testing.assert_allclose(
        predict_matrix(fitted["current"], frame),
        train.loc[frame.game_id, "in_sample_home_probability"],
        rtol=0,
        atol=1e-12,
    )
    for name, value in fitted["current"]["coefficients"].items():
        np.testing.assert_allclose(
            value, reference["coefficients"][NAMES.get(name, name)], rtol=0, atol=1e-12
        )
    path, games = schedule()
    now = pd.Timestamp.now(tz="UTC")
    cohort = games.loc[games.deadline.gt(now), IDENTITY].to_dict("records")
    if not cohort or metadata["season"] != SEASON or metadata["week"] != WEEKS[0]:
        raise ValueError("Outside the study enrollment window")
    protocol = read(PROTOCOL)
    in_sample = frame.assign(market=0.5, **{k: predict_matrix(v, frame) for k, v in fitted.items()})
    manifest = {
        "study": STUDY,
        "enrolled_at": now.isoformat(),
        "cohort": cohort,
        "schedule_sha256": sha256_file(path),
        "sources": sources(),
        "forecast": directory.as_posix(),
        "forecast_hashes": hashes,
        "recipe": {k: metadata[k] for k in RECIPE_KEYS},
        "reference": reference,
        "training_inputs": {p.as_posix(): h for p, h in HASHES.items()},
        "calendar_sha256": KICKOFF_HASH,
        "active_training_sha256": sha256_file(active),
        "fits": fitted,
        "historical_opener_in_sample": summary(in_sample),
        "books": sorted(LEADERSHIP_WEIGHTS),
        "bootstrap": {
            k: protocol[k] for k in ("bootstrap_samples", "bootstrap_seed", "confidence")
        },
    }
    pin = {
        "study": STUDY,
        "enrolled_at": manifest["enrolled_at"],
        "games": len(cohort),
        "sha256": _digest(manifest),
    }
    if dry:
        return capture(manifest, games.loc[[g["game_id"] for g in cohort]], {}, pin["sha256"], True)
    save_once(ENROLLMENT, manifest)
    save_once(PIN, pin)
    return pin


def book_inputs(games, now, books):
    start = games.start.min()
    observed = {}
    quotes = {}
    first_kickoff = games.kickoff.to_dict()
    pairs = {(r.home_team, r.away_team): r.game_id for r in games.itertuples()}
    for path in sorted((DATA / "market/raw").glob("*-odds-gap-private/response.json")):
        if path.parent.name[:8] < start.strftime("%Y%m%d"):
            continue
        m = read(path.with_name("manifest.json"))
        at = timestamp(m["observed_at_utc"])
        if not start <= at <= now:
            continue
        digest = sha256_file(path)
        if (
            m["provider"] != "the_odds_gap_lineshop_private"
            or m["capture_kind"] != "live"
            or digest != m["files"]["response.json"]["sha256"]
        ):
            raise ValueError("Invalid quote provenance")
        payload = read(path)
        scan = timestamp(payload["last_updated"])
        if scan != timestamp(m["source_scan_at_utc"]) or scan > at:
            raise ValueError("Inconsistent market timestamps")
        if scan < start:
            continue
        observed[digest] = {
            "observed": at.isoformat(),
            "scan": scan.isoformat(),
            "snapshot": path.parent.name,
        }
        for event in payload["games"]:
            if event.get("sport") != "americanfootball_nfl":
                continue
            game = pairs.get((NFL_TEAM_NAMES.get(event["home"]), NFL_TEAM_NAMES.get(event["away"])))
            if game is None:
                continue
            kickoff = timestamp(event["commence_time"])
            first_kickoff[game] = min(first_kickoff[game], kickoff)
            if kickoff != games.at[game, "kickoff"]:
                continue
            for book, q in ((event.get("spread_data") or {}).get("all_books") or {}).items():
                if book not in books or not isinstance(q, dict):
                    continue
                try:
                    home, away = float(q["home_line"]), float(q["away_line"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not np.isfinite(home) or home != -away:
                    raise ValueError("Inconsistent two-sided spread")
                key = game, book
                if key in quotes:
                    previous, line, _ = quotes[key]
                    if at == previous and line != -home:
                        raise ValueError("Ambiguous simultaneous spreads")
                    if at <= previous:
                        continue
                quotes[key] = (at, -home, digest)
    lines = {}
    for game in games.game_id:
        table = {
            book: [line, digest] for (gid, book), (_, line, digest) in quotes.items() if gid == game
        }
        if first_kickoff[game] <= now or not (set(table) - set(LEADER_BOOKS)):
            raise ValueError(f"Missing broader pregame market for {game}")
        lines[game] = table
    return lines, observed, first_kickoff


def predict(frame, manifest):
    model = PickProbabilityModel.from_dict(manifest["reference"], artifact=STUDY)
    args = [frame[k] for k in INPUTS]
    frame["current"] = model.home_probability(*args)
    coefficients = manifest["fits"]["challenger"]["coefficients"]
    candidate = replace(
        model, **{NAMES.get(k, k): v for k, v in coefficients.items() if k != "consensus_gap"}
    )
    frame["challenger"] = expit(
        logit(candidate.home_probability(*args))
        + coefficients["consensus_gap"] * frame.consensus_gap
    )
    if (
        not np.isfinite(frame[[*INPUTS, "consensus_gap", *ARMS]]).all(axis=None)
        or not frame[MOVE_AVAILABLE_COLUMN].eq(1).all()
    ):
        raise ValueError("Missing raw, leader, composition or consensus inputs")
    if not ((frame[list(ARMS)] > 0) & (frame[list(ARMS)] < 1)).all(axis=None):
        raise ValueError("Invalid probability")


def history(manifest, games):
    chosen = {}
    enrolled = timestamp(manifest["enrolled_at"])
    previous = _digest(manifest)
    for path in sorted(CAPTURES.glob("*.json")):
        event = read(path)
        if event["previous"] != previous or path.stem.split("_")[-1] != _digest(event):
            raise ValueError("Broken capture chain")
        previous = _digest(event)
        saved = timestamp(event["captured_at"])
        as_of = timestamp(event["as_of"])
        if not enrolled <= as_of <= saved <= pd.Timestamp.now(tz="UTC"):
            raise ValueError("Invalid capture clock")
        rows = pd.DataFrame(event["predictions"])
        if not rows.game_id.is_unique:
            raise ValueError("Duplicate capture")
        for row in event["predictions"]:
            game = row["game_id"]
            if game not in games.index or saved >= timestamp(row["deadline"]):
                raise ValueError("Unenrolled or late prediction")
            if game in chosen and chosen[game]["spread_line"] != row["spread_line"]:
                raise ValueError("The original pool line changed")
            if games.at[game, "start"] <= as_of and saved < games.at[game, "deadline"]:
                chosen[game] = {**row, "captured_at": saved.isoformat()}
    return chosen, previous


def state():
    manifest = read(ENROLLMENT)
    if _digest(manifest) != read(PIN)["sha256"] or manifest["study"] != STUDY:
        raise ValueError("Enrollment does not match the registered commitment")
    if sources() != manifest["sources"]:
        raise ValueError("Frozen research or serving source changed")
    path, all_games = schedule()
    cohort = pd.DataFrame(manifest["cohort"])
    games = all_games.loc[cohort.game_id].copy()
    if games[IDENTITY].to_dict("records") != manifest["cohort"]:
        raise ValueError("Study roster changed")
    chosen, previous = history(manifest, games)
    return manifest, path, games, chosen, previous


def coverage(games, chosen):
    now = pd.Timestamp.now(tz="UTC")
    missing = games.loc[~games.game_id.isin(chosen)]
    late = missing.loc[missing.deadline.le(now)]
    return {
        "enrolled": len(games),
        "captured": len(chosen),
        "missed": len(late),
        "remaining": len(missing) - len(late),
        "results": "withheld",
    }


def capture(manifest, games, chosen, previous, dry):
    now = datetime.now(UTC)
    eligible = games.loc[games.start.le(now) & games.deadline.gt(now)]
    if eligible.empty:
        return {"new": 0, "reason": "no open games", **coverage(games, chosen)}
    directory, metadata, hashes = forecast()
    if (
        {k: metadata[k] for k in RECIPE_KEYS} != manifest["recipe"]
        or timestamp(metadata["created_at_utc"]) > now
        or not eligible.week.eq(metadata["week"]).all()
        or metadata["season"] != SEASON
    ):
        raise ValueError("Wrong model recipe, forecast clock or week")
    pool = load_splash_capture(DATA, SEASON, metadata["week"])
    if pool is None or not eligible.start.max() <= timestamp(pool.captured_at_et) <= now:
        raise ValueError("Missing contemporaneous pool opener")
    openers = splash_decision_lines(pool)
    for game in eligible.game_id:
        if game in chosen and openers[game] != chosen[game]["spread_line"]:
            raise ValueError("Original pool line changed")
    lines, quotes, first_kickoff = book_inputs(eligible, now, manifest["books"])
    eligible = eligible.copy()
    eligible["deadline"] = eligible.deadline.combine(pd.Series(first_kickoff), min)
    played = current_played_card_view(ARTIFACTS, data_root=DATA, now=now)
    if (
        forecast() != (directory, metadata, hashes)
        or ARTIFACTS / played.forecast_artifact != directory
        or played.view.pick_probability.to_dict() != manifest["reference"]
    ):
        raise ValueError("Forecast or fitted model changed")
    if not played.card.game_id.is_unique or not played.view.predictions.game_id.is_unique:
        raise ValueError("Duplicate predictions")
    frame = played.view.predictions.set_index("game_id", drop=False).loc[eligible.game_id].copy()
    raw = played.card.set_index("game_id", drop=False).loc[eligible.game_id]
    mass = raw[
        ["home_cover_probability_excluding_push", "push_probability", "home_loss_probability"]
    ]
    if not (
        raw[IDENTITY].eq(eligible[IDENTITY]).all(axis=None)
        and raw.game_type.eq("REG").all()
        and pd.to_datetime(raw.kickoff, utc=True).eq(eligible.kickoff).all()
        and raw[["home_score", "away_score", "result"]].isna().all(axis=None)
        and raw.spread_line.eq(eligible.game_id.map(openers)).all()
        and raw.base_probability_policy.eq(BASE_PROBABILITY_POLICY).all()
        and np.isfinite(mass).all(axis=None)
        and mass.ge(0).all(axis=None)
        and np.allclose(mass.sum(axis=1), 1)
        and np.allclose(mass.iloc[:, 0] / (1 - mass.iloc[:, 1]), raw.home_cover_probability)
        and raw.home_cover_probability.eq(frame[MODEL_HOME_PROBABILITY_COLUMN]).all()
        and raw.spread_line.eq(frame.spread_line).all()
    ):
        raise ValueError("Invalid pregame identity, line or discrete distribution")
    frame["consensus_line"] = [
        float(np.median([v[0] for v in lines[g].values()])) for g in frame.game_id
    ]
    frame["consensus_gap"] = frame.consensus_line - frame.spread_line - frame[MOVE_COLUMN]
    frame["deadline"] = eligible.deadline.map(lambda t: t.isoformat())
    predict(frame, manifest)
    np.testing.assert_allclose(
        frame.current, frame[CALIBRATED_HOME_PROBABILITY_COLUMN], rtol=0, atol=1e-12
    )
    records = frame[
        ["game_id", "spread_line", "deadline", *INPUTS, "consensus_line", "consensus_gap", *ARMS]
    ].to_dict("records")
    if history(manifest, games)[1] != previous or manifest["sources"] != sources():
        raise ValueError("Inputs changed during capture")
    saved = pd.Timestamp.now(tz="UTC")
    if saved >= eligible.deadline.min():
        raise ValueError("Capture expired")
    event = {
        "previous": previous,
        "as_of": now.isoformat(),
        "captured_at": saved.isoformat(),
        "forecast": directory.as_posix(),
        "forecast_hashes": hashes,
        "model_id": played.model_id,
        "pool_observed": timestamp(pool.captured_at_et).isoformat(),
        "quotes": quotes,
        "books": lines,
        "predictions": records,
    }
    digest = _digest(event)
    if not dry:
        save_once(CAPTURES / f"{saved.strftime('%Y%m%dT%H%M%S%fZ')}_{digest}.json", event)
    return {
        "dry": dry,
        "games": len(records),
        "min_books": min(map(len, lines.values())),
        "max_books": max(map(len, lines.values())),
        "capture_sha256": None if dry else digest,
        "earliest_lock": eligible.deadline.min().isoformat(),
        "results": "withheld",
    }


def score(manifest, path, games, chosen, previous):
    status = coverage(games, chosen)
    if len(chosen) != len(games) or games.kickoff.max() >= pd.Timestamp.now(tz="UTC"):
        return status
    finals = (
        pd.read_parquet(path, columns=["game_id", "home_score", "away_score", "result"])
        .set_index("game_id")
        .loc[games.game_id]
    )
    if not finals.index.is_unique or finals.isna().any(axis=None):
        return status
    scores = finals[["home_score", "away_score"]]
    if not (
        np.isfinite(scores).all(axis=None)
        and scores.ge(0).all(axis=None)
        and scores.mod(1).eq(0).all(axis=None)
        and (finals.home_score - finals.away_score).eq(finals.result).all()
    ):
        raise ValueError("Invalid final scores")
    rows = pd.DataFrame(chosen.values()).set_index("game_id")
    rows = rows.join(games[["week", "season"]]).join(finals)
    rows["margin_vs_pool"] = rows.result - rows.spread_line
    rows["market"] = 0.5
    rows["model_probability"] = rows[MODEL_HOME_PROBABILITY_COLUMN]
    rows["home_covered"] = rows.margin_vs_pool.gt(0).where(rows.margin_vs_pool.ne(0))
    decisive = rows.loc[rows.margin_vs_pool.ne(0)].copy()
    if decisive.empty:
        raise ValueError("No decisive games")
    y = decisive.home_covered.to_numpy(float)
    metrics = summary(decisive)
    training = manifest["historical_opener_in_sample"]
    report = {
        "study": STUDY,
        "last_capture": previous,
        "finals_sha256": sha256_file(path),
        "games": len(rows),
        "pushes": len(rows) - len(decisive),
        **metrics,
        "historical_opener_in_sample": training,
        "pool_minus_opener_fit": {
            arm: {
                metric: metrics["metrics"][arm][metric] - training["metrics"][arm][metric]
                for metric in ("accuracy", "brier", "log_loss")
            }
            for arm in ARMS
        },
        "coefficients": {
            arm: {
                **fit["coefficients"],
                "pool_hook": manifest["reference"]["coefficients"]["pool_hook"],
            }
            for arm, fit in manifest["fits"].items()
        },
        "paired": paired(decisive, manifest["bootstrap"]),
        "by_week": {str(week): summary(group) for week, group in decisive.groupby("week")},
        "reliability": {
            k: reliability(y, decisive[k].to_numpy(), CONFIDENCE_EDGES) for k in metrics["metrics"]
        },
    }
    report["predictions"] = json.loads(
        rows.reset_index().to_json(orient="records", double_precision=15)
    )
    save_once(OUT / "scored.json", report)
    return {
        k: v for k, v in report.items() if k in {"games", "pushes", "changed", "metrics", "paired"}
    }


def run(action, dry):
    if action == "enroll":
        return enroll(dry)
    manifest, path, games, chosen, previous = state()
    if action == "capture":
        return capture(manifest, games, chosen, previous, dry)
    if action == "score":
        return score(manifest, path, games, chosen, previous)
    return coverage(games, chosen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("enroll", "capture", "status", "score"))
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    if args.dry and args.action not in {"enroll", "capture"}:
        parser.error("--dry applies only to enrollment and capture")
    with file_lock(OUT / "study"):
        print(json.dumps(run(args.action, args.dry), indent=2))
