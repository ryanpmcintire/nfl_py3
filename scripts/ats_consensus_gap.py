from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from independent_combination_replay import (
    exact_disagreement,
    fit_matrix,
    metrics,
    predict_matrix,
    reliability,
)

from nfl_ats.evidence_conventions import probability_positive_from_draws
from nfl_ats.io import atomic_json
from nfl_ats.pick_probability import BASE_PROBABILITY_POLICY
from nfl_ats.pick_probability_fit import FIT_FEATURES, FIT_RIDGE
from nfl_ats.provenance import sha256_file

FAMILY = "ats_consensus_gap_20261212"
OUT = Path("artifacts") / FAMILY
BASE = Path("artifacts/pick_probability/20261212T171549Z/per_game.parquet")
QUOTES = Path("artifacts/sharp_book_weighted_movement/spread_quotes.parquet")
SCHEDULE = Path("data/processed/game_features_weak_stack.parquet")
PROTOCOL = Path("registry/studies/combined_vs_raw_2026.json")
HASHES = {
    BASE: "2be88fdd0b035900bdf732ab57b3e8f78cc83c644988a9670794254d88945b79",
    QUOTES: "6ef7ff80d493a24af9d18c1e14d438c1c869677e1e6b2e8f9c901a2990953590",
    PROTOCOL: "5ea7f835342fc1e3c144b2a60c2201d1c58fc945979abebdbb4b70ae4e7286b5",
}
KICKOFF_HASH = "e08e67262b11064f37d5706348d6c08aec1029944fee9208247295ef365d65b3"
QUOTE_SEASONS = (2023, 2024, 2025)
EASTERN = "America/New_York"
SUNDAY_CUTOFF = pd.Timedelta(hours=12, minutes=45)
CONFIDENCE_EDGES = [0.5, 0.55, 0.60, 0.65, 1.0]
BASE_COLUMNS = list(FIT_FEATURES)
ARMS = {"current": BASE_COLUMNS, "challenger": [*BASE_COLUMNS, "consensus_gap"]}
UNITS = ("accuracy_points", "brier_improvement", "log_loss_improvement")


def bounds():
    schedule = pd.read_parquet(
        SCHEDULE, columns=["game_id", "season", "week", "game_type", "kickoff"]
    )
    games = schedule.loc[schedule.season.isin(QUOTE_SEASONS) & schedule.game_type.eq("REG")].copy()
    dates = games[["game_id", "kickoff"]].sort_values("game_id").to_csv(index=False)
    if hashlib.sha256(dates.encode()).hexdigest() != KICKOFF_HASH:
        raise ValueError("Schedule changed")
    first = games.groupby(["season", "week"]).kickoff.transform("min")
    day = first.dt.tz_convert(EASTERN).dt.tz_localize(None).dt.normalize()
    monday = day - pd.to_timedelta(day.dt.weekday, unit="D")
    sunday = monday + pd.Timedelta(days=6) + SUNDAY_CUTOFF
    games["start"] = monday.dt.tz_localize(EASTERN).dt.tz_convert("UTC")
    games["deadline"] = sunday.dt.tz_localize(EASTERN).dt.tz_convert("UTC")
    return games[["game_id", "season", "week", "kickoff", "start", "deadline"]]


def consensus():
    q = pd.read_parquet(
        QUOTES,
        filters=[
            ("archive_season", "in", QUOTE_SEASONS),
            ("decision_label", "=", "intraday_hourly"),
        ],
    ).rename(columns={"nflverse_game_id": "game_id"})
    games = bounds()
    kickoff = q.groupby("game_id").commence_time_utc.min()
    games["first_listed_kickoff"] = games.game_id.map(kickoff)
    games["cutoff"] = games[["kickoff", "deadline", "first_listed_kickoff"]].min(axis=1)
    q = q.merge(games[["game_id", "start", "cutoff"]], on="game_id", validate="many_to_one")
    valid = (
        q.observed_at_utc.ge(q.start)
        & q.observed_at_utc.lt(q.cutoff)
        & q.bookmaker_last_update_utc.le(q.observed_at_utc)
        & q.snapshot_timestamp_utc.le(q.observed_at_utc)
        & np.isfinite(q.home_spread_line)
    )
    keys = ["game_id", "bookmaker_key", "observed_at_utc"]
    q = q.loc[valid, [*keys, "home_spread_line", "cutoff"]]
    if q.groupby(keys).home_spread_line.nunique().gt(1).any():
        raise ValueError("Conflicting lines for the same observation")
    last = q.sort_values(keys).drop_duplicates(keys[:2], keep="last")
    if not last.observed_at_utc.lt(last.cutoff).all():
        raise ValueError("A late observation reached the consensus")
    levels = last.groupby("game_id", as_index=False).agg(
        consensus_line=("home_spread_line", "median"),
        books=("bookmaker_key", "size"),
        last_observation=("observed_at_utc", "max"),
    )
    return games.merge(levels, on="game_id", how="left", validate="one_to_one"), last


def build():
    for path, digest in HASHES.items():
        if sha256_file(path) != digest:
            raise ValueError(f"Frozen input changed: {path}")
    market, last = consensus()
    keys = ["game_id", "season", "week"]
    x = pd.read_parquet(
        BASE,
        columns=[
            *keys,
            *BASE_COLUMNS,
            "model_probability",
            "home_covered",
            "result",
            "margin_vs_open",
            "tue_open_home_spread",
            "game_type",
            "base_probability_policy",
            "home_cover_probability_excluding_push_at_open",
            "push_probability_at_open",
            "home_loss_probability_at_open",
            "chronological_home_probability",
            "out_of_season_home_probability",
            "flag_division",
            "flag_protection",
        ],
    ).merge(market, on=keys, validate="one_to_one", how="left")
    mass = x[
        [
            "home_cover_probability_excluding_push_at_open",
            "push_probability_at_open",
            "home_loss_probability_at_open",
        ]
    ]
    if not (
        x.game_id.is_unique
        and x.game_type.eq("REG").all()
        and x.season.le(max(QUOTE_SEASONS)).all()
        and x.base_probability_policy.eq(BASE_PROBABILITY_POLICY).all()
        and np.isfinite(mass).all(axis=None)
        and mass.ge(0).all(axis=None)
        and np.allclose(mass.sum(axis=1), 1)
        and np.allclose(mass.iloc[:, 0] / (1 - mass.iloc[:, 1]), x.model_probability)
        and np.allclose(x.result - x.tue_open_home_spread, x.margin_vs_open)
        and x.margin_vs_open.ne(0).all()
        and x.home_covered.eq(x.margin_vs_open.gt(0)).all()
        and x.composition_flag_sum.eq(x.flag_division + x.flag_protection).all()
    ):
        raise ValueError("Invalid discrete input, composition or opener label")
    available = x.season.isin(QUOTE_SEASONS)
    if not (
        x.market_move_available.eq(available).all()
        and x.consensus_line.notna().eq(available).all()
        and x.loc[available, "last_observation"].lt(x.loc[available, "cutoff"]).all()
    ):
        raise ValueError("Mismatched coverage or timing")
    x["consensus_gap"] = (
        x.consensus_line - x.tue_open_home_spread - x.market_move_toward_home
    ).where(available, 0.0)
    if not np.isfinite(x[ARMS["challenger"]]).all(axis=None):
        raise ValueError("Missing predictor")
    return x, last


def loss(y, p):
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def paired(frame, protocol):
    y = frame.home_covered.to_numpy(float)
    a = frame.challenger.to_numpy()
    b = frame.current.to_numpy()
    delta = frame[["season", "week"]].copy()
    delta[UNITS[0]] = 100 * (((a >= 0.5) == y).astype(float) - ((b >= 0.5) == y))
    delta[UNITS[1]] = (b - y) ** 2 - (a - y) ** 2
    delta[UNITS[2]] = loss(y, b) - loss(y, a)
    grouped = delta.groupby(["season", "week"])
    sums = grouped.sum().to_numpy()
    counts = grouped.size().to_numpy()
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    draws = rng.integers(len(counts), size=(protocol["bootstrap_samples"], len(counts)))
    values = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
    tail = (1 - protocol["confidence"]) / 2
    output = {}
    for j, unit in enumerate(UNITS):
        series = values[:, j]
        lo, hi = np.quantile(series, [tail, 1 - tail])
        output[unit] = {
            "effect": float(delta[unit].mean()),
            "interval_low": float(lo),
            "interval_high": float(hi),
            "probability_positive": probability_positive_from_draws(series),
            "standard_error": float(series.std(ddof=1)),
            "sample_games": len(frame),
            "sample_blocks": len(counts),
        }
    return output


def summary(x):
    y = x.home_covered.to_numpy(float)
    return {
        "changed": exact_disagreement(y, x.challenger.to_numpy(), x.current.to_numpy()),
        "metrics": {k: metrics(y, x[k].to_numpy()) for k in ["market", "model_probability", *ARMS]},
    }


def evaluate(x, mode, protocol):
    forward = mode == "forward"
    held_seasons = QUOTE_SEASONS[1:] if forward else QUOTE_SEASONS
    reference = "chronological_home_probability" if forward else "out_of_season_home_probability"
    predictions, folds = [], {}
    for season in held_seasons:
        train = x.loc[x.season.lt(season) if forward else x.season.ne(season)]
        test = x.loc[x.season.eq(season)].copy()
        if set(train.season) & set(test.season) or (forward and train.season.max() >= season):
            raise ValueError("Invalid training window")
        test["market"] = 0.5
        evidence = {"training_seasons": sorted(int(v) for v in train.season.unique())}
        for arm, cols in ARMS.items():
            model = fit_matrix(train[cols], train.home_covered, FIT_RIDGE)
            test[arm] = predict_matrix(model, test)
            fitted = metrics(train.home_covered.to_numpy(), predict_matrix(model, train))
            held = metrics(test.home_covered.to_numpy(), test[arm].to_numpy())
            evidence[arm] = {
                "coefficients": model["coefficients"],
                "in_sample": fitted,
                "held_minus_training": {
                    k: held[k] - fitted[k] for k in ("accuracy", "brier", "log_loss")
                },
            }
        if not np.allclose(test.current, test[reference], rtol=0, atol=1e-12):
            raise ValueError("Cannot reproduce frozen four-term reference")
        folds[str(season)] = evidence | summary(test)
        predictions.append(test)
    frame = pd.concat(predictions, ignore_index=True)
    report = summary(frame) | {
        "folds": folds,
        "paired": paired(frame, protocol),
        "reliability": {
            k: reliability(frame.home_covered.to_numpy(), frame[k].to_numpy(), CONFIDENCE_EDGES)
            for k in ["market", "model_probability", *ARMS]
        },
    }
    return frame.assign(mode=mode), report


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    frame, quotes = build()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
    report = {
        "family": FAMILY,
        "source_hashes": {str(k): v for k, v in HASHES.items()},
        "kickoff_sha256": KICKOFF_HASH,
        "ridge": FIT_RIDGE,
        "scoring": "Frozen Tuesday opener, decisive games only",
        "looks": 6,
        "bootstrap": {
            k: protocol[k] for k in ("bootstrap_samples", "bootstrap_seed", "confidence")
        },
    }
    results = []
    for mode in ("forward", "loso"):
        predictions, data = evaluate(frame, mode, protocol)
        results.append(predictions)
        report[mode] = data
    OUT.mkdir(parents=True, exist_ok=False)
    pd.concat(results, ignore_index=True).to_parquet(OUT / "predictions.parquet", index=False)
    quotes.to_parquet(OUT / "quotes.parquet", index=False)
    atomic_json(report, OUT / "results.json")
    for mode in ("forward", "loso"):
        print(mode, report[mode]["changed"], report[mode]["paired"]["accuracy_points"])


if __name__ == "__main__":
    main()
