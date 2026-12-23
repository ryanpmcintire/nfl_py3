import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import mod23_unit3 as u3  # noqa: E402
import mod24_forward_log as M  # noqa: E402

from nfl_ats import clv  # noqa: E402
from nfl_ats.cli_commands.prediction import (  # noqa: E402
    MarginPredictRequest,
    _key_line_policy,
    _served_discrete_push_read,
    _served_home_side_offsets,
    _with_discrete_fallback,
)
from nfl_ats.constants import DEFAULT_MIN_TRAIN_GAMES, FEATURE_SETS  # noqa: E402
from nfl_ats.outcomes import score_outcome_week  # noqa: E402
from nfl_ats.snapshots import latest_snapshot  # noqa: E402

UNIT_PATH = HERE / "mod23_unit10b.py"
U = {"__file__": str(UNIT_PATH), "__name__": "mod23_unit10b_forward"}
exec(compile(UNIT_PATH.read_text().rsplit("\nmain()", 1)[0], str(UNIT_PATH), "exec"), U)

ROOT = u3.ROOT
OUT_DIR = ROOT / "artifacts" / "draftcap_forward"
RUNS_DIR = OUT_DIR / "runs"
SEASON = M.SEASON
FIRST_WEEK = 7
LAST_WEEK = 18
SUPERSEDED = (
    (1, OUT_DIR / "frozen.json"),
    (2, OUT_DIR / "frozen_v2.json"),
    (3, OUT_DIR / "frozen_v3.json"),
)
ENROLLMENT_VERSION = 4
ENROLLMENT_FIRST_WEEK = 16
ENROLLMENT_FROZEN_PATH = OUT_DIR / f"frozen_v{ENROLLMENT_VERSION}.json"
TRAINING_FRAME_PATH = OUT_DIR / f"training_frame_v{ENROLLMENT_VERSION}.parquet"
ENROLLMENT_RUNS_DIR = RUNS_DIR / f"v{ENROLLMENT_VERSION}"
ENROLLMENT_REASON = (
    "nflverse filled and corrected pfr_id across weekly_rosters, first seen in player snapshot "
    "20261211T141549Z. The id joins snap counts to players over all seasons at once, so rebuilt "
    "tables moved availability columns on 8 past games (one in 2015, one in 2022, six in 2025). "
    "The arm refit then differed from the v3 frozen set by the amounts recorded beside this "
    "reason, and the unchanged allclose guard refused every run after 2026-12-10 19:15 ET. "
    f"v{ENROLLMENT_VERSION} freezes the refit on the current table before the first Week "
    f"{ENROLLMENT_FIRST_WEEK} kickoff and logs Weeks {ENROLLMENT_FIRST_WEEK}-{LAST_WEEK}. It "
    f"also freezes its pre-{SEASON} training rows in {TRAINING_FRAME_PATH.name}; every run fits "
    "on those rows, so a later upstream edit to past seasons cannot move the fit. Earlier "
    "enrollments keep the weeks they logged and are closed to writes, Week 15 is unlogged, and "
    "every enrollment is scored separately, never pooled silently."
)
LOOK_NOTE = (
    f"v{ENROLLMENT_VERSION} is its own look: enrollment {ENROLLMENT_VERSION} of "
    f"{ENROLLMENT_VERSION} on this arm, counted and scored apart from the earlier ones"
)
ARM = "arm_b_starter_draft_capital"
PROBABILITY_METHOD = M.PROBABILITY_METHOD
MIN_EDGE = M.MIN_EDGE
ARM_COLUMNS = tuple(U["NEW"][:2])
FULL = tuple(U["FULL"])
ALPHA = U["BASE_ALPHA"]
PROFILE = u3.PROFILE


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prior_provenance(features):
    tg = U["build_inputs"]()
    f = features[["game_id", "season", "week", "home_team", "away_team"]].copy()
    f["order"] = f["season"].astype(int) * 100 + f["week"].astype(int)
    out = {}
    for side in ("home", "away"):
        left = (
            f[["game_id", "order", f"{side}_team"]]
            .rename(columns={f"{side}_team": "team"})
            .astype({"team": object})
            .sort_values("order")
        )
        right = tg[["team", "prior_order"]].astype({"team": object})
        m = pd.merge_asof(
            left,
            right,
            left_on="order",
            right_on="prior_order",
            by="team",
            allow_exact_matches=False,
        )
        used = m.loc[m["prior_order"].notna()]
        if not (used["prior_order"] < used["order"]).all():
            raise SystemExit("availability assertion failed")
        out[side] = m.set_index("game_id")["prior_order"]
    return out, tg


def fit_frozen(features_with):
    train = features_with.loc[
        features_with["season"].le(SEASON - 1) & features_with["result"].notna()
    ]
    original = FEATURE_SETS[u3.SET_NAME]
    FEATURE_SETS[u3.SET_NAME] = FULL + ARM_COLUMNS
    try:
        model = clv.fit_margin_model(
            train,
            target="market_residual",
            model_name="ridge",
            feature_profile=PROFILE,
            ridge_alpha=ALPHA,
        )
    finally:
        FEATURE_SETS[u3.SET_NAME] = original
    cols = list(model.feature_columns)
    stats = np.asarray(model.estimator.named_steps["imputer"].statistics_, dtype=float)
    kept = [c for c, v in zip(cols, stats, strict=False) if np.isfinite(v)]
    coef = np.asarray(model.estimator.steps[-1][1].coef_, dtype=float)
    if len(coef) < len(kept):
        raise SystemExit("coefficient mapping failed")
    table = {c: float(coef[kept.index(c)]) for c in ARM_COLUMNS}
    text = json.dumps(table, sort_keys=True)
    return table, sha256_text(text), int(train["season"].max())


def run_payloads():
    files = sorted(RUNS_DIR.rglob("*.json")) if RUNS_DIR.is_dir() else []
    return [(path, json.loads(path.read_text())) for path in files]


def payload_version(payload):
    return payload.get("enrollment_version", payload.get("frozen_version", SUPERSEDED[0][0]))


def first_week_after(features, enrolled_at):
    sub = features.loc[features["season"].eq(SEASON)]
    kickoff = pd.to_datetime(sub["kickoff"], utc=True)
    return int(sub.loc[kickoff.gt(pd.Timestamp(enrolled_at))]["week"].min())


def superseded_record(features):
    payloads = run_payloads()
    frozen_files = [json.loads(path.read_text()) for _, path in SUPERSEDED]
    firsts = [
        FIRST_WEEK,
        *(first_week_after(features, f["enrolled_at_utc"]) for f in frozen_files[1:]),
        ENROLLMENT_FIRST_WEEK,
    ]
    records = []
    for i, ((version, path), frozen) in enumerate(zip(SUPERSEDED, frozen_files, strict=True)):
        games = {}
        for _, payload in payloads:
            if payload_version(payload) == version:
                games.setdefault(int(payload["week"]), set()).update(
                    r["game_id"] for r in payload["rows"]
                )
        records.append(
            {
                "enrollment_version": version,
                "frozen_file": path.name,
                "frozen_sha256": M.sha256_file(path),
                "enrolled_at_utc": frozen["enrolled_at_utc"],
                "arm_coefficients_2026": frozen["arm_coefficients_2026"],
                "arm_coefficients_2026_sha256": frozen["arm_coefficients_2026_sha256"],
                "first_week": firsts[i],
                "weeks_logged": sorted(games),
                "games_logged_by_week": {str(w): len(g) for w, g in sorted(games.items())},
                "weeks_unlogged": [w for w in range(firsts[i], firsts[i + 1]) if w not in games],
                "closed_to_writes": True,
            }
        )
    return records


def split_history(adjusted):
    past = adjusted["season"].lt(SEASON)
    return adjusted.loc[past].reset_index(drop=True), adjusted.loc[~past]


def with_frozen_history(adjusted):
    if not ENROLLMENT_FROZEN_PATH.exists():
        return adjusted, None
    enrolled = json.loads(ENROLLMENT_FROZEN_PATH.read_text())["training_frame"]
    if M.sha256_file(TRAINING_FRAME_PATH) != enrolled["sha256"]:
        raise SystemExit(f"{TRAINING_FRAME_PATH.name} differs from the enrolled sha256")
    history = pd.read_parquet(TRAINING_FRAME_PATH)
    live, current = split_history(adjusted)
    state = {**enrolled, "live_history_identical": bool(live.equals(history))}
    return pd.concat([history, current], ignore_index=True), state


def freeze(table, digest, fit_max, adjusted, dry):
    if ENROLLMENT_FROZEN_PATH.exists():
        frozen = json.loads(ENROLLMENT_FROZEN_PATH.read_text())
        reference = frozen["arm_coefficients_2026"]
        if (
            frozen["enrollment_version"] != ENROLLMENT_VERSION
            or set(reference) != set(table)
            or not np.allclose([reference[c] for c in ARM_COLUMNS], [table[c] for c in ARM_COLUMNS])
        ):
            raise SystemExit(
                "draft capital arm coefficients differ from the enrolled "
                f"v{ENROLLMENT_VERSION} frozen set"
            )
        return frozen
    enrolled = datetime.now(UTC)
    first_kickoff = pd.to_datetime(
        M.week_frame(adjusted, ENROLLMENT_FIRST_WEEK)["kickoff"], utc=True
    ).min()
    if pd.isna(first_kickoff) or pd.Timestamp(enrolled) >= first_kickoff:
        raise SystemExit(
            f"v{ENROLLMENT_VERSION} enrollment refused: Week {ENROLLMENT_FIRST_WEEK} "
            f"first kickoff {first_kickoff} is not in the future"
        )
    supersedes = superseded_record(adjusted)
    previous = supersedes[-1]
    frozen = {
        "enrollment_version": ENROLLMENT_VERSION,
        "version": ENROLLMENT_VERSION,
        "first_week": ENROLLMENT_FIRST_WEEK,
        "last_week": LAST_WEEK,
        "supersedes": supersedes,
        "reason": ENROLLMENT_REASON,
        f"coefficient_difference_vs_v{previous['enrollment_version']}": {
            c: {
                "absolute": table[c] - previous["arm_coefficients_2026"][c],
                "relative": abs(table[c] - previous["arm_coefficients_2026"][c])
                / abs(previous["arm_coefficients_2026"][c]),
            }
            for c in ARM_COLUMNS
        },
        "enrolled_at_utc": enrolled.isoformat(),
        "first_week_first_kickoff_utc": first_kickoff.isoformat(),
        "latest_raw_snapshot_at_enrollment": latest_snapshot(ROOT / "data" / "raw").snapshot_id,
        "feature_table_sha256": M.sha256_file(u3.FEATURES),
        "arm": ARM,
        "fit_seasons": "2013 through 2025",
        "arm_coefficients_fit_max_season": fit_max,
        "arm_columns": list(ARM_COLUMNS),
        "arm_coefficients_2026": table,
        "arm_coefficients_2026_sha256": digest,
        "ridge_alpha": ALPHA,
        "starters_per_unit": U["STARTERS"],
        "snap_file": str(U["SNAP_FILE"]),
        "combine_file": str(U["COMBINE"]),
        "picks_dir": str(U["PICKS_DIR"]),
        "look": LOOK_NOTE,
        "canonical_row": "latest row per game_id recorded before its pick deadline",
        "window": (
            f"{SEASON} Weeks {ENROLLMENT_FIRST_WEEK} through {LAST_WEEK}, games logged before "
            "their pick deadline"
        ),
        "pooling": (
            "each enrollment is scored separately and never pooled without saying so; every run "
            "payload and row carries enrollment_version and arm_coefficients_2026_sha256"
        ),
    }
    if dry:
        return frozen
    if TRAINING_FRAME_PATH.exists():
        raise SystemExit(f"{TRAINING_FRAME_PATH.name} exists without its enrollment record")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    history, _ = split_history(adjusted)
    history.to_parquet(TRAINING_FRAME_PATH, index=False)
    frozen["training_frame"] = {
        "file": TRAINING_FRAME_PATH.name,
        "sha256": M.sha256_file(TRAINING_FRAME_PATH),
        "rows": len(history),
        "seasons_through": int(history["season"].max()),
    }
    with open(ENROLLMENT_FROZEN_PATH, "x") as handle:
        handle.write(json.dumps(frozen, indent=1))
    return frozen


def score_arm(merged, week, cols):
    columns = tuple(cols)
    original = FEATURE_SETS[u3.SET_NAME]
    FEATURE_SETS[u3.SET_NAME] = columns
    try:
        request = MarginPredictRequest(
            features=u3.FEATURES,
            season=SEASON,
            week=week,
            regressor="ridge",
            min_edge=MIN_EDGE,
            min_train_games=DEFAULT_MIN_TRAIN_GAMES,
            feature_profile=u3.PROFILE,
            ridge_alpha=ALPHA,
            probability_method=PROBABILITY_METHOD,
            line_sweep=False,
        )
        home_side = _served_home_side_offsets(merged, request)
        center = home_side["center_offsets"] if home_side is not None else None
        discrete = _served_discrete_push_read(merged, request)
        log = {}

        def score(reader):
            return score_outcome_week(
                merged,
                season=SEASON,
                week=week,
                regressor="ridge",
                min_edge=MIN_EDGE,
                min_train_games=DEFAULT_MIN_TRAIN_GAMES,
                feature_profile=u3.PROFILE,
                ridge_alpha=ALPHA,
                probability_method=PROBABILITY_METHOD,
                center_offsets=center,
                discrete_read=reader,
                discrete_read_log=log,
                key_line_pick_read=_key_line_policy(reader),
            )

        predictions, _ = _with_discrete_fallback(score, discrete, log)
    finally:
        FEATURE_SETS[u3.SET_NAME] = original
    return predictions.loc[predictions["method"].eq("market_residual")].set_index("game_id")


def served_frames(week):
    candidates = sorted(M.FORECAST_ROOT.glob(f"{SEASON}-week-{week:02d}-*"))
    if not candidates:
        return None, None, None
    folder = candidates[-1]
    preds = pd.read_csv(folder / "predictions.csv").drop_duplicates("game_id").set_index("game_id")
    pool = pd.read_csv(folder / "pool_card.csv").drop_duplicates("game_id").set_index("game_id")
    return folder, preds, pool


def load_features():
    features = pd.read_parquet(u3.FEATURES)
    features["gameday"] = pd.to_datetime(features["gameday"])
    return features


def enroll():
    if ENROLLMENT_FROZEN_PATH.exists():
        raise SystemExit(f"v{ENROLLMENT_VERSION} is already enrolled")
    adjusted = U["add_features"](load_features())
    frozen = freeze(*fit_frozen(adjusted), adjusted, False)
    print(json.dumps({k: v for k, v in frozen.items() if k != "supersedes"}, indent=1))


def record(week, now, dry):
    if not ENROLLMENT_FIRST_WEEK <= week <= LAST_WEEK:
        raise SystemExit(
            f"week {week} refused: enrollment v{ENROLLMENT_VERSION} covers Weeks "
            f"{ENROLLMENT_FIRST_WEEK}-{LAST_WEEK} and earlier enrollments are closed to writes"
        )
    features = load_features()
    target = M.week_frame(features, week)
    if target.empty:
        raise SystemExit(f"no {SEASON} week {week} games in the feature table")
    refused = []
    eligible = []
    for row in target.itertuples():
        if pd.notna(row.result):
            refused.append({"game_id": row.game_id, "reason": "outcome_present"})
        elif now >= row.deadline:
            refused.append({"game_id": row.game_id, "reason": "past_deadline"})
        elif pd.isna(row.spread_line):
            refused.append({"game_id": row.game_id, "reason": "no_line"})
        else:
            eligible.append(row.game_id)
    if not eligible:
        print(json.dumps({"week": week, "logged": [], "refused": refused}, indent=1))
        return
    U["SNAP_FILE"] = M.current_season_snaps(week)
    adjusted, training_frame = with_frozen_history(U["add_features"](features))
    table, digest, fit_max = fit_frozen(adjusted)
    frozen = freeze(table, digest, fit_max, adjusted, dry)
    digest = frozen["arm_coefficients_2026_sha256"]
    prior, tg = prior_provenance(features)
    arm = score_arm(adjusted, week, FULL + ARM_COLUMNS)
    base = score_arm(adjusted[list(features.columns)], week, FULL)
    folder, served_preds, pool = served_frames(week)
    recorded = pd.Timestamp(datetime.now(UTC))
    meta = target.set_index("game_id")
    adj = adjusted.set_index("game_id")
    rows = []
    for game_id in eligible:
        if recorded >= meta.loc[game_id, "deadline"]:
            refused.append({"game_id": game_id, "reason": "past_deadline_at_write"})
            continue
        p_b = float(arm.loc[game_id, "home_cover_probability"])
        p_0 = float(base.loc[game_id, "home_cover_probability"])
        row = {
            "game_id": game_id,
            "enrollment_version": ENROLLMENT_VERSION,
            "season": SEASON,
            "week": week,
            "kickoff": meta.loc[game_id, "kickoff"].isoformat(),
            "deadline": meta.loc[game_id, "deadline"].isoformat(),
            "recorded_at_utc": recorded.isoformat(),
            "line": float(arm.loc[game_id, "spread_line"]),
            "arm_home_cover_probability": p_b,
            "arm_side": M.side_of(p_b),
            "base_home_cover_probability": p_0,
            "base_side": M.side_of(p_0),
            "diff_dc_off_ovr": None
            if pd.isna(adj.loc[game_id, ARM_COLUMNS[0]])
            else float(adj.loc[game_id, ARM_COLUMNS[0]]),
            "diff_dc_def_ovr": None
            if pd.isna(adj.loc[game_id, ARM_COLUMNS[1]])
            else float(adj.loc[game_id, ARM_COLUMNS[1]]),
            "home_prior_game_order": None
            if pd.isna(prior["home"].loc[game_id])
            else int(prior["home"].loc[game_id]),
            "away_prior_game_order": None
            if pd.isna(prior["away"].loc[game_id])
            else int(prior["away"].loc[game_id]),
        }
        if served_preds is not None and game_id in served_preds.index:
            sp = float(served_preds.loc[game_id, "home_cover_probability"])
            row["served_model_home_cover_probability"] = sp
            row["served_model_side"] = M.side_of(sp)
            row["served_line"] = float(served_preds.loc[game_id, "spread_line"])
        if pool is not None and game_id in pool.index:
            row["served_pool_side"] = str(pool.loc[game_id, "pool_side"])
            row["served_pool_pick_probability"] = float(pool.loc[game_id, "pick_probability"])
        rows.append(row)
    payload = {
        "schema": "draftcap_forward_log/2",
        "enrollment_version": ENROLLMENT_VERSION,
        "enrollment_first_week": ENROLLMENT_FIRST_WEEK,
        "arm": ARM,
        "season": SEASON,
        "week": week,
        "recorded_at_utc": recorded.isoformat(),
        "script_sha256": M.sha256_file(__file__),
        "feature_table_sha256": M.sha256_file(u3.FEATURES),
        "raw_snapshot": latest_snapshot(ROOT / "data" / "raw").snapshot_id,
        "snap_file": str(U["SNAP_FILE"]),
        "latest_snap_order": int(tg["prior_order"].max()),
        "frozen_version": frozen["enrollment_version"],
        "frozen_file": ENROLLMENT_FROZEN_PATH.name,
        "frozen_sha256": M.sha256_file(ENROLLMENT_FROZEN_PATH)
        if ENROLLMENT_FROZEN_PATH.exists()
        else None,
        "arm_coefficients_2026_sha256": digest,
        "arm_coefficients_fit_max_season": fit_max,
        "training_frame": training_frame,
        "served_forecast_dir": None if folder is None else folder.name,
        "refused": refused,
        "rows": rows,
    }
    if dry or not rows:
        print(
            json.dumps(
                {
                    "dry": dry,
                    "week": week,
                    "refused": refused,
                    "payload": {k: v for k, v in payload.items() if k != "rows"},
                    "rows": rows,
                },
                indent=1,
                default=str,
            )
        )
        return
    ENROLLMENT_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = recorded.strftime("%Y%m%dT%H%M%SZ")
    path = ENROLLMENT_RUNS_DIR / f"{SEASON}-week-{week:02d}-v{ENROLLMENT_VERSION}-{stamp}.json"
    with open(path, "x") as handle:
        handle.write(json.dumps(payload, indent=1, default=str))
    print(
        json.dumps(
            {"path": str(path), "logged": [r["game_id"] for r in rows], "refused": refused},
            indent=1,
        )
    )


def status():
    out = {}
    for path, payload in run_payloads():
        out.setdefault(payload_version(payload), {}).setdefault(payload["week"], []).append(
            path.relative_to(RUNS_DIR).as_posix()
        )
    frozen = {
        version: {"file": path.name, "sha256": M.sha256_file(path) if path.exists() else None}
        for version, path in (*SUPERSEDED, (ENROLLMENT_VERSION, ENROLLMENT_FROZEN_PATH))
    }
    print(
        json.dumps(
            {
                "frozen": frozen,
                "open_enrollment": ENROLLMENT_VERSION,
                "looks": len(SUPERSEDED) + 1,
                "runs_by_enrollment": out,
                "pooling": "enrollments are reported and scored separately, never pooled silently",
            },
            indent=1,
        )
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Forward log of MOD-23 unit-10 arm B starter draft capital beside the "
            "same-pipeline base"
        )
    )
    parser.add_argument("--week", type=int, default=None)
    parser.add_argument("--status", action="store_true")
    parser.add_argument(
        "--enroll",
        action="store_true",
        help="freeze the open enrollment and its training rows; writes no run",
    )
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    if args.status:
        status()
        return
    if args.enroll:
        enroll()
        return
    now = pd.Timestamp(datetime.now(UTC))
    week = args.week
    if week is None:
        features = pd.read_parquet(u3.FEATURES, columns=["season", "week", "kickoff"])
        sub = features.loc[
            features["season"].eq(SEASON)
            & features["week"].between(ENROLLMENT_FIRST_WEEK, LAST_WEEK)
        ]
        upcoming = sub.loc[pd.to_datetime(sub["kickoff"], utc=True).gt(now)]
        if upcoming.empty:
            print("no upcoming 2026 week in range")
            return
        week = int(upcoming["week"].min())
    record(week, now, args.dry)


if __name__ == "__main__":
    main()
