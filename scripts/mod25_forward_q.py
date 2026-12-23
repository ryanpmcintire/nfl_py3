import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mod24_forward_log as fl
import mod25_pipeline as mp

import nfl_ats.margin as mg
from nfl_ats.cli_commands.prediction import (
    MarginPredictRequest,
    _key_line_policy,
    _served_discrete_push_read,
    _served_home_side_offsets,
    _with_discrete_fallback,
)
from nfl_ats.constants import DEFAULT_MIN_TRAIN_GAMES, FEATURE_SETS
from nfl_ats.outcomes import score_outcome_week

ROOT = mp.REPO
OUT_DIR = ROOT / "artifacts" / "mod25_forward"
FROZEN_DIR = OUT_DIR / "frozen"
RUNS_DIR = OUT_DIR / "runs"
FROZEN_JSON = FROZEN_DIR / "frozen.json"
STUDENT_NPZ = FROZEN_DIR / "student_ridge_nomkt.npz"
FEATURES = fl.u3.FEATURES
SEASON = fl.SEASON
SET_NAME = fl.u3.SET_NAME
PROFILE = fl.u3.PROFILE
MARKET_ROOT = ROOT / "data" / "market" / "raw"
MARKET_FIRST_STAMP = "20260901"
STUDENT_ALPHA = 1.0
STUDENT_ARM = "ridge_nomkt"
LAST_TRAIN_SEASON = 2025
FULL_COLS, NOMKT_COLS = mp.v2_cols()
BASE_COLS = tuple(FULL_COLS)
LOOK_FAMILY = "MOD-25 distilled-student q forward log"
V1 = "v1"
V2 = "v2"
V2_FIRST_WEEK = 14
FROZEN_V2_JSON = FROZEN_DIR / f"frozen_{V2}.json"
STUDENT_V2_NPZ = FROZEN_DIR / f"student_ridge_nomkt_{V2}.npz"
RUNS_V2_DIR = RUNS_DIR / V2
V1_NOTE_JSON = FROZEN_DIR / f"{V1}_rerelease_note.json"
V2_HOLD_JSON = FROZEN_DIR / f"{V2}_hold_note.json"
V2_WITHDRAWN_JSON = FROZEN_DIR / f"{V2}_withdrawn.json"
V1_SUPERSEDED_GLOB = f"{V1}_rerelease_note_superseded_*.json"
RAW_ROOT = ROOT / "data" / "raw"
RERELEASE_SNAPSHOT = "20261201T220310Z"
PRIOR_SNAPSHOT = "20261124T172027Z"
RERELEASE_FIRST_WEEK = 13
INPUT_ORIGINAL = "original_inputs"
INPUT_RERELEASED = "rereleased_inputs"
INPUT_RESTORED = "restored_inputs"
INPUT_ROSTER = "roster_refilled_inputs"
INPUT_UNRECOGNISED = "unrecognised_inputs"
ROSTER_PRIOR_SNAPSHOT = "20261211T111619Z"
ROSTER_FIRST_SNAPSHOT = "20261211T141549Z"
ROSTER_REASON = (
    f"nflverse filled and corrected pfr_id across weekly_rosters, first seen in player snapshot "
    f"{ROSTER_FIRST_SNAPSHOT} (last earlier pull {ROSTER_PRIOR_SNAPSHOT}). The id joins snap "
    f"counts to players over all seasons at once, so a few past lineup values moved while "
    f"team_stats stayed on the restored history. Measured 2026-12-23 against a rebuild on the "
    f"earlier ids: 8 of 4,431 past games moved, 0 Week 16 sides changed and the largest Week 16 "
    f"probability move was 1.0e-4. The {V1} frozen numbers and student file are unchanged. The "
    f"guard is as strict as before: any bit-level change to a digest column on a 2009-"
    f"{LAST_TRAIN_SEASON} regular-season row refuses the {V1} write. Rows written from this "
    f"acceptance on are tagged {INPUT_ROSTER} and reported as their own group; earlier rows keep "
    f"their tags."
)
RESTORE_REASON = (
    f"The ingest now carries completed seasons of team_stats from the last raw snapshot before "
    f"the 2026-12-01 nflverse re-release (history carried from {PRIOR_SNAPSHOT}), so 2009-2025 "
    f"rows are back on the EPA values the {V1} numbers were frozen on (2026-10-02), and "
    f"_debut_qb_fill breaks dropback ties on player_id with a stable sort, so a rebuild no "
    f"longer reorders tied team-games. The {V1} guard baseline is re-taken on this repaired "
    f"table. The earlier baseline was taken on the mixed-scale table (history re-released, 2026 "
    f"on the earlier model) and is kept unchanged as the superseded copy. The guard is as strict "
    f"as before: any bit-level change to a digest column on a 2009-{LAST_TRAIN_SEASON} regular-"
    f"season row refuses the {V1} write. Rows written from the re-release through the restore "
    f"stay on disk, tagged {INPUT_RERELEASED}; rows written from the restore on are tagged "
    f"{INPUT_RESTORED} because the run's historical digest equals this baseline."
)
V2_WITHDRAW_REASON = (
    f"Withdrawn by the orchestrator before any Week {V2_FIRST_WEEK} kickoff and never scored. "
    f"{V2} was frozen on the mixed-scale table (2009-{LAST_TRAIN_SEASON} team_stats on the "
    f"re-modelled EPA, 2026 rows on the earlier model). The ingest now restores the "
    f"pre-re-release history, so the {V1} frozen numbers again meet the inputs they were fit "
    f"on and {V2} has no remaining purpose. frozen_{V2}.json, its student file and its one Week "
    f"{V2_FIRST_WEEK} run stay on disk unchanged; {V2} is not a look in the {LOOK_FAMILY} family "
    f"and its rows are never scored or pooled."
)
DIGEST_COLS = tuple(sorted(set(FULL_COLS) | set(NOMKT_COLS) | {"spread_line", "ats_margin"}))
RERELEASE_REASON = (
    f"nflverse re-released team_stats in raw snapshot {RERELEASE_SNAPSHOT} with re-modelled passing, receiving "  # noqa: E501
    f"and rushing EPA for every 2009-2025 team-game (last earlier raw snapshot {PRIOR_SNAPSHOT}). The {V1} real "  # noqa: E501
    f"z-score statistics and w, qbar, bbar were fit on the earlier values, so {V1} rows from Week "
    f"{RERELEASE_FIRST_WEEK} on are scored on re-released inputs; they are kept, tagged and never rewritten."  # noqa: E501
)
V2_REASON = (
    f"{V2} refits the declared {V1} recipe (synthetic student, real z-score statistics from regular seasons "  # noqa: E501
    f"through {LAST_TRAIN_SEASON}, w qbar bbar captured from the Week 1 fit through {LAST_TRAIN_SEASON}) on the "  # noqa: E501
    f"re-released table, frozen before the first Week {V2_FIRST_WEEK} kickoff and logged beside {V1} for Weeks "  # noqa: E501
    f"{V2_FIRST_WEEK}-{fl.LAST_WEEK}. {V1} and {V2} rows are scored separately, never pooled silently, and {V2} "  # noqa: E501
    f"is an added look in the {LOOK_FAMILY} family."
)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit_student():
    from sklearn.linear_model import Ridge

    nomkt = NOMKT_COLS
    f = pd.read_parquet(mp.SYN / "features.parquet")
    t = pd.read_parquet(mp.SYN / "truth.parquet")
    syn = f.merge(t[["game_id", "true_em"]], on="game_id", how="inner")
    syn = syn.loc[syn["sidx"].ge(1)].reset_index(drop=True)
    mu, sd = mp.z_stats(syn, nomkt)
    model = Ridge(alpha=STUDENT_ALPHA).fit(
        mp.z_apply(syn, nomkt, mu, sd), syn["true_em"].to_numpy()
    )
    return nomkt, mu, sd, model, len(syn)


def real_rows():
    return mp.real_frame().sort_values(["season", "week", "game_id"]).reset_index(drop=True)


def load_student(path=STUDENT_NPZ):
    z = np.load(path, allow_pickle=False)
    return (
        list(z["cols"]),
        z["coef"],
        float(z["intercept"]),
        z["syn_mu"],
        z["syn_sd"],
        z["real_mu_2026"],
        z["real_sd_2026"],
    )


def distilled_for(frame, cols, coef, intercept, real_mu, real_sd):
    out = np.zeros(len(frame))
    seasons = frame["season"].to_numpy()
    for s in sorted(set(seasons.tolist())):
        m = seasons == s
        if s >= SEASON:
            mu = pd.Series(real_mu, index=cols)
            sd = pd.Series(real_sd, index=cols)
        else:
            prior = frame.loc[frame["season"].lt(s)]
            if len(prior) < 200:
                prior = frame.loc[frame["season"].eq(s)]
            mu, sd = mp.z_stats(prior, cols)
        out[m] = mp.z_apply(frame.loc[m], cols, mu, sd) @ coef + intercept
    return out


def historical_digest(features):
    h = features.loc[
        features["game_type"].eq("REG") & features["season"].le(LAST_TRAIN_SEASON)
    ].sort_values("game_id")
    per = {"game_id": hashlib.sha256("\n".join(h["game_id"].astype(str)).encode()).hexdigest()}
    for c in DIGEST_COLS:
        a = pd.to_numeric(h[c], errors="coerce").to_numpy(float) + 0.0
        a = np.where(np.isnan(a), np.nan, a)
        per[c] = hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    total = hashlib.sha256(json.dumps(per, sort_keys=True).encode()).hexdigest()
    return {
        "seasons_through": LAST_TRAIN_SEASON,
        "rows": len(h),
        "columns": len(DIGEST_COLS),
        "sha256": total,
        "per_column": per,
    }


def digest_refusal(current, enrolled, label):
    if enrolled is None:
        return f"{label}: no enrolled historical feature digest; run --freeze-v2 to record it"
    if current["sha256"] == enrolled["sha256"]:
        return None
    changed = sorted(
        k for k, v in current["per_column"].items() if enrolled["per_column"].get(k) != v
    )
    return f"{label}: historical feature digest {current['sha256']} differs from the enrolled {enrolled['sha256']}; changed columns {changed}"  # noqa: E501


class FrozenTwoStage:
    def __init__(self, base_cols, orig, kw, w, qbar, bbar):
        self.base_cols = list(base_cols)
        self.orig = orig
        self.kw = kw
        self.w = w
        self.qbar = qbar
        self.bbar = bbar

    def get_params(self, deep=True):
        return {
            "base_cols": self.base_cols,
            "orig": self.orig,
            "kw": self.kw,
            "w": self.w,
            "qbar": self.qbar,
            "bbar": self.bbar,
        }

    def fit(self, X, y):
        self.plain = None
        if "distilled_margin" not in X.columns:
            self.plain = self.orig("ridge", 42, ridge_alpha=mp.BASE_ALPHA, **self.kw).fit(
                X, np.asarray(y, dtype=float)
            )
            return self
        self.base = self.orig("ridge", 42, ridge_alpha=mp.BASE_ALPHA, **self.kw).fit(
            X[self.base_cols], np.asarray(y, dtype=float)
        )
        return self

    def predict(self, X):
        if self.plain is not None:
            return self.plain.predict(X)
        b = np.asarray(self.base.predict(X[self.base_cols]), dtype=float)
        q = (X["distilled_margin"] - X["spread_line"]).to_numpy(float)
        return b + self.w * ((q - self.qbar) - (b - self.bbar))


class CapturingTwoStage(mp.TwoStage):
    captured = []  # noqa: RUF012

    def predict(self, X):
        if getattr(self, "plain", None) is not None:
            return self.plain.predict(X)
        return super().predict(X)

    def fit(self, X, y):
        if "distilled_margin" not in X.columns:
            self.plain = self.orig("ridge", 42, ridge_alpha=mp.BASE_ALPHA, **self.kw).fit(
                X, np.asarray(y, dtype=float)
            )
            return self
        self.plain = None
        super().fit(X, y)
        CapturingTwoStage.captured.append(
            {
                "w": self.w,
                "qbar": self.qbar,
                "bbar": self.bbar,
                "max_train_season": int(X["season"].max()),
                "n_train": len(X),
            }
        )
        return self


def patch_estimator(factory):
    full = FULL_COLS
    orig = mg.make_margin_estimator

    def patched(model_name, random_state=42, **kw):
        if model_name == "ridge":
            return factory(
                full, orig, {k: v for k, v in kw.items() if k == "suppressed_indicator_columns"}
            )
        return orig(model_name, random_state, **kw)

    return orig, patched


def request_for(week):
    return MarginPredictRequest(
        features=FEATURES,
        season=SEASON,
        week=week,
        regressor="ridge",
        min_edge=fl.MIN_EDGE,
        min_train_games=DEFAULT_MIN_TRAIN_GAMES,
        feature_profile=PROFILE,
        ridge_alpha=mp.BASE_ALPHA,
        probability_method=fl.PROBABILITY_METHOD,
        line_sweep=False,
    )


def score_week(merged, week, columns, factory):
    request = request_for(week)
    original_set = FEATURE_SETS[SET_NAME]
    original_est = mg.make_margin_estimator
    FEATURE_SETS[SET_NAME] = tuple(columns)
    if factory is not None:
        _, patched = patch_estimator(factory)
        mg.make_margin_estimator = patched
    try:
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
                min_edge=fl.MIN_EDGE,
                min_train_games=DEFAULT_MIN_TRAIN_GAMES,
                feature_profile=PROFILE,
                ridge_alpha=mp.BASE_ALPHA,
                probability_method=fl.PROBABILITY_METHOD,
                center_offsets=center,
                discrete_read=reader,
                discrete_read_log=log,
                key_line_pick_read=_key_line_policy(reader),
            )

        predictions, discrete = _with_discrete_fallback(score, discrete, log)
    finally:
        FEATURE_SETS[SET_NAME] = original_set
        mg.make_margin_estimator = original_est
    return predictions.loc[predictions["method"].eq("market_residual")].set_index(
        "game_id"
    ), discrete is not None


def with_distilled(features, cols, coef, intercept, real_mu, real_sd):
    reg = features["game_type"].eq("REG")
    rows = features.loc[reg].copy()
    rows["gameday"] = pd.to_datetime(rows["gameday"])
    rows = rows.sort_values(["season", "week", "game_id"])
    rows["distilled_margin"] = distilled_for(rows, cols, coef, intercept, real_mu, real_sd)
    return features.merge(rows[["game_id", "distilled_margin"]], on="game_id", how="left")


def cmd_freeze(args):
    if FROZEN_JSON.exists():
        raise SystemExit("already frozen")
    FROZEN_DIR.mkdir(parents=True, exist_ok=True)
    nomkt, mu, sd, model, n_syn = fit_student()
    real = real_rows()
    prior = real.loc[real["season"].le(LAST_TRAIN_SEASON)]
    rmu, rsd = mp.z_stats(prior, nomkt)
    with open(STUDENT_NPZ, "xb") as handle:
        np.savez(
            handle,
            cols=np.array(nomkt),
            coef=model.coef_,
            intercept=np.array(model.intercept_),
            syn_mu=mu.to_numpy(float),
            syn_sd=sd.to_numpy(float),
            real_mu_2026=rmu.to_numpy(float),
            real_sd_2026=rsd.to_numpy(float),
        )
    cols, coef, intercept, _, _, rm, rs = load_student()
    saved = pd.read_parquet(mp.OUT / "real_distilled.parquet")[["game_id", f"{STUDENT_ARM}"]]
    check = real[["game_id", "season"]].copy()
    check["mine"] = distilled_for(real, cols, coef, intercept, rm, rs)
    check = check.merge(saved, on="game_id")
    reproduction = float((check["mine"] - check[STUDENT_ARM]).abs().max())
    features = pd.read_parquet(FEATURES)
    merged = with_distilled(features, cols, coef, intercept, rm, rs)
    full = FULL_COLS
    CapturingTwoStage.captured.clear()
    week1 = 1
    score_week(merged, week1, full + ["distilled_margin", "season"], CapturingTwoStage)  # noqa: RUF005
    fits = CapturingTwoStage.captured
    last = fits[-1]
    spread = {
        k: float(max(f[k] for f in fits) - min(f[k] for f in fits)) for k in ("w", "qbar", "bbar")
    }
    frozen = {
        "schema": "mod25_forward_q/1",
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "student": {
            "arm": STUDENT_ARM,
            "model": "Ridge",
            "alpha": STUDENT_ALPHA,
            "target": "synthetic true expected margin",
            "synthetic_world": f"{mp.VARIANT} scale {mp.SCALE}",
            "synthetic_rows": n_syn,
            "columns": len(cols),
            "file": STUDENT_NPZ.name,
            "sha256": sha256_file(STUDENT_NPZ),
            "reproduces_real_distilled_max_abs_diff": reproduction,
            "standardisation": "synthetic z-score inside the student; real inputs z-scored with the mean and sd of all regular-season real games from strictly earlier seasons, fixed at the 2025-final values for every 2026 game",  # noqa: E501
        },
        "combination": {
            "rule": "predicted_ats_margin = b + w * ((q - qbar) - (b - bbar)), b = base ridge on the served weak_stack columns refit on games before the target week, q = distilled_margin - pool_line",  # noqa: E501
            "w": last["w"],
            "qbar": last["qbar"],
            "bbar": last["bbar"],
            "fitted_through_season": last["max_train_season"],
            "fit_games": last["n_train"],
            "fit_method": "leave-one-season-out base predictions over seasons through 2025, one-term least squares of the ats margin residual",  # noqa: E501
            "capture_calls": len(fits),
            "capture_spread": spread,
            "weight_history_note": "out-of-season weight fell from .69 in 2010 to .19 in 2025 in the v2 grade",  # noqa: E501
        },
        "base_alpha": mp.BASE_ALPHA,
        "probability_method": fl.PROBABILITY_METHOD,
        "feature_table_sha256_at_freeze": sha256_file(FEATURES),
        "script_sha256_at_freeze": sha256_file(__file__),
        "pipeline_script_sha256": sha256_file(mp.__file__),
    }
    with open(FROZEN_JSON, "x") as handle:
        handle.write(json.dumps(frozen, indent=1))
    print(json.dumps(frozen, indent=1))


def raw_snapshot_of_features():
    manifest = FEATURES.with_name(f"{FEATURES.stem}.manifest.json")
    if not manifest.exists():
        return None
    sources = json.loads(manifest.read_text()).get("source_snapshots") or {}
    return (sources.get("source_snapshot") or {}).get("snapshot_id")


def week_of_run(path):
    return int(json.loads(path.read_text())["week"])


def raw_team_stats_history():
    snapshot = raw_snapshot_of_features()
    if snapshot is None:
        return None, None
    manifest = RAW_ROOT / snapshot / "manifest.json"
    if not manifest.exists():
        return snapshot, None
    block = json.loads(manifest.read_text()).get("team_stats_history")
    if block is None:
        return snapshot, None
    keys = (
        "history",
        "baseline_snapshot_id",
        "previous_snapshot_id",
        "completed_seasons",
        "completed_rows",
        "completed_rows_upstream_differs",
        "current_rows_changed",
    )
    return snapshot, {k: block.get(k) for k in keys}


def superseded_v1_notes():
    return sorted(FROZEN_DIR.glob(V1_SUPERSEDED_GLOB))


def input_state_of(digest):
    snapshot, block = raw_team_stats_history()
    note = json.loads(V1_NOTE_JSON.read_text()) if V1_NOTE_JSON.exists() else {}
    baseline = (note.get("historical_feature_digest") or {}).get("sha256")
    states = {}
    for old in (json.loads(p.read_text()) for p in superseded_v1_notes()):
        accepted = old["historical_feature_digest"]["sha256"]
        states[accepted] = old.get("input_state", INPUT_RERELEASED)
    states[baseline] = note.get("input_state", INPUT_RERELEASED)
    state = states.get(digest["sha256"], INPUT_UNRECOGNISED)
    return {
        "input_state": state,
        "raw_snapshot": snapshot,
        "team_stats_history": block,
        "historical_feature_sha256": digest["sha256"],
        "v1_baseline_sha256": baseline,
    }


def rerelease_time():
    return pd.Timestamp(datetime.strptime(RERELEASE_SNAPSHOT, "%Y%m%dT%H%M%SZ"), tz="UTC")


def run_recorded_at(path):
    return pd.Timestamp(json.loads(path.read_text())["recorded_at_utc"])


def replace_json(path, payload):
    tmp = path.with_name(f"{path.stem}.tmp-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}.json")
    with open(tmp, "x") as handle:
        handle.write(json.dumps(payload, indent=1))
    tmp.replace(path)


def cmd_rebaseline_v1():
    if not V1_NOTE_JSON.exists():
        raise SystemExit(f"{V1_NOTE_JSON.name} missing; nothing to re-baseline")
    old_bytes = V1_NOTE_JSON.read_bytes()
    old = json.loads(old_bytes)
    if old.get("input_state") in (INPUT_RESTORED, INPUT_ROSTER):
        raise SystemExit(f"{V1} baseline already re-taken on restored inputs")
    frozen = load_frozen()
    frozen_sha = sha256_file(FROZEN_JSON)
    if (
        frozen_sha != old["frozen_json_sha256"]
        or frozen["student"]["sha256"] != old["student_sha256"]
    ):
        raise SystemExit(f"{V1} frozen files differ from the shas recorded in {V1_NOTE_JSON.name}")
    snapshot, block = raw_team_stats_history()
    if block is None or block.get("history") != "carried_from_baseline":
        raise SystemExit(
            f"raw snapshot {snapshot} does not record completed team_stats seasons carried from "
            f"a baseline; the restored input state is not in effect"
        )
    features = pd.read_parquet(FEATURES)
    digest = historical_digest(features)
    old_digest = old["historical_feature_digest"]
    if digest["sha256"] == old_digest["sha256"]:
        raise SystemExit("current historical digest equals the stored one; nothing to re-take")
    stamp = pd.Timestamp(old["written_at_utc"]).strftime("%Y%m%dT%H%M%SZ")
    superseded = FROZEN_DIR / V1_SUPERSEDED_GLOB.replace("*", stamp)
    with open(superseded, "xb") as handle:
        handle.write(old_bytes)
    if sha256_file(superseded) != hashlib.sha256(old_bytes).hexdigest():
        raise SystemExit(f"{superseded.name} does not reproduce {V1_NOTE_JSON.name}")
    now = pd.Timestamp(datetime.now(UTC))
    cut = rerelease_time()
    rereleased_runs = [
        p.name for p in sorted(RUNS_DIR.glob("*.json")) if cut <= run_recorded_at(p) < now
    ]
    changed = sorted(
        k for k, v in digest["per_column"].items() if old_digest["per_column"].get(k) != v
    )
    note = {
        "schema": "mod25_forward_q/v1_rerelease_note/2",
        "enrollment_version": V1,
        "written_at_utc": now.isoformat(),
        "input_state": INPUT_RESTORED,
        "reason": RESTORE_REASON,
        "rerelease_raw_snapshot": RERELEASE_SNAPSHOT,
        "prior_raw_snapshot": PRIOR_SNAPSHOT,
        "restored_raw_snapshot": snapshot,
        "team_stats_history": block,
        "rereleased_input_run_files": rereleased_runs,
        "rows_rewritten": False,
        "frozen_json_sha256": frozen_sha,
        "student_sha256": frozen["student"]["sha256"],
        "historical_feature_digest": digest,
        "supersedes": {
            "file": superseded.name,
            "sha256": sha256_file(superseded),
            "historical_feature_sha256": old_digest["sha256"],
            "written_at_utc": old["written_at_utc"],
            "columns_differing_from_restored": changed,
        },
        "scoring": (
            f"{V1} canonical rows (latest row per game before its pick deadline) are reported in "
            f"separate groups by input state: {INPUT_ORIGINAL}, {INPUT_RERELEASED} and "
            f"{INPUT_RESTORED}; any pooled read is declared first and counted as a further look "
            f"in the {LOOK_FAMILY} family"
        ),
    }
    replace_json(V1_NOTE_JSON, note)
    print(
        json.dumps(
            {
                "v1_note": str(V1_NOTE_JSON),
                "v1_note_sha256": sha256_file(V1_NOTE_JSON),
                "superseded": note["supersedes"],
                "historical_feature_sha256": digest["sha256"],
                "rereleased_input_run_files": rereleased_runs,
                "restored_raw_snapshot": snapshot,
                "frozen_json_sha256": frozen_sha,
                "student_sha256": frozen["student"]["sha256"],
            },
            indent=1,
        )
    )


def cmd_accept_roster_v1(expected):
    old_bytes = V1_NOTE_JSON.read_bytes()
    old = json.loads(old_bytes)
    if old.get("input_state") != INPUT_RESTORED:
        raise SystemExit(f"{V1} note is on {old.get('input_state')}, not {INPUT_RESTORED}")
    frozen = load_frozen()
    frozen_sha = sha256_file(FROZEN_JSON)
    if (
        frozen_sha != old["frozen_json_sha256"]
        or frozen["student"]["sha256"] != old["student_sha256"]
    ):
        raise SystemExit(f"{V1} frozen files differ from the shas recorded in {V1_NOTE_JSON.name}")
    snapshot, block = raw_team_stats_history()
    if block is None or block.get("history") != "carried_from_baseline":
        raise SystemExit(f"raw snapshot {snapshot} does not carry the restored team_stats history")
    digest = historical_digest(pd.read_parquet(FEATURES))
    old_digest = old["historical_feature_digest"]
    if digest["sha256"] != expected or expected == old_digest["sha256"]:
        raise SystemExit(
            f"roster acceptance refused: current historical digest {digest['sha256']}, named "
            f"digest {expected}, digest in force {old_digest['sha256']}"
        )
    stamp = pd.Timestamp(old["written_at_utc"]).strftime("%Y%m%dT%H%M%SZ")
    superseded = FROZEN_DIR / V1_SUPERSEDED_GLOB.replace("*", stamp)
    with open(superseded, "xb") as handle:
        handle.write(old_bytes)
    changed = sorted(
        k for k, v in digest["per_column"].items() if old_digest["per_column"].get(k) != v
    )
    note = {
        "schema": "mod25_forward_q/v1_rerelease_note/3",
        "enrollment_version": V1,
        "written_at_utc": pd.Timestamp(datetime.now(UTC)).isoformat(),
        "input_state": INPUT_ROSTER,
        "reason": ROSTER_REASON,
        "roster_prior_player_snapshot": ROSTER_PRIOR_SNAPSHOT,
        "roster_first_player_snapshot": ROSTER_FIRST_SNAPSHOT,
        "raw_snapshot": snapshot,
        "team_stats_history": block,
        "rows_rewritten": False,
        "frozen_json_sha256": frozen_sha,
        "student_sha256": frozen["student"]["sha256"],
        "historical_feature_digest": digest,
        "supersedes": {
            "file": superseded.name,
            "sha256": sha256_file(superseded),
            "historical_feature_sha256": old_digest["sha256"],
            "written_at_utc": old["written_at_utc"],
            "columns_differing": changed,
        },
        "scoring": (
            f"{V1} canonical rows are reported in separate groups by input state: "
            f"{INPUT_ORIGINAL}, {INPUT_RERELEASED}, {INPUT_RESTORED} and {INPUT_ROSTER}; any "
            f"pooled read is declared first and counted as a further look in the {LOOK_FAMILY} "
            f"family"
        ),
    }
    replace_json(V1_NOTE_JSON, note)
    shown = {k: v for k, v in note.items() if k != "historical_feature_digest"}
    print(json.dumps({**shown, "historical_feature_sha256": digest["sha256"]}, indent=1))


def v2_withdrawal():
    return json.loads(V2_WITHDRAWN_JSON.read_text()) if V2_WITHDRAWN_JSON.exists() else None


def cmd_withdraw_v2():
    if V2_WITHDRAWN_JSON.exists():
        raise SystemExit(f"{V2_WITHDRAWN_JSON.name} already exists")
    if not FROZEN_V2_JSON.exists():
        raise SystemExit(f"{V2} was never enrolled")
    features = pd.read_parquet(FEATURES, columns=["season", "week", "kickoff"])
    first_kickoff = pd.to_datetime(
        features.loc[features["season"].eq(SEASON) & features["week"].eq(V2_FIRST_WEEK), "kickoff"],
        utc=True,
    ).min()
    now = pd.Timestamp(datetime.now(UTC))
    if pd.isna(first_kickoff) or now >= first_kickoff:
        raise SystemExit(
            f"{V2} withdrawal refused: first Week {V2_FIRST_WEEK} kickoff {first_kickoff} is not "
            f"after {now}"
        )
    runs = [
        {
            "file": f"runs/{V2}/{p.name}",
            "rows": len(json.loads(p.read_text())["rows"]),
            "sha256": sha256_file(p),
        }
        for p in sorted(RUNS_V2_DIR.glob("*.json"))
    ]
    hold = None
    if V2_HOLD_JSON.exists():
        hold = {
            "file": V2_HOLD_JSON.name,
            "sha256": sha256_file(V2_HOLD_JSON),
            "content": json.loads(V2_HOLD_JSON.read_text()),
        }
    record_ = {
        "schema": "mod25_forward_q/v2_withdrawn/1",
        "enrollment_version": V2,
        "status": "withdrawn",
        "withdrawn_at_utc": now.isoformat(),
        "withdrawn_by": "orchestrator",
        "first_week_kickoff_utc": first_kickoff.isoformat(),
        "reason": V2_WITHDRAW_REASON,
        "frozen_v2_sha256": sha256_file(FROZEN_V2_JSON),
        "student_v2_sha256": sha256_file(STUDENT_V2_NPZ),
        "run_files": runs,
        "scored": False,
        "pooled": False,
        "look_family": LOOK_FAMILY,
        "looks_in_family_after_withdrawal": 1,
        "replaces_hold_note": hold,
    }
    with open(V2_WITHDRAWN_JSON, "x") as handle:
        handle.write(json.dumps(record_, indent=1))
    if hold is not None:
        V2_HOLD_JSON.unlink()
    print(json.dumps({k: v for k, v in record_.items() if k != "replaces_hold_note"}, indent=1))


def cmd_freeze_v2():
    if V2_WITHDRAWN_JSON.exists():
        raise SystemExit(f"{V2} is withdrawn; see {V2_WITHDRAWN_JSON.name}")
    for path in (FROZEN_V2_JSON, STUDENT_V2_NPZ, V1_NOTE_JSON):
        if path.exists():
            raise SystemExit(f"{path.name} already exists; {V2} is enrolled once")
    v1 = load_frozen()
    v1_frozen_sha = sha256_file(FROZEN_JSON)
    v1_student_sha = sha256_file(STUDENT_NPZ)
    features = pd.read_parquet(FEATURES)
    features["gameday"] = pd.to_datetime(features["gameday"])
    first_kickoff = pd.to_datetime(
        fl.week_frame(features, V2_FIRST_WEEK)["kickoff"], utc=True
    ).min()
    enrolled_at = pd.Timestamp(datetime.now(UTC))
    if pd.isna(first_kickoff) or enrolled_at >= first_kickoff:
        raise SystemExit(
            f"{V2} enrollment refused: first Week {V2_FIRST_WEEK} kickoff {first_kickoff} is not after {enrolled_at}"  # noqa: E501
        )
    digest = historical_digest(features)
    nomkt, mu, sd, model, n_syn = fit_student()
    v1_cols, v1_coef, v1_intercept, _, _, v1_rm, v1_rs = load_student(STUDENT_NPZ)
    if list(nomkt) != v1_cols:
        raise SystemExit(
            f"student columns differ from {V1}; the declared recipe cannot be reproduced"
        )
    real = real_rows()
    rmu, rsd = mp.z_stats(real.loc[real["season"].le(LAST_TRAIN_SEASON)], nomkt)
    with open(STUDENT_V2_NPZ, "xb") as handle:
        np.savez(
            handle,
            cols=np.array(nomkt),
            coef=model.coef_,
            intercept=np.array(model.intercept_),
            syn_mu=mu.to_numpy(float),
            syn_sd=sd.to_numpy(float),
            real_mu_2026=rmu.to_numpy(float),
            real_sd_2026=rsd.to_numpy(float),
        )
    cols, coef, intercept, _, _, rm, rs = load_student(STUDENT_V2_NPZ)
    saved = pd.read_parquet(mp.OUT / "real_distilled.parquet")[["game_id", STUDENT_ARM]]
    check = real[["game_id"]].copy()
    check["mine"] = distilled_for(real, cols, coef, intercept, rm, rs)
    check = check.merge(saved, on="game_id")
    merged = with_distilled(features, cols, coef, intercept, rm, rs)
    CapturingTwoStage.captured.clear()
    score_week(merged, 1, FULL_COLS + ["distilled_margin", "season"], CapturingTwoStage)  # noqa: RUF005
    fits = list(CapturingTwoStage.captured)
    last = fits[-1]
    if last["max_train_season"] > LAST_TRAIN_SEASON:
        raise SystemExit(
            f"combination capture trained through {last['max_train_season']}, beyond {LAST_TRAIN_SEASON}"  # noqa: E501
        )
    spread = {
        k: float(max(f[k] for f in fits) - min(f[k] for f in fits)) for k in ("w", "qbar", "bbar")
    }
    frozen = {
        "schema": "mod25_forward_q/2",
        "enrollment_version": V2,
        "first_week": V2_FIRST_WEEK,
        "last_week": fl.LAST_WEEK,
        "logged_alongside": V1,
        "look_family": LOOK_FAMILY,
        "added_look": True,
        "reason": V2_REASON,
        "rerelease_raw_snapshot": RERELEASE_SNAPSHOT,
        "raw_snapshot_for_fit": raw_snapshot_of_features(),
        "frozen_at_utc": enrolled_at.isoformat(),
        "first_week_kickoff_utc": first_kickoff.isoformat(),
        "student": {
            **{
                k: v1["student"][k]
                for k in ("arm", "model", "alpha", "target", "synthetic_world", "standardisation")
            },
            "synthetic_rows": n_syn,
            "columns": len(cols),
            "file": STUDENT_V2_NPZ.name,
            "sha256": sha256_file(STUDENT_V2_NPZ),
            "refit_coef_max_abs_diff_vs_v1": float(np.abs(coef - v1_coef).max()),
            "refit_intercept_abs_diff_vs_v1": abs(intercept - v1_intercept),
            "real_mu_max_abs_diff_vs_v1": float(np.abs(rm - v1_rm).max()),
            "real_sd_max_abs_diff_vs_v1": float(np.abs(rs - v1_rs).max()),
            "real_distilled_max_abs_diff_vs_v1_era_file": float(
                (check["mine"] - check[STUDENT_ARM]).abs().max()
            ),
        },
        "combination": {
            "rule": v1["combination"]["rule"],
            "w": last["w"],
            "qbar": last["qbar"],
            "bbar": last["bbar"],
            "fitted_through_season": last["max_train_season"],
            "fit_games": last["n_train"],
            "fit_method": v1["combination"]["fit_method"],
            "capture_calls": len(fits),
            "capture_spread": spread,
            "v1_w_qbar_bbar": [v1["combination"][k] for k in ("w", "qbar", "bbar")],
        },
        "base_alpha": mp.BASE_ALPHA,
        "probability_method": fl.PROBABILITY_METHOD,
        "historical_feature_digest": digest,
        "feature_table_sha256_at_freeze": sha256_file(FEATURES),
        "script_sha256_at_freeze": sha256_file(__file__),
        "pipeline_script_sha256": sha256_file(mp.__file__),
        "v1_frozen_json_sha256": v1_frozen_sha,
        "v1_student_sha256": v1_student_sha,
    }
    note = {
        "schema": "mod25_forward_q/v1_rerelease_note/1",
        "enrollment_version": V1,
        "written_at_utc": enrolled_at.isoformat(),
        "reason": RERELEASE_REASON,
        "rerelease_raw_snapshot": RERELEASE_SNAPSHOT,
        "prior_raw_snapshot": PRIOR_SNAPSHOT,
        "tagged_from_week": RERELEASE_FIRST_WEEK,
        "affected_run_files": [
            p.name
            for p in sorted(RUNS_DIR.glob("*.json"))
            if week_of_run(p) >= RERELEASE_FIRST_WEEK
        ],
        "rows_rewritten": False,
        "frozen_json_sha256": v1_frozen_sha,
        "student_sha256": v1_student_sha,
        "historical_feature_digest": digest,
        "scoring": f"{V1} Weeks 4-{RERELEASE_FIRST_WEEK - 1}, {V1} Weeks {RERELEASE_FIRST_WEEK}-{fl.LAST_WEEK} (re-released inputs) and {V2} Weeks {V2_FIRST_WEEK}-{fl.LAST_WEEK} are reported as separate rows of the {LOOK_FAMILY} family",  # noqa: E501
    }
    with open(FROZEN_V2_JSON, "x") as handle:
        handle.write(json.dumps(frozen, indent=1))
    with open(V1_NOTE_JSON, "x") as handle:
        handle.write(json.dumps(note, indent=1))
    print(
        json.dumps(
            {
                "frozen_v2": str(FROZEN_V2_JSON),
                "frozen_v2_sha256": sha256_file(FROZEN_V2_JSON),
                "student_v2_sha256": frozen["student"]["sha256"],
                "v1_frozen_json_sha256": sha256_file(FROZEN_JSON),
                "v1_note": str(V1_NOTE_JSON),
                "student": frozen["student"],
                "combination": frozen["combination"],
                "digest_sha256": digest["sha256"],
                "raw_snapshot_for_fit": frozen["raw_snapshot_for_fit"],
                "affected_run_files": note["affected_run_files"],
            },
            indent=1,
        )
    )


def load_frozen():
    frozen = json.loads(FROZEN_JSON.read_text())
    if sha256_file(STUDENT_NPZ) != frozen["student"]["sha256"]:
        raise SystemExit("student file hash differs from the frozen record")
    return frozen


def load_enrollment(version):
    if version == V1:
        guard = (
            json.loads(V1_NOTE_JSON.read_text())["historical_feature_digest"]
            if V1_NOTE_JSON.exists()
            else None
        )
        return load_frozen(), load_student(STUDENT_NPZ), guard, FROZEN_JSON, RUNS_DIR
    if V2_WITHDRAWN_JSON.exists():
        raise SystemExit(f"{V2} is withdrawn; no {V2} rows are written ({V2_WITHDRAWN_JSON.name})")
    frozen = json.loads(FROZEN_V2_JSON.read_text())
    if sha256_file(STUDENT_V2_NPZ) != frozen["student"]["sha256"]:
        raise SystemExit(f"{V2} student file hash differs from the frozen record")
    return (
        frozen,
        load_student(STUDENT_V2_NPZ),
        frozen["historical_feature_digest"],
        FROZEN_V2_JSON,
        RUNS_V2_DIR,
    )


def market_frame(since_stamp=MARKET_FIRST_STAMP):
    parts = []
    for folder in sorted(MARKET_ROOT.iterdir()):
        if not folder.is_dir() or folder.name < since_stamp or folder.name.endswith("private"):
            continue
        quotes = folder / "quotes.parquet"
        if not quotes.exists():
            continue
        q = pd.read_parquet(
            quotes,
            columns=[
                "observed_at_utc",
                "nflverse_game_id",
                "market",
                "outcome_side",
                "line",
                "bookmaker_key",
            ],
        )
        q = q.loc[
            q["market"].eq("spreads") & q["outcome_side"].eq("HOME") & q["nflverse_game_id"].notna()
        ]
        if not q.empty:
            parts.append(q)
    if not parts:
        return pd.DataFrame(columns=["game_id", "observed_at_utc", "market_line"])
    q = pd.concat(parts, ignore_index=True)
    q["observed_at_utc"] = pd.to_datetime(q["observed_at_utc"], utc=True)
    q["market_line"] = -q["line"].astype(float)
    g = q.groupby(["nflverse_game_id", "observed_at_utc"])["market_line"].median().reset_index()
    return g.rename(columns={"nflverse_game_id": "game_id"})


def market_as_of(market, game_id, before):
    g = market.loc[market["game_id"].eq(game_id) & market["observed_at_utc"].lt(before)]
    if g.empty:
        return None, None
    last = g.sort_values("observed_at_utc").iloc[-1]
    return float(last["market_line"]), last["observed_at_utc"].isoformat()


def side_of(p):
    return fl.side_of(p)


def write_enrollment(version, plan, week, ctx):
    if version != V1:
        raise SystemExit(f"{version} writes are refused; {V1} is the only enrollment")
    frozen, student, frozen_path, runs_dir, merged = plan  # noqa: RUF059
    c = frozen["combination"]

    def factory(base_cols, orig, kw):
        return FrozenTwoStage(base_cols, orig, kw, c["w"], c["qbar"], c["bbar"])

    comb_pred, comb_discrete = score_week(
        merged,
        week,
        [*FULL_COLS, "distilled_margin", "season"],
        factory,
    )
    base_pred = ctx["base_pred"]
    served = ctx["served"]
    refused = list(ctx["refused"])
    recorded = pd.Timestamp(datetime.now(UTC))
    tgt = ctx["target"].set_index("game_id")
    feat_idx = merged.set_index("game_id")
    state = ctx["inputs"]["input_state"]
    tags = {
        "enrollment_version": version,
        "input_state": state,
        "scored_on_rereleased_inputs": state == INPUT_RERELEASED,
    }
    rows = []
    for game_id in ctx["eligible"]:
        meta = tgt.loc[game_id]
        if recorded >= meta["deadline"]:
            refused.append({"game_id": game_id, "reason": "past_deadline_at_write"})
            continue
        pool_line = float(meta["spread_line"])
        dm = float(feat_idx.loc[game_id, "distilled_margin"])
        bp = float(base_pred.loc[game_id, "home_cover_probability"])
        cp = float(comb_pred.loc[game_id, "home_cover_probability"])
        mline, mseen = market_as_of(ctx["market"], game_id, recorded)
        row = {
            "game_id": game_id,
            "season": SEASON,
            "week": week,
            "kickoff": meta["kickoff"].isoformat(),
            "deadline": meta["deadline"].isoformat(),
            "recorded_at_utc": recorded.isoformat(),
            "pool_line": pool_line,
            "market_line": mline,
            "market_line_observed_at_utc": mseen,
            "distilled_margin": dm,
            "q": dm - pool_line,
            "base_home_cover_probability": bp,
            "base_side": side_of(bp),
            "combined_home_cover_probability": cp,
            "combined_side": side_of(cp),
            "q_side": "HOME" if dm - pool_line > 0 else ("AWAY" if dm - pool_line < 0 else "PASS"),
            **tags,
        }
        if served is not None and game_id in served.index:
            sp = float(served.loc[game_id, "home_cover_probability"])
            row["raw_home_cover_probability"] = sp
            row["raw_side"] = side_of(sp)
        rows.append(row)
    if not rows:
        return {"enrollment_version": version, "logged": [], "refused": refused}
    payload = {
        "schema": "mod25_forward_q/1" if version == V1 else "mod25_forward_q/2",
        **tags,
        "season": SEASON,
        "week": week,
        "recorded_at_utc": recorded.isoformat(),
        "hashes": {
            "script_sha256": sha256_file(__file__),
            "frozen_json_sha256": sha256_file(frozen_path),
            "student_sha256": frozen["student"]["sha256"],
            "feature_table_sha256": sha256_file(FEATURES),
            "historical_feature_sha256": ctx["digest"]["sha256"],
        },
        "frozen_w": c["w"],
        "discrete_lattice_read": {"base": ctx["base_discrete"], "combined": comb_discrete},
        "served_forecast_dir": None if ctx["folder"] is None else ctx["folder"].name,
        "refused": refused,
        "inputs": ctx["inputs"],
        "v1_note": {"file": V1_NOTE_JSON.name, "sha256": sha256_file(V1_NOTE_JSON)},
        "rows": rows,
    }
    if tags["scored_on_rereleased_inputs"]:
        payload["rerelease_raw_snapshot"] = RERELEASE_SNAPSHOT
    if state == INPUT_ROSTER:
        payload["roster_first_player_snapshot"] = ROSTER_FIRST_SNAPSHOT
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = recorded.strftime("%Y%m%dT%H%M%SZ")
    infix = "" if version == V1 else f"{V2}-"
    path = runs_dir / f"{SEASON}-week-{week:02d}-{infix}{stamp}.json"
    with open(path, "x") as handle:
        handle.write(json.dumps(payload, indent=1, default=str))
    return {
        "enrollment_version": version,
        "path": str(path),
        "logged": [r["game_id"] for r in rows],
        "refused": refused,
    }


def record(week, now):
    features = pd.read_parquet(FEATURES)
    features["gameday"] = pd.to_datetime(features["gameday"])
    target = fl.week_frame(features, week)
    if target.empty:
        raise SystemExit(f"no {SEASON} week {week} games in the feature table")
    refused = []
    eligible = []
    for row in target.itertuples():
        if pd.notna(row.result):
            refused.append({"game_id": row.game_id, "reason": "outcome_present"})
        elif now >= row.deadline:
            refused.append({"game_id": row.game_id, "reason": "past_deadline"})
        else:
            eligible.append(row.game_id)
    if not eligible:
        print(json.dumps({"week": week, "logged": [], "refused": refused}, indent=1))
        return
    digest = historical_digest(features)
    inputs = input_state_of(digest)
    versions = [V1] + ([V2] if week >= V2_FIRST_WEEK else [])
    plans = {}
    blocked = []
    held = []
    for version in versions:
        if version == V2 and V2_WITHDRAWN_JSON.exists():
            held.append(f"{V2}: withdrawn, no {V2} rows written; see {V2_WITHDRAWN_JSON.name}")
            continue
        if version == V2 and V2_HOLD_JSON.exists():
            held.append(f"{V2}: on hold, no {V2} rows written; see {V2_HOLD_JSON.name}")
            continue
        if version == V2 and not FROZEN_V2_JSON.exists():
            blocked.append(
                f"{V2}: not enrolled; run --freeze-v2 before the first Week {V2_FIRST_WEEK} kickoff"
            )
            continue
        frozen, student, guard, frozen_path, runs_dir = load_enrollment(version)
        why = digest_refusal(digest, guard, version)
        if why:
            blocked.append(why)
            continue
        cols, coef, intercept, _, _, rm, rs = student
        plans[version] = (
            frozen,
            student,
            frozen_path,
            runs_dir,
            with_distilled(features, cols, coef, intercept, rm, rs),
        )
    written = []
    if plans:
        first = next(iter(plans.values()))
        base_pred, base_discrete = score_week(first[4], week, list(BASE_COLS), None)
        folder, served = fl.served_forecast(week)
        ctx = {
            "base_pred": base_pred,
            "base_discrete": base_discrete,
            "folder": folder,
            "served": served.set_index("game_id") if served is not None else None,
            "market": market_frame(),
            "target": target,
            "eligible": eligible,
            "refused": refused,
            "digest": digest,
            "inputs": inputs,
        }
        for version, plan in plans.items():
            written.append(write_enrollment(version, plan, week, ctx))
    print(
        json.dumps(
            {
                "week": week,
                "input_state": inputs["input_state"],
                "historical_feature_sha256": digest["sha256"],
                "written": written,
                "skipped_enrollments": held,
                "refused_enrollments": blocked,
            },
            indent=1,
        )
    )
    if blocked:
        raise SystemExit("write refused: " + " | ".join(blocked))


def rereleased_run_files():
    names = set()
    for path in [V1_NOTE_JSON, *superseded_v1_notes()]:
        if path.exists():
            note = json.loads(path.read_text())
            names.update(note.get("affected_run_files", []))
            names.update(note.get("rereleased_input_run_files", []))
    return names


def run_input_state(payload, name, rereleased):
    if "input_state" in payload:
        return payload["input_state"]
    if payload.get("scored_on_rereleased_inputs") or name in rereleased:
        return INPUT_RERELEASED
    return INPUT_ORIGINAL


def canonical_rows(runs_dir=RUNS_DIR):
    rereleased = rereleased_run_files()
    log = []
    for path in sorted(runs_dir.glob("*.json")):
        payload = json.loads(path.read_text())
        version = payload.get("enrollment_version", V1)
        state = run_input_state(payload, path.name, rereleased)
        for row in payload["rows"]:
            log.append(
                {
                    **row,
                    "run_file": path.name,
                    "enrollment_version": version,
                    "input_state": state,
                    "scored_on_rereleased_inputs": state == INPUT_RERELEASED,
                }
            )
    if not log:
        return pd.DataFrame(), 0
    df = pd.DataFrame(log)
    df["recorded_at_utc"] = pd.to_datetime(df["recorded_at_utc"], utc=True)
    df["kickoff"] = pd.to_datetime(df["kickoff"], utc=True)
    df["deadline"] = pd.to_datetime(df["deadline"], utc=True)
    df = df.loc[df["recorded_at_utc"].lt(df["deadline"])]
    canon = df.sort_values("recorded_at_utc").groupby("game_id").tail(1)
    return canon, len(df)


def mean_ci(values):
    v = np.asarray(values, float)
    if len(v) == 0:
        return {"n": 0}
    return {
        "n": len(v),
        "mean": float(v.mean()),
        "share_toward": float((v > 0).mean()),
        "share_away": float((v < 0).mean()),
    }


def line_values(canon, market, now):
    values = {"q_side": [], "base_side": [], "combined_side": []}
    for row in canon.itertuples():
        if row.kickoff > now:
            continue
        close, _ = market_as_of(market, row.game_id, row.kickoff)
        if close is None:
            continue
        move = close - row.pool_line
        for key, side in (
            ("q_side", row.q_side),
            ("base_side", row.base_side),
            ("combined_side", row.combined_side),
        ):
            if side in ("HOME", "AWAY"):
                values[key].append(move if side == "HOME" else -move)
    return {k: mean_ci(v) for k, v in values.items()}


def status():
    features = pd.read_parquet(FEATURES)
    digest = historical_digest(features)
    inputs = input_state_of(digest)
    withdrawal = v2_withdrawal()
    v2_live = FROZEN_V2_JSON.exists() and withdrawal is None
    canon_v1, n_v1 = canonical_rows(RUNS_DIR)
    canon_v2, n_v2 = canonical_rows(RUNS_V2_DIR) if v2_live else (pd.DataFrame(), 0)
    now = pd.Timestamp(datetime.now(UTC))
    coverage = []
    for week in range(fl.FIRST_WEEK, fl.LAST_WEEK + 1):
        sub = features.loc[features["season"].eq(SEASON) & features["week"].eq(week)]
        if sub.empty:
            coverage.append({"week": week, "games": 0})
            continue
        entry = {
            "week": week,
            "games": len(sub),
            "already_kicked_off": int(pd.to_datetime(sub["kickoff"], utc=True).le(now).sum()),
        }
        versions = ((V1, canon_v1), (V2, canon_v2)) if v2_live else ((V1, canon_v1),)
        for version, canon in versions:
            entry[f"logged_games_{version}"] = (
                0 if canon.empty else int(canon["week"].eq(week).sum())
            )
        coverage.append(entry)
    groups = {}
    if not canon_v1.empty:
        for state in (
            INPUT_ORIGINAL,
            INPUT_RERELEASED,
            INPUT_RESTORED,
            INPUT_ROSTER,
            INPUT_UNRECOGNISED,
        ):
            sub = canon_v1.loc[canon_v1["input_state"].eq(state)]
            if not sub.empty:
                groups[f"{V1}_{state}"] = sub
    if v2_live and not canon_v2.empty:
        groups[f"{V2}_weeks_{V2_FIRST_WEEK}_{fl.LAST_WEEK}"] = canon_v2
    v1_note = json.loads(V1_NOTE_JSON.read_text()) if V1_NOTE_JSON.exists() else {}
    enrollments = {
        V1: {
            "status": "enrolled",
            "frozen_sha256": sha256_file(FROZEN_JSON),
            "student_sha256": sha256_file(STUDENT_NPZ),
            "first_week": fl.FIRST_WEEK,
            "note": V1_NOTE_JSON.name if V1_NOTE_JSON.exists() else None,
            "note_input_state": v1_note.get("input_state"),
            "guard_vs_baseline": digest_refusal(
                digest, v1_note.get("historical_feature_digest"), V1
            )
            or "pass",
            "guard_vs_superseded_baselines": {
                p.name: digest_refusal(
                    digest, json.loads(p.read_text())["historical_feature_digest"], V1
                )
                or "pass"
                for p in superseded_v1_notes()
            },
        }
    }
    if FROZEN_V2_JSON.exists():
        entry = {
            "status": "withdrawn"
            if withdrawal is not None
            else ("on_hold" if V2_HOLD_JSON.exists() else "enrolled"),
            "frozen_sha256": sha256_file(FROZEN_V2_JSON),
            "student_sha256": sha256_file(STUDENT_V2_NPZ),
            "first_week": V2_FIRST_WEEK,
        }
        if withdrawal is not None:
            entry["withdrawn_at_utc"] = withdrawal["withdrawn_at_utc"]
            entry["run_files_never_scored"] = withdrawal["run_files"]
        enrollments[V2] = entry
    logged = {V1: n_v1}
    if v2_live:
        logged[V2] = n_v2
    out = {
        "look_family": LOOK_FAMILY,
        "looks_in_family": sum(1 for e in enrollments.values() if e["status"] != "withdrawn"),
        "pooling": (
            f"{V1} canonical rows are reported in separate groups by input state; any pooled "
            f"read must be declared and counted as a further look"
        ),
        "current_inputs": inputs,
        "enrollments": enrollments,
        "coverage": coverage,
        "logged_rows_before_deadline": logged,
        "canonical_games": {
            k: {"games": len(v), "weeks": sorted(int(w) for w in v["week"].unique())}
            for k, v in groups.items()
        },
    }
    if groups:
        market = market_frame()
        out["line_value_pool_to_close_toward_side_points"] = {
            k: line_values(v, market, now) for k, v in groups.items()
        }
    print(json.dumps(out, indent=1))


def main():
    parser = argparse.ArgumentParser(
        description="Forward log of the MOD-25 distilled-student q term"
    )
    parser.add_argument("--week", type=int, default=None)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument(
        "--freeze-v2",
        action="store_true",
        help="enroll v2: refit the declared recipe on the current table before the first Week 14 kickoff",  # noqa: E501
    )
    parser.add_argument(
        "--rebaseline-v1",
        action="store_true",
        help="re-take the v1 historical digest on the restored table, keeping the old note",
    )
    parser.add_argument(
        "--accept-roster-v1",
        metavar="DIGEST",
        help="accept the named v1 historical digest after the roster id refill, keeping the old "
        "note; refuses unless the current table hashes to it",
    )
    parser.add_argument(
        "--withdraw-v2",
        action="store_true",
        help="withdraw v2 before the first Week 14 kickoff; its files stay on disk unscored",
    )
    args = parser.parse_args()
    if args.freeze:
        cmd_freeze(args)
        return
    if args.rebaseline_v1:
        cmd_rebaseline_v1()
        return
    if args.accept_roster_v1:
        cmd_accept_roster_v1(args.accept_roster_v1)
        return
    if args.withdraw_v2:
        cmd_withdraw_v2()
        return
    if args.freeze_v2:
        cmd_freeze_v2()
        return
    if args.status:
        status()
        return
    now = pd.Timestamp(datetime.now(UTC))
    week = args.week
    if week is None:
        features = pd.read_parquet(FEATURES, columns=["season", "week", "kickoff"])
        week = fl.current_week(features, now)
        if week is None:
            print("no upcoming 2026 week in range")
            return
    if not fl.FIRST_WEEK <= week <= fl.LAST_WEEK:
        raise SystemExit("week outside the logged range")
    record(week, now)


if __name__ == "__main__":
    main()
