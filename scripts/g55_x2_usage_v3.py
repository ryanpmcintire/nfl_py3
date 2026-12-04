from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import per16_team_designation_habit as H
import per16_unit2_confounds as U
from g55_u2_expected_snaps import KEYS, build_candidates, ewm_state, load_inputs
from g55_u5a_usage_v2 import (
    ACTIVES,
    DESIGNATIONS,
    INJURIES,
    PRACTICE,
    SEASONS,
    V1,
    V1_MANIFEST,
    attach_neutral,
    fit_predict,
    mae,
    neutral_tables,
)
from g55_u5a_usage_v2 import TERMS as V2_TERMS
from g55_u5a_usage_v2 import design as v2_design
from mod57_p2l_availability_ceiling import PLAYER_SNAPSHOT
from per16_unit4_availability_addone import habit_probabilities, train_rows

from nfl_ats import play_probability as PP

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/g55_x2"
V2 = ROOT / "artifacts/g55_u5a/expected_snaps_v2.parquet"
LEGACY_DEPTH = ROOT / "data/players/raw/depth_charts/20260905T152519Z/depth_charts.parquet"
DAILY_DEPTH = ROOT / "data/raw/depth_charts/20260905T212656911066Z/depth_charts.parquet"
DAILY_MANIFEST = DAILY_DEPTH.parent / "manifest.json"
PER03 = ROOT / "artifacts/per03/played_by_gsis.parquet"
DEPTH_TERMS = ("dc1", "dc2", "dc3p", "dc_missing", "dc1_b", "dc2_b", "dc3p_b")
TERMS = (*V2_TERMS, *DEPTH_TERMS)
NS = "datetime64[ns, UTC]"


def injury_rows(table):
    inj = pd.read_parquet(INJURIES)
    inj = inj.loc[inj["game_type"].eq("REG") & inj["season"].isin(SEASONS)].copy()
    inj["team"] = inj["team"].astype(str)
    inj["gsis_id"] = inj["gsis_id"].astype(str)
    deadlines = table.drop_duplicates(["season", "week", "team"])[
        ["season", "week", "team", "deadline_utc"]
    ]
    inj = inj.merge(deadlines, on=["season", "week", "team"], how="inner")
    proxy = inj["observed_at_is_proxy"].astype(bool)
    seen = inj["date_modified"].where(~proxy, inj["effective_observed_at"])
    visible = seen.notna() & (seen <= inj["deadline_utc"])
    summary = {
        "rows_matched": len(inj),
        "proxy_rows": int(proxy.sum()),
        "dropped_after_deadline_by_season": inj.loc[~visible]
        .groupby("season")
        .size()
        .astype(int)
        .to_dict(),
    }
    inj = inj.loc[visible].assign(seen=seen[visible])
    if not (inj["seen"] <= inj["deadline_utc"]).all():
        raise SystemExit("injury row seen after the deadline")
    inj = inj.sort_values("seen").drop_duplicates(
        ["season", "week", "team", "gsis_id"], keep="last"
    )
    inj["designation"] = inj["report_status"].map(DESIGNATIONS).fillna("none")
    inj["practice"] = inj["practice_status"].map(PRACTICE).fillna("none")
    inj["listed"] = True
    out = inj[
        [
            "season",
            "week",
            "team",
            "gsis_id",
            "designation",
            "practice",
            "listed",
            "position",
            "report_status",
            "practice_status",
        ]
    ]
    return out.rename(columns={"gsis_id": "player_key", "position": "report_position"}), summary


def depth_charts(team_games):
    legacy = pd.read_parquet(LEGACY_DEPTH)
    legacy = legacy.loc[legacy["source_schema"].eq("legacy_week") & legacy["season"].isin(SEASONS)]
    kick = (
        team_games.groupby(["season", "week"])["kickoff_utc"]
        .max()
        .rename("last_kickoff")
        .reset_index()
    )
    weeks_without_kickoff = (
        legacy.merge(kick, on=["season", "week"], how="left")
        .loc[lambda f: f["last_kickoff"].isna(), ["season", "week"]]
        .drop_duplicates()
    )
    legacy = legacy.merge(kick, on=["season", "week"], how="inner")
    legacy["effective_at"] = (legacy["last_kickoff"] + pd.Timedelta(microseconds=1)).astype(NS)
    legacy["chart_week"] = legacy["week"].astype(float)
    legacy["snap"] = "week_" + legacy["week"].astype(str)
    legacy["regime"] = "legacy_prior_week"
    daily_manifest = json.loads(DAILY_MANIFEST.read_text(encoding="utf-8"))
    daily_seasons = [int(s) for s in daily_manifest["requested_seasons"]]
    if len(daily_seasons) != 1 or daily_seasons[0] not in SEASONS:
        raise SystemExit("daily depth file is not one season inside the build")
    daily = pd.read_parquet(DAILY_DEPTH)
    daily["effective_at"] = pd.to_datetime(daily["dt"], utc=True, errors="raise").astype(NS)
    daily["season"] = daily_seasons[0]
    daily["team"] = daily["team"].replace(PP.TEAM_ABBREVIATION_ALIASES)
    daily["position_group"] = (
        daily["pos_abb"].astype(str).str.upper().map(PP.depth_chart_position_group)
    )
    daily["depth_rank"] = pd.to_numeric(daily["pos_rank"], errors="raise")
    daily["chart_week"] = np.nan
    daily["snap"] = daily["dt"].astype(str)
    daily["regime"] = "daily_observed"
    cols = [
        "season",
        "team",
        "snap",
        "chart_week",
        "effective_at",
        "regime",
        "gsis_id",
        "position_group",
        "depth_rank",
    ]
    if set(legacy["season"]) & set(daily["season"]):
        raise SystemExit("legacy and daily depth regimes overlap in a season")
    charts = pd.concat([legacy[cols], daily[cols]], ignore_index=True)
    charts = charts.loc[charts["gsis_id"].notna()].copy()
    charts["team"] = charts["team"].astype(str)
    charts["gsis_id"] = charts["gsis_id"].astype(str)
    snaps = charts.drop_duplicates(["season", "team", "snap"])[
        ["season", "team", "snap", "chart_week", "effective_at", "regime"]
    ]
    best = (
        charts.loc[charts["position_group"].ne("other")]
        .groupby(["season", "team", "snap", "gsis_id"])["depth_rank"]
        .min()
        .rename("depth_rank")
        .reset_index()
    )
    tg = team_games[["game_id", "team", "season", "week", "deadline_utc"]].copy()
    tg["deadline_utc"] = tg["deadline_utc"].astype(NS)
    picked = pd.merge_asof(
        tg.sort_values("deadline_utc"),
        snaps.sort_values("effective_at"),
        left_on="deadline_utc",
        right_on="effective_at",
        by=["season", "team"],
        direction="backward",
        allow_exact_matches=False,
    )
    got = picked["snap"].notna()
    if not (picked.loc[got, "effective_at"] < picked.loc[got, "deadline_utc"]).all():
        raise SystemExit("depth chart effective at or after the prediction deadline")
    leg = got & picked["regime"].eq("legacy_prior_week")
    if not (picked.loc[leg, "chart_week"] < picked.loc[leg, "week"]).all():
        raise SystemExit("legacy depth chart from the game week or later")
    age_h = (picked.loc[got, "deadline_utc"] - picked.loc[got, "effective_at"]).dt.total_seconds()
    age_h = age_h / 3600.0
    proof = {
        "rule": "latest same-season chart with effective_at strictly before deadline_utc; legacy "
        "week-W chart effective one microsecond after the last kickoff of week W; daily chart "
        "effective at its dt observation timestamp",
        "team_games": len(picked),
        "with_chart": int(got.sum()),
        "without_chart_by_season_week": {
            f"{s}-{w}": int(n)
            for (s, w), n in picked.loc[~got].groupby(["season", "week"]).size().items()
        },
        "legacy_lag_weeks": (picked.loc[leg, "week"] - picked.loc[leg, "chart_week"])
        .value_counts()
        .sort_index()
        .rename(lambda k: str(int(k)))
        .astype(int)
        .to_dict(),
        "legacy_weeks_dropped_no_reg_kickoff": len(weeks_without_kickoff),
        "daily_snapshots": int(snaps["regime"].eq("daily_observed").sum()),
        "daily_dt_min": str(daily["effective_at"].min()),
        "daily_dt_max": str(daily["effective_at"].max()),
        "age_hours_at_deadline_quantiles": {
            regime: {
                str(q): float(age_h[picked.loc[got, "regime"].eq(regime)].quantile(q))
                for q in (0.0, 0.05, 0.5, 0.95, 1.0)
            }
            for regime in ("legacy_prior_week", "daily_observed")
        },
        "min_seconds_chart_before_deadline": float(age_h.min() * 3600.0),
    }
    return picked[["game_id", "team", "season", "snap", "effective_at", "regime"]], best, proof


def depth_design(frame):
    b = np.nan_to_num(frame["baseline_share"].to_numpy(float))
    rank = frame["depth_rank"].to_numpy(float)
    missing = frame["chart_snap"].isna().to_numpy(bool)
    r1 = (~missing & (rank == 1)).astype(float)
    r2 = (~missing & (rank == 2)).astype(float)
    r3 = (~missing & (rank >= 3)).astype(float)
    cols = {
        "dc1": r1,
        "dc2": r2,
        "dc3p": r3,
        "dc_missing": missing.astype(float),
        "dc1_b": r1 * b,
        "dc2_b": r2 * b,
        "dc3p_b": r3 * b,
    }
    return np.column_stack([cols[t] for t in DEPTH_TERMS])


def price_unknown(cand, unk, known_mask, coaches):
    season = cand["season"].to_numpy(int)
    role = cand["role"].to_numpy(object)
    listed = cand["listed"].fillna(False).to_numpy(bool)
    desig = cand["designation"].to_numpy(object)
    p = np.full(len(cand), np.nan)
    source = np.full(len(cand), "", dtype=object)
    per03 = pd.read_parquet(PER03)
    cs = per03.loc[per03["team_game"] & per03["source"].str.startswith("participation")].copy()
    cs["cell"] = cs["report_status"].fillna("none").replace({"Note": "none"})
    q_train = train_rows(coaches)
    prior_known = known_mask & cand["prior_role"].fillna(False).to_numpy(bool) & ~listed
    active = cand["active"].to_numpy(bool)
    meta = {}
    for s in SEASONS:
        rates = cs.loc[cs["season"] < s].groupby("cell")["played"].agg(["mean", "size"])
        here = unk & (season == s)
        for level, cell in (("o", "Out"), ("d", "Doubtful"), ("none", "none")):
            m = here & listed & (desig == level)
            p[m] = float(rates.loc[cell, "mean"])
            source[m] = f"per16_league_{cell}"
        mq = here & listed & (desig == "q")
        if mq.any():
            target = cand.loc[mq, ["season", "team", "report_position", "practice_status"]]
            target = target.rename(columns={"report_position": "position"})
            target = U.prep(target.merge(coaches, on=["season", "team"], how="left"))
            t, m = habit_probabilities(q_train[q_train["season"] < s], target)
            p[mq] = t["p_coach"].to_numpy(float)
            source[mq] = "per16_coach_questionable"
            meta[str(s)] = {"questionable": m}
        unl = {}
        for name in sorted(set(role[here & ~listed])):
            pool = prior_known & (role == name) & (season != s)
            rate = float(active[pool].mean())
            m = here & ~listed & (role == name)
            p[m] = rate
            source[m] = "unlisted_role_rate_other_seasons"
            unl[str(name)] = {"rate": rate, "n": int(pool.sum())}
        meta.setdefault(str(s), {})["unlisted_by_role"] = unl
        meta[str(s)]["league_cells_2016_to_prior"] = {
            k: {"rate": float(v["mean"]), "n": int(v["size"])} for k, v in rates.iterrows()
        }
    if np.isnan(p[unk]).any():
        raise SystemExit("unknown team-game row without a price")
    return p, source, meta


def main():
    parser = argparse.ArgumentParser(
        description="G55-X2 pregame snap-share forecaster v3: v2 inputs plus depth-chart rank "
        "under the prior-week as-of rule, plus designation-only rows for team-games whose "
        "actives are unknown at the pool deadline priced by the PER-16 designation habit; one "
        "median regression per role, leave-one-season-out; reads no scores or results."
    )
    parser.add_argument("--out", type=Path, default=OUT, help="output directory")
    args = parser.parse_args()
    start = time.time()

    v1_manifest = json.loads(V1_MANIFEST.read_text(encoding="utf-8"))
    if v1_manifest.get("stand_in_for_uncovered") is not False:
        raise SystemExit("v1 rebuild carries the realised-snap stand-in")
    spans = {int(f["span_games"]) for f in v1_manifest["folds"].values()}
    if len(spans) != 1:
        raise SystemExit("v1 span differs across folds")
    span = spans.pop()

    table = pd.read_parquet(ACTIVES)
    table = table.loc[table["season"].isin(SEASONS)].copy()
    table["team"] = table["team"].astype(str)
    table["game_id"] = table["game_id"].astype(str)
    table["gsis_id"] = table["gsis_id"].astype(str)
    tg_known = table.groupby(["game_id", "team"])["known_at_deadline"].all().reset_index()
    known = tg_known.loc[tg_known["known_at_deadline"], ["game_id", "team"]]
    unknown = tg_known.loc[~tg_known["known_at_deadline"], ["game_id", "team"]]
    listed_tab = table.merge(known, on=["game_id", "team"], how="inner")
    listed_tab = listed_tab.loc[listed_tab["active"].fillna(False).astype(bool)]
    actives = listed_tab.assign(player_key=listed_tab["gsis_id"], active_source="actives_table")
    actives = actives[[*KEYS, "active_source"]].drop_duplicates(KEYS)
    prior = table[["game_id", "team", "gsis_id", "prior_role"]].rename(
        columns={"gsis_id": "player_key"}
    )
    prior = prior.drop_duplicates(KEYS)
    prior["prior_role"] = prior["prior_role"].fillna(False).astype(bool)
    team_games = table.drop_duplicates(["game_id", "team"])[
        ["game_id", "team", "season", "week", "kickoff_utc", "deadline_utc", "slot"]
    ]

    rosters, snaps = load_inputs(PLAYER_SNAPSHOT)
    cand_all, hist = build_candidates(rosters, snaps, actives)
    cand_known = cand_all.merge(known, on=["game_id", "team"], how="inner").assign(known=True)
    unk_keys = prior.loc[prior["prior_role"]].merge(unknown, on=["game_id", "team"], how="inner")
    cand_unk = cand_all.merge(unk_keys[KEYS], on=KEYS, how="inner").assign(known=False)
    unk_prior_rows = len(unk_keys)
    del cand_all
    cand = pd.concat([cand_known, cand_unk], ignore_index=True)
    cand = cand.merge(prior, on=KEYS, how="left")
    cand = cand.merge(team_games[["game_id", "team", "slot"]], on=["game_id", "team"], how="left")
    print(
        f"candidates known {len(cand_known)} unknown {len(cand_unk)} at {time.time() - start:.0f}s",
        flush=True,
    )

    shares, covered, part_summary = neutral_tables()
    hist["neutral"] = attach_neutral(hist, shares, covered)
    alpha = 2.0 / (span + 1.0)
    state = (
        hist.groupby("player_key", sort=False)["neutral"]
        .ewm(alpha=alpha, adjust=False, ignore_na=True)
        .mean()
        .reset_index(level=0, drop=True)
        .reindex(hist.index)
        .to_numpy(float)
    )
    full_state = ewm_state(hist, span)
    has = cand["row"].notna().to_numpy()
    rows = cand["row"].fillna(0).astype(int).to_numpy()
    cand["has"] = has
    cand["nb"] = np.where(has, state[rows], np.nan)
    last_neutral = np.where(has, hist["neutral"].to_numpy(float)[rows], np.nan)
    cand["t1"] = attach_neutral(cand, shares, covered)
    baseline_calc = np.where(has, full_state[rows], 0.0)

    v1 = pd.read_parquet(V1, columns=[*KEYS, "baseline_share", "redistributed", "expected_share"])
    v1 = v1.rename(columns={"expected_share": "v1_expected_share"})
    cand = cand.merge(v1, on=KEYS, how="left")
    known_mask = cand["known"].to_numpy(bool)
    unk = ~known_mask
    active = known_mask & cand["active"].to_numpy(bool)
    if cand.loc[active, "v1_expected_share"].isna().any():
        raise SystemExit("active candidate without a v1 forecast")
    v1b = cand["baseline_share"].to_numpy(float)
    both = known_mask & np.isfinite(v1b) & has
    baseline_check = {
        "known_rows_compared": int(both.sum()),
        "max_abs_diff_v1_vs_recomputed": float(np.max(np.abs(v1b[both] - baseline_calc[both]))),
        "unknown_rows_with_v1_baseline": int((unk & np.isfinite(v1b)).sum()),
    }
    fill_b = unk & ~np.isfinite(v1b)
    cand.loc[fill_b, "baseline_share"] = baseline_calc[fill_b]
    fill_r = unk & ~np.isfinite(cand["redistributed"].to_numpy(float))
    cand.loc[fill_r, "redistributed"] = cand.loc[fill_r, "baseline_share"]
    inj, inj_summary = injury_rows(table)
    cand = cand.merge(inj, on=["season", "week", "team", "player_key"], how="left")
    cand[["designation", "practice"]] = cand[["designation", "practice"]].fillna("none")
    cand["listed"] = cand["listed"].fillna(False).astype(bool)
    if not (cand["row"].notna().to_numpy() == has).all():
        raise SystemExit("candidate order changed")

    chosen, best, depth_proof = depth_charts(team_games)
    print(f"depth proof {json.dumps(depth_proof)}", flush=True)
    cand = cand.merge(
        chosen.rename(
            columns={"snap": "chart_snap", "effective_at": "chart_at", "regime": "chart_regime"}
        ).drop(columns="season"),
        on=["game_id", "team"],
        how="left",
    )
    cand = cand.merge(
        best.rename(columns={"snap": "chart_snap", "gsis_id": "player_key"}),
        on=["season", "team", "chart_snap", "player_key"],
        how="left",
    )
    if not (cand["row"].notna().to_numpy() == has).all():
        raise SystemExit("candidate order changed after depth join")
    deadline = (
        cand[["game_id", "team"]]
        .merge(team_games[["game_id", "team", "deadline_utc"]], on=["game_id", "team"], how="left")[
            "deadline_utc"
        ]
        .astype(NS)
    )
    at = pd.to_datetime(cand["chart_at"], utc=True)
    if (at.notna() & ~(at.to_numpy() < deadline.to_numpy())).any():
        raise SystemExit("candidate depth rank observed at or after its deadline")

    x = np.column_stack([v2_design(cand), depth_design(cand)])
    season = cand["season"].to_numpy(int)
    role = cand["role"].to_numpy(object)
    y = cand["t1"].to_numpy(float)
    ok = active & np.isfinite(y)
    scored = active | unk
    v1_col = cand["v1_expected_share"].to_numpy(float)
    fallback = np.where(np.isfinite(v1_col), v1_col, cand["baseline_share"].to_numpy(float))
    preds = {}
    coefs = {}
    for scheme in ("loso", "forward"):
        pred = np.full(len(cand), np.nan)
        for held in SEASONS:
            train_seasons = [s for s in SEASONS if (s != held if scheme == "loso" else s < held)]
            if not train_seasons:
                continue
            for name in sorted(set(role[scored])):
                train = ok & (role == name) & np.isin(season, train_seasons)
                test = scored & (role == name) & (season == held)
                if not test.any():
                    continue
                if not train.any():
                    pred[test] = fallback[test]
                    continue
                p, intercept, coef = fit_predict(x, y, train, test)
                pred[test] = p
                if scheme == "loso":
                    coefs.setdefault(name, {})[str(held)] = {
                        "intercept": intercept,
                        **{t: float(c) for t, c in zip(TERMS, coef, strict=True)},
                    }
        pred[known_mask & ~active] = 0.0
        preds[scheme] = pred
        print(f"one_score {scheme} fitted at {time.time() - start:.0f}s", flush=True)

    coaches = H.head_coaches()
    p_unk, p_source, price_meta = price_unknown(cand, unk, known_mask, coaches)
    p_active = np.where(known_mask, active.astype(float), p_unk)
    p_source = np.where(
        known_mask, np.where(active, "actives_table", "inactive_at_deadline"), p_source
    )
    cond = preds["loso"]
    expected = np.where(unk, p_active * cond, cond)
    expected_fwd = np.where(unk, p_active * preds["forward"], preds["forward"])

    v2 = pd.read_parquet(V2, columns=[*KEYS, "expected_share"]).rename(
        columns={"expected_share": "v2_expected_share"}
    )
    v2_col = cand[KEYS].merge(v2, on=KEYS, how="left")["v2_expected_share"].to_numpy(float)
    groups = cand["position_group"].to_numpy(object)
    same = ok & has
    if not np.isfinite(v2_col[same]).all():
        raise SystemExit("v2 forecast missing on a v2 build-check row")
    v1_exp = np.where(active, np.nan_to_num(v1_col), 0.0)
    report = {}
    for name in ["all", *sorted(set(groups[same]))]:
        m = same if name == "all" else same & (groups == name)
        mf = m & (season > SEASONS[0])
        report[name] = {
            "n": int(m.sum()),
            "v3": mae(y[m] - expected[m]),
            "v2": mae(y[m] - v2_col[m]),
            "v1": mae(y[m] - v1_exp[m]),
            "v3_minus_v2": mae(y[m] - expected[m]) - mae(y[m] - v2_col[m]),
            "forward_2021_25": {
                "n": int(mf.sum()),
                "v3_forward": mae(y[mf] - expected_fwd[mf]),
                "v3_loso": mae(y[mf] - expected[mf]),
                "v2": mae(y[mf] - v2_col[mf]),
            },
            "by_season": {
                str(s): {
                    "v3": mae(y[m & (season == s)] - expected[m & (season == s)]),
                    "v2": mae(y[m & (season == s)] - v2_col[m & (season == s)]),
                }
                for s in SEASONS
            },
        }
    naive = np.where(np.isfinite(last_neutral), last_neutral, cand["last_share"].to_numpy(float))
    u_ok = unk & has & np.isfinite(y)
    unk_tab = table.loc[~table["known_at_deadline"], ["game_id", "team", "gsis_id", "active"]]
    unk_tab = unk_tab.rename(columns={"gsis_id": "player_key"}).drop_duplicates(KEYS)
    realized_active = (
        cand[KEYS]
        .merge(unk_tab, on=KEYS, how="left")["active"]
        .astype("Float64")
        .to_numpy(dtype=float, na_value=np.nan)
    )
    calib = {}
    for src in sorted(set(p_source[unk])):
        m = unk & (p_source == src) & np.isfinite(realized_active)
        calib[src] = {
            "n": int(m.sum()),
            "mean_price": float(p_active[m].mean()),
            "realised_active_rate": float(realized_active[m].mean()),
        }
    unk_team_games = cand.loc[unk].drop_duplicates(["game_id", "team"])
    unknown_report = {
        "team_games_unknown_2020_25": len(unknown),
        "team_games_with_rows": len(unk_team_games),
        "games_with_rows": int(unk_team_games["game_id"].nunique()),
        "team_games_by_slot": unk_team_games["slot"].value_counts().astype(int).to_dict(),
        "prior_role_keys": unk_prior_rows,
        "rows": int(unk.sum()),
        "rows_by_price_source": pd.Series(p_source[unk]).value_counts().astype(int).to_dict(),
        "build_mae_one_score_rows_with_history": {
            "n": int(u_ok.sum()),
            "v3_unconditional": mae(y[u_ok] - expected[u_ok]),
            "v3_if_active": mae(y[u_ok] - cond[u_ok]),
            "naive_last_game": mae(y[u_ok] - naive[u_ok]),
            "zero_as_U8": mae(y[u_ok]),
        },
        "price_vs_realised_active_build_check": calib,
        "expected_sum_per_team_game_quantiles": {
            str(q): float(v)
            for q, v in pd.Series(expected[unk])
            .groupby(
                cand.loc[unk, ["game_id", "team"]].astype(str).agg("|".join, axis=1).to_numpy()
            )
            .sum()
            .quantile([0.01, 0.5, 0.99])
            .items()
        },
    }
    rank_cov = {
        "known_active_rows_with_chart": int((active & cand["chart_snap"].notna()).sum()),
        "known_active_rows_ranked": int((active & cand["depth_rank"].notna()).sum()),
        "known_active_rows": int(active.sum()),
    }
    stability = {
        name: {
            term: [min(f[term] for f in folds.values()), max(f[term] for f in folds.values())]
            for term in ("intercept", *TERMS)
        }
        for name, folds in coefs.items()
    }

    keep = (
        active
        | unk
        | (known_mask & ~active & (cand["baseline_share"].fillna(0.0).to_numpy(float) > 0.0))
    )
    out = cand.loc[
        keep,
        ["game_id", "team", "season", "week", "player_key", "position", "position_group", "role"],
    ].copy()
    out["gsis_id"] = out["player_key"].where(~out["player_key"].str.startswith("pfr:"))
    out["known_at_deadline"] = known_mask[keep]
    out["active"] = active[keep]
    out["active_source"] = np.where(
        active[keep], "actives_table", np.where(known_mask[keep], "not_active", "unknown")
    )
    out["slot"] = cand.loc[keep, "slot"].to_numpy(object)
    out["p_active"] = p_active[keep]
    out["p_active_source"] = p_source[keep]
    out["baseline_share"] = cand.loc[keep, "baseline_share"].to_numpy(float)
    out["redistributed"] = cand.loc[keep, "redistributed"].to_numpy(float)
    out["v1_expected_share"] = v1_exp[keep]
    out["v2_expected_share"] = v2_col[keep]
    out["expected_share_if_active"] = cond[keep]
    out["expected_share"] = expected[keep]
    out["expected_share_forward"] = expected_fwd[keep]
    out["depth_rank"] = cand.loc[keep, "depth_rank"].to_numpy(float)
    out["depth_chart_regime"] = cand.loc[keep, "chart_regime"].to_numpy(object)
    out["depth_chart_effective_at"] = pd.to_datetime(cand.loc[keep, "chart_at"], utc=True)
    out["designation"] = cand.loc[keep, "designation"].to_numpy(object)
    out["practice"] = cand.loc[keep, "practice"].to_numpy(object)
    out["listed"] = cand.loc[keep, "listed"].to_numpy(bool)
    out["games_missed"] = cand.loc[keep, "gap"].to_numpy(int)
    out["span_games"] = span
    out = out.sort_values(["season", "week", "game_id", "team", "player_key"]).reset_index(
        drop=True
    )
    if out.loc[out["active"] | ~out["known_at_deadline"], "expected_share"].isna().any():
        raise SystemExit("scored row without a v3 forecast")
    if out.duplicated(KEYS).any():
        raise SystemExit("duplicate keys in v3 output")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "expected_snaps_v3.parquet"
    out.to_parquet(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "script": "scripts/g55_x2_usage_v3.py",
        "declaration": "docs/lanes/g55-x2-usage-v3-2026-12-04.md",
        "actives": str(ACTIVES.relative_to(ROOT)),
        "stand_in_for_uncovered": False,
        "team_games": "known_at_deadline team-games as v2, plus prior-role rows of team-games "
        "unknown at the deadline priced by p_active",
        "served_column": "expected_share = unconditional one-score share forecast, LOSO 2020-25 "
        "(known: forecast if active else 0; unknown: p_active times forecast if active)",
        "not_a_look": "reads no scores, margins or ATS results; score_differential only defines "
        "the one-score target subset; MAE is a build check",
        "depth_as_of_proof": depth_proof,
        "depth_rank_coverage": rank_cov,
        "baseline_check": baseline_check,
        "injury_timing": inj_summary,
        "participation": part_summary,
        "pricing": price_meta,
        "unknown_team_games": unknown_report,
        "rows": len(out),
        "active_rows": int(out["active"].sum()),
        "output_sha256": digest,
        "mae_one_score_actives_with_history": report,
        "coefficient_range_across_loso_folds": stability,
        "coefficients_by_fold": coefs,
        "realized_share_stored": False,
        "seconds": round(time.time() - start, 1),
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=1, default=str), encoding="utf-8"
    )
    brief = {g: {k: v for k, v in e.items() if k != "by_season"} for g, e in report.items()}
    print(
        json.dumps(
            {
                "mae": brief,
                "unknown": unknown_report,
                "coverage": rank_cov,
                "baseline_check": baseline_check,
                "rows": len(out),
                "sha256": digest,
            },
            indent=1,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
