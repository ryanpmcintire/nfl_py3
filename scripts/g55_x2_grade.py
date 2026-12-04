from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import g55_u3_servable_all as u3
from lead98_price_skew import metrics
from mod57_p2c_uncorrected_error_model import BOOTSTRAP_SEED, FULL_COLUMNS, SCORE_SEASONS

ROOT = u3.ROOT
OUT = ROOT / "artifacts/g55_x2/grade"
EXPECTED = ROOT / "artifacts/g55_x2/expected_snaps_v3.parquet"
EXPECTED_MANIFEST = ROOT / "artifacts/g55_x2/manifest.json"
FROZEN_SHA256 = "1dd27d518f31394299a53e4767790592fe9e552f5dbff2ce08c347baeb810989"
PRIOR_PER_GAME = ROOT / "artifacts/g55_u5b/per_game.parquet"
ARM = "S_ALL_v3"
PRIOR = "S_ALL_v2"
DECLARED_PRIOR_RECORD = "812-691"
UNKNOWN_SOURCES = {
    "per16_coach_questionable",
    "per16_league_Out",
    "per16_league_Doubtful",
    "per16_league_none",
    "unlisted_role_rate_other_seasons",
}
ORIGINAL_GRADE_FRAME = u3.grade_frame


def configure():
    u3.OUT = OUT
    u3.SYNTH_TABLE = OUT / "servable_features.parquet"
    u3.NULL_DIR = OUT / "null"
    u3.EXPECTED = EXPECTED
    u3.EXPECTED_MANIFEST = EXPECTED_MANIFEST
    u3.grade_frame = grade_frame_v3


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def team_game_sets():
    table = pd.read_parquet(u3.ACTIVES)
    tg = table[["game_id", "team", "known_at_deadline"]].drop_duplicates(["game_id", "team"])
    keys = list(zip(tg["game_id"].astype(str), tg["team"].astype(str), strict=True))
    flags = tg["known_at_deadline"].astype(bool).to_numpy()
    known = {k for k, f in zip(keys, flags, strict=True) if f}
    unknown = {k for k, f in zip(keys, flags, strict=True) if not f}
    return table, known, unknown


def guard_v3():
    digest = sha256(EXPECTED)
    if digest != FROZEN_SHA256:
        raise SystemExit(f"v3 parquet hash {digest} differs from the frozen value")
    manifest = json.loads(EXPECTED_MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("realized_share_stored") is not False:
        raise SystemExit("v3 manifest does not certify that no realised share is stored")
    exp = pd.read_parquet(EXPECTED)
    _table, known_keys, unknown_keys = team_game_sets()
    keys = list(zip(exp["game_id"].astype(str), exp["team"].astype(str), strict=True))
    on_unknown = np.array([k in unknown_keys for k in keys])
    on_known = np.array([k in known_keys for k in keys])
    unk = exp["active_source"].eq("unknown").to_numpy()
    if not (on_unknown | on_known).all():
        raise SystemExit("v3 rows on a team-game absent from the U1 actives table")
    if (on_unknown != unk).any():
        raise SystemExit(
            "v3 rows on unknown team-games must be exactly the active_source unknown rows"
        )
    if not exp.loc[unk, "p_active_source"].isin(UNKNOWN_SOURCES).all():
        raise SystemExit("unknown team-game row priced by an undeclared p_active source")
    known_rows = exp.loc[~unk]
    inactive = known_rows["active_source"].eq("not_active") | ~known_rows["active"].fillna(
        False
    ).astype(bool)
    if known_rows.loc[inactive, "expected_share"].abs().sum() != 0.0:
        raise SystemExit("known inactive players carry a nonzero v3 forecast")
    pa = exp.loc[unk, "p_active"].to_numpy(float)
    es = exp.loc[unk, "expected_share"].to_numpy(float)
    if not (np.isfinite(pa).all() and np.isfinite(es).all()):
        raise SystemExit("unknown team-game row without a finite price or forecast")
    if (pa < 0).any() or (pa > 1).any():
        raise SystemExit("p_active outside [0, 1]")
    return {
        "sha256": digest,
        "rows": len(exp),
        "known_rows": int((~unk).sum()),
        "unknown_rows": int(unk.sum()),
        "known_inactive_rows_nonzero": 0,
        "unknown_team_games_with_rows": len({k for k, f in zip(keys, unk, strict=True) if f}),
        "realized_share_stored": manifest.get("realized_share_stored"),
    }


def precheck():
    exp = pd.read_parquet(EXPECTED)
    u = exp.loc[exp["active_source"].eq("unknown")].copy()
    diff = u["redistributed"] - u["baseline_share"]
    u["differs"] = diff.abs() > 0.0
    u["diff"] = diff
    by_slot = u.groupby("slot").agg(
        rows=("diff", "size"),
        differ=("differs", "sum"),
        mean_redistributed=("redistributed", "mean"),
        mean_baseline=("baseline_share", "mean"),
    )
    return {
        "rows": len(u),
        "rows_differ": int(u["differs"].sum()),
        "mean_abs_diff": float(diff.abs().mean()),
        "max_abs_diff": float(diff.abs().max()),
        "redistributed_zero_rows": int(u["redistributed"].eq(0.0).sum()),
        "by_slot": {str(s): {k: float(v) for k, v in r.items()} for s, r in by_slot.iterrows()},
    }


def role_rows_v3(base, lists, expected, unknown, snaps_ids):
    alpha = 2.0 / (u3.ROLE_SPAN + 1.0)
    games = base.sort_values(["gameday", "game_id"]).reset_index(drop=True)
    snaps_ids = snaps_ids.copy()
    snaps_ids["player_key"] = snaps_ids["gsis_id"].fillna(
        "pfr:" + snaps_ids["pfr_player_id"].astype(str)
    )
    snaps_ids["position_group"] = snaps_ids["position"].map(u3._position_group)
    by_game = {
        (str(g), str(t)): grp for (g, t), grp in snaps_ids.groupby(["game_id", "team"], sort=False)
    }
    role = defaultdict(dict)
    rows = []
    keys = []
    stats = {
        "team_games": 0,
        "deadline_list": 0,
        "unknown_priced": 0,
        "unknown_skipped_no_v3_row": 0,
        "no_deadline_list": 0,
    }

    def emit(game, team, pid, position, sev1, sev2, kickoff, is_unknown):
        keys.append((str(game.game_id), team, pid, is_unknown))
        rows.append(
            {
                "season": int(game.season),
                "week": int(game.week),
                "game_type": "REG",
                "team": team,
                "gsis_id": pid,
                "position": position,
                "report_status": "Out",
                "practice_status": "Did Not Participate In Practice",
                "effective_observed_at": kickoff - pd.Timedelta(hours=u3.DECISION_HOURS + 24),
                "date_modified": kickoff - pd.Timedelta(hours=u3.DECISION_HOURS + 24),
                "sev1": sev1,
                "sev2": sev2,
            }
        )

    for game in games.itertuples(index=False):
        kickoff = pd.Timestamp(game.kickoff)
        game_id = str(game.game_id)
        for team in (str(game.home_team), str(game.away_team)):
            stats["team_games"] += 1
            listed = lists.get((game_id, team))
            pending = unknown.get((game_id, team))
            if listed is not None:
                stats["deadline_list"] += 1
                for pid, state in role[team].items():
                    entry = listed.get(pid)
                    if entry is None:
                        continue
                    prior = float(state["offense_pct"]) + float(state["defense_pct"])
                    if prior <= 0.0:
                        continue
                    position, active = entry
                    forecast = (game_id, team, pid) in expected
                    share = float(expected.get((game_id, team, pid), 0.0))
                    sev2 = float(np.clip(1.0 - share / prior, 0.0, 1.0))
                    if active and not forecast:
                        tag = f"active_no_forecast_{int(game.season)}"
                        stats[tag] = stats.get(tag, 0) + 1
                        sev2 = 0.0
                    sev1 = 0.0 if active else 1.0
                    if sev1 > 0.0 or sev2 > 0.0:
                        emit(game, team, pid, position, sev1, sev2, kickoff, False)
            elif pending is not None:
                stats["unknown_priced"] += 1
                for pid, state in role[team].items():
                    entry = pending.get(pid)
                    if entry is None:
                        continue
                    prior = float(state["offense_pct"]) + float(state["defense_pct"])
                    if prior <= 0.0:
                        continue
                    position, p_active, share = entry
                    sev1 = 1.0 - p_active
                    sev2 = float(np.clip(1.0 - share / prior, 0.0, 1.0))
                    if sev1 > 0.0 or sev2 > 0.0:
                        emit(game, team, pid, position, sev1, sev2, kickoff, True)
            else:
                stats["no_deadline_list"] += 1
            grp = by_game.get((game_id, team))
            if grp is not None:
                lineup = u3._compile_lineup(grp)
                for gsis_id, offense, defense, special, _group in lineup.roles:
                    if gsis_id is None:
                        continue
                    state = role[team].setdefault(gsis_id, {})
                    for column, value in (
                        ("offense_pct", offense),
                        ("defense_pct", defense),
                        ("st_pct", special),
                    ):
                        previous = state.get(column)
                        state[column] = (
                            value if previous is None else alpha * value + (1.0 - alpha) * previous
                        )
    key_frame = pd.DataFrame(keys, columns=["game_id", "team", "gsis_id", "unknown"])
    return pd.DataFrame(rows), key_frame, stats


def build():
    configure()
    guard = guard_v3()
    manifest = json.loads(EXPECTED_MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("stand_in_for_uncovered") is not False or not str(
        manifest.get("actives", "")
    ).replace("\\", "/").endswith("g55_u1/deadline_actives.parquet"):
        raise SystemExit("v3 was not built from the U1 actives without the stand-in")
    exp = pd.read_parquet(EXPECTED)
    if exp["active_source"].eq("snaps_gt_zero").any():
        raise SystemExit("v3 carries realised-snap stand-in actives")
    exp = exp.loc[exp["gsis_id"].notna()]
    unk = exp["active_source"].eq("unknown")
    kexp = exp.loc[~unk]
    uexp = exp.loc[unk]
    expected = {
        (str(g), str(t), str(p)): float(s)
        for g, t, p, s in zip(
            kexp["game_id"], kexp["team"], kexp["gsis_id"], kexp["expected_share"], strict=True
        )
    }
    unknown = defaultdict(dict)
    for g, t, p, pos, pa, s in zip(
        uexp["game_id"],
        uexp["team"],
        uexp["gsis_id"],
        uexp["position"],
        uexp["p_active"],
        uexp["expected_share"],
        strict=True,
    ):
        unknown[(str(g), str(t))][str(p)] = (
            None if pd.isna(pos) else str(pos),
            float(pa),
            float(s),
        )
    table, _known_keys, _unknown_keys = team_game_sets()
    lists = u3.deadline_lists(table)
    base = pd.read_parquet(u3.BASE_FEATURES)
    _injuries_raw, rosters_raw, snaps_raw = u3.load_player_snapshot(
        u3.player_snapshot_from_root(u3.PLAYER_SNAPSHOT)
    )
    rosters = u3.canonicalize_rosters(rosters_raw)
    snaps_ids = u3.attach_snap_player_ids(u3.canonicalize_snaps(snaps_raw), rosters)
    inj, keys, stats = role_rows_v3(base, lists, expected, unknown, snaps_ids)
    known_games = set(table.loc[table["known_at_deadline"], "game_id"].astype(str))
    unknown_games = set(table.loc[~table["known_at_deadline"], "game_id"].astype(str))
    kn = keys.loc[~keys["unknown"]]
    if not kn["game_id"].isin(known_games).all():
        raise SystemExit("known-path synthetic rows on a game not known at the deadline")
    v3_unknown = set(
        zip(
            uexp["game_id"].astype(str),
            uexp["team"].astype(str),
            uexp["gsis_id"].astype(str),
            strict=True,
        )
    )
    un = keys.loc[keys["unknown"]]
    if not all(k in v3_unknown for k in zip(un["game_id"], un["team"], un["gsis_id"], strict=True)):
        raise SystemExit("unknown-game synthetic row without a v3 row of active_source unknown")
    reach_games = known_games | set(uexp["game_id"].astype(str))
    pbp = u3.load_pbp_snapshot(u3.pbp_snapshot_from_root(u3.PBP_SNAPSHOT))
    value_stats = u3.load_player_value_snapshot(
        u3.player_value_snapshot_from_root(u3.VALUE_SNAPSHOT)
    )
    out = base[["game_id"]].copy()
    for tag, column in (("o1", "sev1"), ("o2", "sev2")):
        enriched = u3.run_enrich(base, inj, rosters_raw, snaps_raw, pbp, value_stats, column)
        part = enriched[
            [
                "game_id",
                "diff_injury_skill_epa_value_lost",
                "diff_injury_defense_disruption_value_lost",
            ]
        ].copy()
        part[f"diff_servable_{tag}"] = part["diff_injury_skill_epa_value_lost"].fillna(0.0) + part[
            "diff_injury_defense_disruption_value_lost"
        ].fillna(0.0)
        out = out.merge(part[["game_id", f"diff_servable_{tag}"]], on="game_id", how="left")
    served = pd.read_parquet(u3.SERVED_FEATURES)
    o3, qb_counts = u3.qb_term(served, table)
    out = out.merge(o3, on="game_id", how="left")
    gid = out["game_id"].astype(str)
    out["deadline_known"] = gid.isin(known_games)
    out["deadline_unknown"] = gid.isin(unknown_games)
    out["arm_reach"] = gid.isin(reach_games)
    for column in u3.COLUMNS:
        out[column] = out[column].fillna(0.0)
    leaked = out.loc[~out["arm_reach"], list(u3.COLUMNS)].abs().sum().sum()
    if leaked != 0.0:
        raise SystemExit("nonzero servable term on a game the arm does not reach")
    o3_unknown = out.loc[~out["deadline_known"], "diff_servable_o3"].abs().sum()
    if o3_unknown != 0.0:
        raise SystemExit("projected-QB term nonzero on a game not known at the deadline")
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(u3.SYNTH_TABLE)
    unk_out = out.loc[out["deadline_unknown"]]
    summary = {
        "guard": guard,
        "precheck_redistributed_v_baseline": precheck(),
        "role_rows_stats": stats,
        "synthetic_rows": len(inj),
        "synthetic_rows_known": int((~keys["unknown"]).sum()),
        "synthetic_rows_unknown": int(keys["unknown"].sum()),
        "synthetic_rows_sev1": int((inj["sev1"] > 0).sum()),
        "synthetic_rows_sev2": int((inj["sev2"] > 0).sum()),
        "unknown_rows_sev1_mean": float(inj.loc[keys["unknown"].to_numpy(), "sev1"].mean()),
        "unknown_rows_sev2_mean": float(inj.loc[keys["unknown"].to_numpy(), "sev2"].mean()),
        "games_known": int(out["deadline_known"].sum()),
        "games_unknown": int(out["deadline_unknown"].sum()),
        "games_reached": int(out["arm_reach"].sum()),
        "nonzero_games_by_term": {c: int((out[c].abs() > 0).sum()) for c in u3.COLUMNS},
        "nonzero_unknown_games_by_term": {c: int((unk_out[c].abs() > 0).sum()) for c in u3.COLUMNS},
        "qb_projected_status_counts_by_season": {
            str(s): {k: int(v) for k, v in row.items()} for s, row in qb_counts.iterrows()
        },
        "realised_snap_inputs_to_arm": 0,
    }
    (OUT / "build_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


def grade_frame_v3():
    per_game, y, pops = ORIGINAL_GRADE_FRAME()
    table = pd.read_parquet(u3.ACTIVES)
    unknown_games = set(table.loc[~table["known_at_deadline"], "game_id"].astype(str))
    pops["unknown"] = per_game["game_id"].astype(str).isin(unknown_games).to_numpy()
    return per_game, y, pops


def control():
    configure()
    features = u3.load_features()
    per_game, y, pops = u3.grade_frame()
    ids = per_game["game_id"]
    scored, _ = u3.run_eval(features, (), "served_base")
    p_base = u3.probability(scored, ids)
    base = metrics(p_base, y)
    frame = features.copy()
    cols = [c for c in FULL_COLUMNS if c in frame.columns]
    frame[cols] = 0.0
    scored, _ = u3.run_eval(frame, (), "intercept_only")
    p0 = u3.probability(scored, ids)
    result = {
        "base": base,
        "base_declared": u3.DECLARED_BASE_RECORD,
        "base_reproduced": base["record"] == u3.DECLARED_BASE_RECORD,
        "intercept_only": {pop: metrics(p0[m], y[m]) for pop, m in pops.items()},
        "intercept_only_home_pick_share": float(np.nanmean(p0 >= 0.5)),
        "intercept_only_missing": int(np.isnan(p0).sum()),
        "zeroed_columns": len(cols),
        "absent_columns": len(FULL_COLUMNS) - len(cols),
        "population_games": {pop: int(m.sum()) for pop, m in pops.items()},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "control.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    if not result["base_reproduced"]:
        raise SystemExit(f"base not reproduced: {base['record']}")


def rename(entry):
    if isinstance(entry, dict) and "S_ALL" in entry:
        entry[ARM] = entry.pop("S_ALL")
    return entry


def changed(p_new, p_old, y):
    pick_new = p_new >= 0.5
    pick_old = p_old >= 0.5
    mask = pick_new != pick_old
    new_wins = int((pick_new[mask] == (y[mask] == 1)).sum())
    old_wins = int((pick_old[mask] == (y[mask] == 1)).sum())
    games = int(mask.sum())
    return {
        "games": games,
        "arm_record": f"{new_wins}-{games - new_wins}",
        "other_record": f"{old_wins}-{games - old_wins}",
    }


def grade():
    configure()
    guard = guard_v3()
    u3.grade()
    result = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    rows = pd.read_parquet(OUT / "per_game.parquet")
    prior = pd.read_parquet(PRIOR_PER_GAME)[["game_id", "p_base", "p_arm"]].rename(
        columns={"p_base": "p_base_u5b", "p_arm": "p_s_all_v2"}
    )
    rows = rows.merge(prior, on="game_id", how="left", validate="one_to_one")
    per_game, y, pops = u3.grade_frame()
    if not per_game["game_id"].astype(str).equals(rows["game_id"].astype(str)):
        raise SystemExit("per-game order differs from the grade frame")
    p_arm = rows["p_arm"].to_numpy(float)
    p_prior = rows["p_s_all_v2"].to_numpy(float)
    prior_check = {
        "s_all_v2_record": metrics(p_prior, y)["record"],
        "declared": DECLARED_PRIOR_RECORD,
        "max_abs_diff_base_today_v_u5b": float(
            np.nanmax(np.abs(rows["p_base"].to_numpy(float) - rows["p_base_u5b"].to_numpy(float)))
        ),
        "missing_s_all_v2": int(np.isnan(p_prior).sum()),
    }
    srng = np.random.default_rng(BOOTSTRAP_SEED)
    for pop, mask in pops.items():
        entry = result["populations"][pop]
        rename(entry["records"])
        rename(entry["per_season"])
        sub = per_game.loc[mask].reset_index(drop=True)
        entry["records"][PRIOR] = metrics(p_prior[mask], y[mask])
        entry["per_season"][PRIOR] = u3.per_season(sub, p_prior[mask])
        entry["vs_s_all_v2_season_block"] = u3.season_paired(sub, p_arm[mask], p_prior[mask], srng)
        entry["changed_picks_vs_s_all_v2"] = changed(p_arm[mask], p_prior[mask], y[mask])
    rename(result["missing"])
    rename(result["eval_seconds"])
    result["arm"] = ARM
    result["v3_guard"] = guard
    result["s_all_v2_check"] = prior_check
    result["score_seasons"] = list(SCORE_SEASONS)
    rows["deadline_unknown"] = pops["unknown"]
    rows.drop(columns=["p_base_u5b"]).to_parquet(OUT / "per_game.parquet", index=False)
    (OUT / "results.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"s_all_v2_check": prior_check, "v3_guard": guard}, indent=1))


def null(start, draws):
    configure()
    features = u3.load_features()
    per_game, y, pops = u3.grade_frame()
    ids = per_game["game_id"]
    reach = features["arm_reach"].fillna(False).astype(bool).to_numpy()
    seasons = features["season"].to_numpy(int)
    groups = [np.flatnonzero(reach & (seasons == s)) for s in np.unique(seasons[reach])]
    values = features[list(u3.COLUMNS)].to_numpy(float)
    u3.NULL_DIR.mkdir(parents=True, exist_ok=True)
    for k in range(start, start + draws):
        began = time.time()
        rng = np.random.default_rng([u3.NULL_SEED, k])
        shuffled = values.copy()
        for idx in groups:
            shuffled[idx] = values[rng.permutation(idx)]
        frame = features.copy()
        frame[list(u3.COLUMNS)] = shuffled
        scored, _ = u3.run_eval(frame, u3.COLUMNS, f"null_{k}")
        p = u3.probability(scored, ids)
        entry = {
            "draw": k,
            "seed": [u3.NULL_SEED, k],
            "seconds": time.time() - began,
            "populations": {pop: metrics(p[m], y[m]) for pop, m in pops.items()},
        }
        (u3.NULL_DIR / f"draw_{k:03d}.json").write_text(
            json.dumps(entry, indent=1), encoding="utf-8"
        )
        print(json.dumps({"draw": k, "seconds": entry["seconds"], **entry["populations"]["all"]}))


def summarize():
    result = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    draws = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((OUT / "null").glob("draw_*.json"))
    ]
    null_summary = {"draws": len(draws), "populations": {}}
    for pop, entry in result["populations"].items():
        arm = entry["records"][ARM]
        null_wins = np.array([u3.wins(d["populations"][pop]["record"]) for d in draws])
        null_ll = np.array([d["populations"][pop]["log_loss"] for d in draws])
        arm_wins = u3.wins(arm["record"])
        null_summary["populations"][pop] = {
            "arm_wins": arm_wins,
            "null_wins_mean": float(null_wins.mean()),
            "null_wins_range": [int(null_wins.min()), int(null_wins.max())],
            "wins_percentile": float(
                100 * (np.mean(null_wins < arm_wins) + 0.5 * np.mean(null_wins == arm_wins))
            ),
            "arm_log_loss": arm["log_loss"],
            "null_log_loss_mean": float(null_ll.mean()),
            "log_loss_percentile": float(
                100
                * (np.mean(null_ll > arm["log_loss"]) + 0.5 * np.mean(null_ll == arm["log_loss"]))
            ),
        }
    allpop = result["populations"]["all"]
    nall = null_summary["populations"]["all"]
    tests = {
        "wins_at_least_declared": nall["arm_wins"] >= u3.DECLARED_SERVE_WINS,
        "null_wins_percentile_at_least_declared": nall["wins_percentile"]
        >= u3.DECLARED_SERVE_NULL_PCT,
        "log_loss_no_worse_than_base": allpop["records"][ARM]["log_loss"]
        <= allpop["records"]["served_base"]["log_loss"],
    }
    result["null"] = null_summary
    result["serving_candidate_tests"] = tests
    result["serving_candidate"] = all(tests.values())
    (OUT / "results.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    cells = []
    for pop, entry in result["populations"].items():
        d = entry["vs_base_season_block"]["accuracy_points"]
        v = entry["vs_s_all_v2_season_block"]["accuracy_points"]
        npop = null_summary["populations"][pop]
        cells.append(
            {
                "name": f"g55_x2_s_all_v3_{pop}_accuracy_points",
                "description": (
                    "Servable deadline availability arm S_ALL_v3 (U1 gameday actives O1, X2 v3 "
                    "pregame one-score snap-share forecast with depth-chart rank O2, projected QB "
                    "inactive O3; Sunday-night and Monday team-games priced by the designation "
                    f"habit) minus served base, {pop} games, model alone at the Tuesday opener, "
                    f"season-block bootstrap; record {entry['records'][ARM]['record']} v base "
                    f"{entry['records']['served_base']['record']} v S_ALL_v2 "
                    f"{entry['records'][PRIOR]['record']} (v S_ALL_v2 {v['mean']:+.2f} pts, "
                    f"P+ {v['probability_positive']:.3f}); matched null wins percentile "
                    f"{npop['wins_percentile']:.1f} over {len(draws)} within-season shuffles"
                ),
                "effect": d["mean"],
                "effect_units": "accuracy_points",
                "interval_low": d["ci95"][0],
                "interval_high": d["ci95"][1],
                "probability_positive": d["probability_positive"],
                "sample_games": entry["games"],
                "season_start": 2020,
                "season_end": 2025,
            }
        )
    batch = {
        "league": "nfl",
        "classification": "unresolved_below_power",
        "family": u3.FAMILY,
        "source": "artifacts/g55_x2/grade/results.json",
        "category": "health",
        "sample_blocks": len(SCORE_SEASONS),
        "notes": (
            "G55-X2 declared look family (all primary, quiet, moved, unknown-deadline = 4 looks); "
            "declaration in docs/lanes/g55-x2-usage-v3-2026-12-04.md section G55-X2 grade "
            "declaration; recorded deviation: unknown-row redistributed input is the v1 value "
            "(zero), not the declared baseline fill; serving candidate "
            f"{'passed' if result['serving_candidate'] else 'failed'}"
        ),
        "classification_evidence": (
            "Declared grade; no refuted mechanism and no positive-control bound, so the result is "
            "recorded below power with probability_positive and the matched-null percentile."
        ),
        "plain_summary": (
            "Gives the model the gameday inactive list, a pregame forecast of each player's "
            "playing time in close games that also reads the depth chart, an estimate of who "
            "plays in Sunday-night and Monday games whose inactive lists come after picks lock, "
            "and whether the expected quarterback is inactive, using only what is posted before "
            "picks lock."
        ),
        "cells": cells,
    }
    (OUT / "batch.json").write_text(json.dumps(batch, indent=1), encoding="utf-8")
    print(json.dumps({"null": null_summary, "tests": tests}, indent=1))


def main():
    parser = argparse.ArgumentParser(
        description="G55-X2 grade of S_ALL_v3: the U5b harness with the X2 v3 usage forecast."
    )
    parser.add_argument(
        "mode", choices=["precheck", "build", "control", "grade", "null", "summarize"]
    )
    parser.add_argument("--start", type=int, default=0, help="first null draw index")
    parser.add_argument("--draws", type=int, default=1, help="number of null draws")
    args = parser.parse_args()
    if args.mode == "precheck":
        print(json.dumps({"guard": guard_v3(), "precheck": precheck()}, indent=1))
    elif args.mode == "build":
        build()
    elif args.mode == "control":
        control()
    elif args.mode == "grade":
        grade()
    elif args.mode == "null":
        null(args.start, args.draws)
    else:
        summarize()


if __name__ == "__main__":
    main()
