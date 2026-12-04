import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "src"))
import xlg14_family_screen as x14  # noqa: E402
import xlg14_luck_family as u3  # noqa: E402

from nfl_ats.cfb_features import cfb_season_partitions  # noqa: E402

OUT = ROOT / "artifacts" / "g55_x3"
CACHE = ROOT / "data" / "raw" / "open_meteo_cfb"
VENUES = ROOT / "data" / "raw" / "cfbd_venues" / "venues_20261204.json"
LANE = "docs/lanes/g55-x3-weather-stripped-efficiency-2026-12-04.md"
POWER_LANE = u3.POWER_LANE
FAMILY = "g55_x3_weather_stripped_cfb"
STREAM = 33
URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = ["wind_speed_10m", "precipitation"]
WINDOW_DAYS = 14
DELAY_SECONDS = 1.0
HOURLY_CALL_LIMIT = 5000
SECONDS_PER_CALL_AT_HOURLY_LIMIT = 3600 / HOURLY_CALL_LIMIT
NETWORK_TIMEOUT_SECONDS = 60
AGENT = "research-client/1.0"
SEASONS = x14.u1.SEASONS
REGULAR = "regular"
KINDS = ["pass", "rush"]
GAME_COLUMNS = ["n_off", "off_shift", "n_def", "def_shift", "adjusted"]
CANDIDATES = {
    "wx_net_strip": {
        "what": "season-to-date net EPA per play with each past game's fitted wind and rain "
        "shift removed from offence and defence, minus the raw net rate (positive when past "
        "weather made the team look worse).",
        "plain": "had their season numbers dragged down by past wind and rain",
        "hypothesis": "positive",
    },
    "wx_off_strip": {
        "what": "season-to-date offensive EPA per play with each past game's fitted wind and "
        "rain shift removed, minus the raw offensive rate (positive when past weather "
        "depressed the offence).",
        "plain": "had their offence's season numbers dragged down by past wind and rain",
        "hypothesis": "positive",
    },
}
NAMES = list(CANDIDATES)


def venue_table():
    rows = []
    for x in json.loads(VENUES.read_text(encoding="utf-8")):
        loc = x.get("location") or {}
        lat = x.get("latitude", loc.get("x"))
        lon = x.get("longitude", loc.get("y"))
        rows.append({"venue_id": int(x["id"]), "lat": lat, "lon": lon, "dome": x.get("dome")})
    v = pd.DataFrame(rows)
    v["lat"] = pd.to_numeric(v["lat"], errors="coerce")
    v["lon"] = pd.to_numeric(v["lon"], errors="coerce")
    return v


def schedules():
    parts = cfb_season_partitions(ROOT / "data" / "cfb", "schedules")
    cols = [
        "game_id",
        "season",
        "week",
        "season_type",
        "start_date",
        "start_time_tbd",
        "neutral_site",
        "venue_id",
        "home_id",
        "away_id",
    ]
    g = pd.concat([pd.read_parquet(parts[s], columns=cols) for s in SEASONS], ignore_index=True)
    g = g[g["season_type"].eq(REGULAR)].copy()
    g["game_id"] = pd.to_numeric(g["game_id"]).astype("int64")
    g["venue_id"] = pd.to_numeric(g["venue_id"], errors="coerce").astype("Int64")
    return g


def pbp_games():
    parts = cfb_season_partitions(ROOT / "data" / "cfb", "pbp")
    rows = []
    for s in SEASONS:
        have = set(pq.ParquetFile(parts[s]).schema_arrow.names)
        cols = [c for c in ("game_id", "seasonType", "wallclock") if c in have]
        f = pd.read_parquet(parts[s], columns=cols)
        f = f[pd.to_numeric(f["seasonType"], errors="coerce").eq(u3.REGULAR_SEASON)]
        w = (
            pd.to_datetime(f["wallclock"], utc=True, errors="coerce")
            if "wallclock" in f
            else pd.NaT
        )
        f = f.assign(w=w, game_id=pd.to_numeric(f["game_id"]).astype("int64"))
        a = f.groupby("game_id")["w"].agg(["min", "max"]).reset_index()
        a["season"] = s
        rows.append(a)
    return pd.concat(rows, ignore_index=True)


def plan():
    OUT.mkdir(parents=True, exist_ok=True)
    g = schedules()
    pg = pbp_games()
    g = g[g["game_id"].isin(pg["game_id"])].copy()
    hours = (pg["max"] - pg["min"]).dt.total_seconds() / 3600
    hours = np.sort(hours[hours > 0].to_numpy(float))
    half = len(hours) // 2
    first = int(np.argmin(hours[half:] - hours[: len(hours) - half]))
    duration = float(np.median(hours[first : first + half + 1]))
    hours = pd.Series(hours)
    v = venue_table()
    v["venue_id"] = v["venue_id"].astype("Int64")
    g = g.merge(v.drop_duplicates("venue_id"), on="venue_id", how="left")
    g["kick"] = pd.to_datetime(g["start_date"], utc=True, errors="coerce")
    tbd = g["start_time_tbd"].fillna(False).astype(bool)
    g["first_hour"] = g["kick"].dt.floor("h")
    g["last_hour"] = (g["kick"] + pd.to_timedelta(duration, unit="h")).dt.ceil("h")
    g["status"] = np.select(
        [g["lat"].isna() | g["lon"].isna(), g["dome"].eq(True), tbd | g["kick"].isna()],
        ["no_coordinates", "dome", "time_unknown"],
        "outdoor",
    )
    anchor = g.groupby("season")["first_hour"].transform("min").dt.normalize()
    o = g["status"].eq("outdoor")
    need = []
    for col in ("first_hour", "last_hour"):
        n = g.loc[o, ["season", "venue_id", "lat", "lon"]].copy()
        n["block"] = (g.loc[o, col].dt.normalize() - anchor[o]).dt.days // WINDOW_DAYS
        n["anchor"] = anchor[o]
        need.append(n)
    blocks = pd.concat(need).drop_duplicates(["season", "block", "venue_id"]).reset_index(drop=True)
    start = blocks["anchor"] + pd.to_timedelta(blocks["block"] * WINDOW_DAYS, unit="D")
    blocks["block_start"] = start.dt.strftime("%Y-%m-%d")
    blocks["block_end"] = (start + pd.to_timedelta(WINDOW_DAYS - 1, unit="D")).dt.strftime(
        "%Y-%m-%d"
    )
    blocks = blocks.drop(columns=["anchor"])
    blocks.to_parquet(OUT / "blocks.parquet", index=False)
    g = g.drop(columns=["start_date"])
    g.to_parquet(OUT / "plan.parquet", index=False)
    windows = blocks
    rep = {
        "games": len(g),
        "status": g["status"].value_counts().to_dict(),
        "dome_unknown": int(g["dome"].isna().sum()),
        "venues_outdoor": int(g.loc[g["status"].eq("outdoor"), "venue_id"].nunique()),
        "windows": len(windows),
        "game_hours_median": duration,
        "game_hours_q25_q75": [float(hours.quantile(0.25)), float(hours.quantile(0.75))],
        "games_with_wallclock_duration": len(hours),
        "per_season_games": g.groupby("season").size().to_dict(),
    }
    (OUT / "plan.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps(rep, default=str))


def cache_path(vid, a, b):
    return CACHE / f"{int(vid)}_{a}_{b}.json"


def pull():
    CACHE.mkdir(parents=True, exist_ok=True)
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    b = pd.read_parquet(OUT / "blocks.parquet")
    have = [cache_path(r.venue_id, r.block_start, r.block_end).exists() for r in b.itertuples()]
    todo = b[~np.array(have, dtype=bool)].sort_values(["block", "season", "venue_id"])
    groups = list(todo.groupby(["block", "season"], sort=False))
    print("venue blocks", len(b), "todo", len(todo), "requests", len(groups), flush=True)
    sent = stored = 0
    for (_, _), grp in groups:
        if limit is not None and sent >= limit:
            break
        q = urllib.parse.urlencode(
            {
                "latitude": ",".join(f"{x:.4f}" for x in grp["lat"]),
                "longitude": ",".join(f"{x:.4f}" for x in grp["lon"]),
                "start_date": grp["block_start"].iloc[0],
                "end_date": grp["block_end"].iloc[0],
                "hourly": ",".join(HOURLY),
                "timezone": "GMT",
            }
        )
        req = urllib.request.Request(f"{URL}?{q}", headers={"User-Agent": AGENT})
        sent += 1
        try:
            with urllib.request.urlopen(req, timeout=NETWORK_TIMEOUT_SECONDS) as resp:
                body = resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 429:
                print("rate limited; stopped; resumable; stored", stored, flush=True)
                raise SystemExit(3) from e
            print("http", e.code, grp["season"].iloc[0], grp["block_start"].iloc[0], flush=True)
            continue
        except (urllib.error.URLError, TimeoutError) as e:
            print("network", type(e).__name__, grp["block_start"].iloc[0], flush=True)
            continue
        data = json.loads(body)
        data = data if isinstance(data, list) else [data]
        if len(data) != len(grp) or any("hourly" not in x for x in data):
            print(
                "unexpected response", grp["block_start"].iloc[0], len(data), len(grp), flush=True
            )
            continue
        for r, x in zip(grp.itertuples(index=False), data, strict=True):
            cache_path(r.venue_id, r.block_start, r.block_end).write_text(
                json.dumps(x), encoding="utf-8"
            )
            stored += 1
        print(
            "request", sent, "of", len(groups), "locations", len(grp), "stored", stored, flush=True
        )
        time.sleep(max(DELAY_SECONDS, len(grp) * SECONDS_PER_CALL_AT_HOURLY_LIMIT))
    print("finished requests", sent, "stored", stored, flush=True)


def venue_series():
    by = {}
    for f in CACHE.glob("*.json"):
        h = json.loads(f.read_text(encoding="utf-8"))["hourly"]
        by.setdefault(int(f.name.split("_")[0]), []).append(
            pd.DataFrame(
                {"wind": h["wind_speed_10m"], "precip": h["precipitation"]},
                index=pd.to_datetime(h["time"], utc=True),
            ).astype(float)
        )
    out = {}
    for v, parts in by.items():
        s = pd.concat(parts).sort_index()
        out[v] = s[~s.index.duplicated()]
    return out


def game_weather(p):
    series = venue_series()
    out = []
    for r in p[p["status"].eq("outdoor")].itertuples(index=False):
        s = series.get(int(r.venue_id))
        if s is None:
            continue
        hours = int((r.last_hour - r.first_hour) / pd.Timedelta(hours=1)) + 1
        w = s.loc[r.first_hour : r.last_hour]
        if len(w) != hours or w.isna().any().any():
            continue
        out.append(
            {
                "game_id": r.game_id,
                "wind": float(w["wind"].mean()),
                "precip": float(w["precip"].iloc[1:].sum()),
            }
        )
    return pd.DataFrame(out)


def play_tables():
    parts = cfb_season_partitions(ROOT / "data" / "cfb", "pbp")
    rows = []
    cols = ["game_id", "seasonType", "pos_team_id", "def_pos_team_id", "EPA", "rush", "pass"]
    for s in SEASONS:
        f = pd.read_parquet(parts[s], columns=cols)
        f = f[pd.to_numeric(f["seasonType"], errors="coerce").eq(u3.REGULAR_SEASON)]
        ps_ = pd.to_numeric(f["pass"], errors="coerce").eq(1)
        ru = pd.to_numeric(f["rush"], errors="coerce").eq(1)
        epa = pd.to_numeric(f["EPA"], errors="coerce")
        keep = (ps_ | ru) & epa.notna() & f["pos_team_id"].notna() & f["def_pos_team_id"].notna()
        t = pd.DataFrame(
            {
                "game_id": pd.to_numeric(f.loc[keep, "game_id"]).astype("int64"),
                "off": pd.to_numeric(f.loc[keep, "pos_team_id"]).astype("int64"),
                "dfn": pd.to_numeric(f.loc[keep, "def_pos_team_id"]).astype("int64"),
                "kind": np.where(ps_[keep], "pass", "rush"),
                "epa": epa[keep],
            }
        )
        a = (
            t.groupby(["game_id", "off", "dfn", "kind"])["epa"]
            .agg(n="size", epa="sum")
            .reset_index()
        )
        a["season"] = s
        rows.append(a)
    return pd.concat(rows, ignore_index=True)


def wls(x, y, w, groups):
    xtw = x.T * w
    a = xtw @ x
    b = np.linalg.solve(a, xtw @ y)
    r = y - x @ b
    sc = pd.DataFrame(x * (w * r)[:, None]).groupby(groups).sum().to_numpy()
    ai = np.linalg.inv(a)
    return b, np.sqrt(np.diag(ai @ (sc.T @ sc) @ ai))


def fit():
    p = pd.read_parquet(OUT / "plan.parquet")
    wx = game_weather(p)
    t = play_tables()
    wx.to_parquet(OUT / "game_weather.parquet", index=False)
    t.to_parquet(OUT / "team_game_kind.parquet", index=False)
    res = {
        "games_with_weather": len(wx),
        "weather_mean_sd_q95": {
            c: [float(wx[c].mean()), float(wx[c].std()), float(wx[c].quantile(0.95))]
            for c in ("wind", "precip")
        },
        "terms": [
            "intercept",
            "wind_kmh",
            "precip_mm",
            "offense_other_games",
            "defense_other_games",
        ],
        "kinds": {},
    }
    for k in KINDS:
        a = t[t["kind"].eq(k)].copy()
        for side, col in (("off", "off"), ("def", "dfn")):
            tot = a.groupby([col, "season"])[["n", "epa"]].transform("sum")
            on = tot["n"] - a["n"]
            a[f"{side}_ctrl"] = (tot["epa"] - a["epa"]) / on.where(on > 0)
        a["y"] = a["epa"] / a["n"]
        a = a.merge(wx, on="game_id", how="inner").dropna(subset=["off_ctrl", "def_ctrl"])
        x = np.column_stack(
            [np.ones(len(a)), a["wind"], a["precip"], a["off_ctrl"], a["def_ctrl"]]
        ).astype(float)
        y = a["y"].to_numpy(float)
        w = a["n"].to_numpy(float)
        s = a["season"].to_numpy()
        gid = a["game_id"].to_numpy()
        full, se = wls(x, y, w, gid)
        folds = {}
        for h in SEASONS:
            m = s != h
            folds[str(h)] = wls(x[m], y[m], w[m], gid[m])[0][1:3].tolist()
        fa = np.array(list(folds.values()))
        res["kinds"][k] = {
            "team_games": len(a),
            "plays": int(w.sum()),
            "full": full.tolist(),
            "cluster_se": se.tolist(),
            "folds": folds,
            "fold_min_max_wind": [float(fa[:, 0].min()), float(fa[:, 0].max())],
            "fold_min_max_precip": [float(fa[:, 1].min()), float(fa[:, 1].max())],
        }
        print(
            k,
            "team-games",
            len(a),
            "plays",
            int(w.sum()),
            "wind",
            f"{full[1]:+.5f} se {se[1]:.5f}",
            "folds",
            res["kinds"][k]["fold_min_max_wind"],
            "precip",
            f"{full[2]:+.5f} se {se[2]:.5f}",
            "folds",
            res["kinds"][k]["fold_min_max_precip"],
            flush=True,
        )
    (OUT / "fit.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("games_with_weather", len(wx), res["weather_mean_sd_q95"], flush=True)


def to_date(raw):
    r = raw.reset_index(drop=True).copy()
    r["games"] = 1.0
    cols = [*GAME_COLUMNS, "games"]
    tw = r.groupby(["team", "season", "week"])[cols].sum().reset_index()
    tw = tw.sort_values(["team", "season", "week"]).reset_index(drop=True)
    pr = tw.groupby(["team", "season"])[cols].cumsum() - tw[cols]
    st = tw[["team", "season", "week"]].copy()
    st["wx_off_strip"] = (-pr["off_shift"] / pr["n_off"].where(pr["n_off"] > 0)).fillna(0.0)
    dadj = (-pr["def_shift"] / pr["n_def"].where(pr["n_def"] > 0)).fillna(0.0)
    st["wx_net_strip"] = st["wx_off_strip"] - dadj
    st["prior_games"] = pr["games"]
    st["prior_adjusted"] = pr["adjusted"]
    return r[["game_id", "team", "season", "week"]].merge(
        st, on=["team", "season", "week"], how="left"
    )


def asof_check(raw, values):
    rng = np.random.default_rng([u3.ASOF_SEED, STREAM, u3.ASOF_STREAM])
    picks = values[["season", "week"]].drop_duplicates().sample(u3.ASOF_CUTOFFS, random_state=rng)
    worst, rows, cutoffs = 0.0, 0, []
    key = ["game_id", "team"]
    for s, w in picks.itertuples(index=False):
        r2 = raw[(raw["season"] < s) | ((raw["season"] == s) & (raw["week"] <= w))].copy()
        r2.loc[(r2["season"] == s) & (r2["week"] == w), GAME_COLUMNS] = 0.0
        v2 = to_date(r2)
        a = values[(values["season"] == s) & (values["week"] == w)].set_index(key)[NAMES]
        b = v2[(v2["season"] == s) & (v2["week"] == w)].set_index(key)[NAMES].reindex(a.index)
        gap = (a - b).abs().to_numpy()
        worst = max(worst, float(np.nanmax(gap)) if gap.size else 0.0)
        worst = float("inf") if np.isnan(gap).any() else worst
        rows += len(a)
        cutoffs.append([int(s), int(w), len(a), int((a != 0).any(axis=1).sum())])
    return {
        "cutoffs": cutoffs,
        "team_games": rows,
        "max_abs_difference": worst,
        "tolerance": u3.TOLERANCE,
    }


def build():
    fj = json.loads((OUT / "fit.json").read_text(encoding="utf-8"))
    plan_all = pd.read_parquet(OUT / "plan.parquet")
    p = plan_all[["game_id", "season", "week"]]
    wx = pd.read_parquet(OUT / "game_weather.parquet")
    wxs = wx.merge(p, on="game_id", how="inner")
    t = pd.read_parquet(OUT / "team_game_kind.parquet").merge(wx, on="game_id", how="left")
    dome = t["game_id"].map(plan_all.set_index("game_id")["status"]).eq("dome").to_numpy()
    wind = t["wind"].to_numpy(float).copy()
    rain = t["precip"].to_numpy(float).copy()
    wind[dome] = 0.0
    rain[dome] = 0.0
    per = np.zeros(len(t))
    reference = {}
    for s in SEASONS:
        other = wxs[wxs["season"] != s]
        reference[str(s)] = [float(other["wind"].mean()), float(other["precip"].mean())]
    for k in KINDS:
        for s in SEASONS:
            bw, bp = fj["kinds"][k]["folds"][str(s)]
            mw, mp = reference[str(s)]
            m = (t["kind"].eq(k) & t["season"].eq(s)).to_numpy()
            per[m] = bw * (wind[m] - mw) + bp * (rain[m] - mp)
    t["adjusted"] = (~np.isnan(wind)).astype(float)
    t["shift"] = np.nan_to_num(per) * t["n"]
    g = (
        t.groupby(["game_id", "off", "dfn"])[["n", "shift", "adjusted"]]
        .agg({"n": "sum", "shift": "sum", "adjusted": "max"})
        .reset_index()
    )
    off = g.rename(columns={"off": "team", "n": "n_off", "shift": "off_shift"})[
        ["game_id", "team", "n_off", "off_shift", "adjusted"]
    ]
    dfn = g.rename(columns={"dfn": "team", "n": "n_def", "shift": "def_shift"})[
        ["game_id", "team", "n_def", "def_shift"]
    ]
    raw = off.merge(dfn, on=["game_id", "team"], how="outer").fillna(0.0)
    raw = raw.merge(p, on="game_id", how="inner")
    raw["week"] = pd.to_numeric(raw["week"]).astype(int)
    values = to_date(raw)
    check = asof_check(raw, values)
    rep = {
        "team_games": len(values),
        "nonzero_share": {n: float(values[n].ne(0).mean()) for n in NAMES},
        "sd": {n: float(values[n].std(ddof=1)) for n in NAMES},
        "correlation": float(values[NAMES].corr().iloc[0, 1]),
        "prior_adjusted_share": float(
            (
                values["prior_adjusted"] / values["prior_games"].where(values["prior_games"] > 0)
            ).mean()
        ),
        "asof_check": check,
        "out_of_season_reference_wind_precip": reference,
    }
    (OUT / "build.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep), flush=True)
    if not check["max_abs_difference"] <= u3.TOLERANCE:
        raise SystemExit("as-of check failed; screen not run")
    values.to_parquet(OUT / "team_values.parquet", index=False)


def joined(d, values):
    look = values.set_index(["game_id", "team"])
    gid = pd.to_numeric(d["game_id"]).astype("int64")
    side = {}
    for s in ("home", "away"):
        key = pd.MultiIndex.from_arrays([gid, pd.to_numeric(d[f"{s}_id"]).astype("int64")])
        side[s] = look[[*NAMES, "prior_games"]].reindex(key).reset_index(drop=True)
    both = side["home"]["prior_games"].notna() & side["away"]["prior_games"].notna()
    out = pd.DataFrame(index=d.index)
    for n in NAMES:
        out[n] = np.where(
            both.to_numpy(), side["home"][n].to_numpy() - side["away"][n].to_numpy(), 0.0
        )
    return out, int(both.sum())


def cells(m36, name, res, seasons, draws):
    spec = CANDIDATES[name]
    held = res["held_out"]
    early = res["halves"]["earlier"]["coefficient_per_sd"]
    late = res["halves"]["later"]["coefficient_per_sd"]
    survived = "yes" if res["survivor_declared"] else "no"
    verdict = (
        "It stood out from chance and earns one declared pro-football check."
        if res["survivor_declared"]
        else "No effect large enough for this test to see showed up."
    )
    out = []
    for k, units in zip(m36.SHORT, m36.METRICS, strict=True):
        out.append(
            {
                "name": f"g55_x3_weather_cfb_{name}_{units}",
                "description": (
                    f"College-first weather-stripped efficiency family, {name}: {spec['what']} "
                    "Per-play wind and rain effects on pass and rush EPA fitted "
                    "leave-one-season-out from ERA5 game-window weather (Open-Meteo archive); "
                    "values from strictly earlier weeks of the same season; home minus away; one "
                    "offset-logistic coefficient on a leave-one-season-out ridge cover probability "
                    f"with the opener as input and grade, {len(seasons)} seasons; declared sign "
                    f"{spec['hypothesis']}. Changed picks {held['changed']}, record "
                    f"{held['arm_right']}-{held['ref_right']}; coefficient per SD "
                    f"{res['coefficient_per_sd']:+.4f}; earlier and later season-half "
                    f"coefficients {early:+.4f} and {late:+.4f}; this metric sits at percentile "
                    f"{res['null_percentile'][k]:.1f} of {draws} within-season shuffles of the "
                    "same column; in-sample minus held-out "
                    f"{res['in_sample_minus_held_out'][k]:+.6f}."
                ),
                "source": LANE,
                "effect": round(held[k]["effect"], 6),
                "effect_units": units,
                "classification": "unresolved_below_power",
                "league": "cfb",
                "season_start": int(seasons[0]),
                "season_end": int(seasons[-1]),
                "family": FAMILY,
                "category": "environment",
                "classification_evidence": (
                    "No resolved wrong sign for the declared weather-stripping mechanism, "
                    "split-half reliability of the trait not measured, and no positive control "
                    "bounds an effect this small: the college add-one harness shows about .08 to "
                    f".11 logit per SD four times in five ({POWER_LANE})."
                ),
                "notes": (
                    f"Family {FAMILY}: 2 candidates x 3 metrics = 6 recorded cells; 2 gating reads "
                    "(log-loss percentile in the matched null at or above 95 and equal half "
                    "signs), 4 season-half coefficients and 3 control reads; rule declared in the "
                    f"lane before any outcome was joined; survivor: {survived}."
                ),
                "interval_low": round(held[k]["low"], 6),
                "interval_high": round(held[k]["high"], 6),
                "probability_positive": round(held[k]["pp"], 4),
                "sample_games": int(res["games"]),
                "sample_blocks": len(seasons),
                "plain_summary": (
                    f"Checks whether college teams that {spec['plain']} go on to beat the opening "
                    f"spread more or less often. {verdict}"
                ),
            }
        )
    return out


def screen():
    started = time.time()
    u3.STREAM_LUCK = STREAM
    hp = u3.load_power()
    m36 = hp.M36
    d = hp.x14.cfb_frame()
    values = pd.read_parquet(OUT / "team_values.parquet")
    terms, both = joined(d, values)
    frame = pd.DataFrame(
        {
            "game_id": d["game_id"].to_numpy(),
            "season": d["season"].to_numpy(int),
            "home_covered": d["y"].to_numpy(float),
            m36.SERVED_COLUMN: expit(d["logit_p"].to_numpy(float)),
        }
    )
    for n in NAMES:
        frame[n] = terms[n].to_numpy(float)
    seasons = sorted(int(s) for s in frame["season"].unique())
    bar = 100 * m36.NOTABLE[1]
    out = {
        "family": FAMILY,
        "games": len(frame),
        "games_with_both_teams": both,
        "seasons": seasons,
        "draws": hp.DRAWS,
        "seed": [hp.SEED, STREAM],
        "survivor_rule": f"log-loss null percentile >= {bar} and equal half signs",
        "correlation_with_served_logit": {
            n: float(np.corrcoef(terms[n], d["logit_p"])[0, 1]) for n in NAMES
        },
        "candidates": {},
    }
    batch, lines = [], []
    for index, n in enumerate(NAMES):
        res, st = u3.read_candidate(hp, frame, n, index)
        if index == 0:
            out["controls"] = u3.controls(m36, st)
        del st
        res["survivor_declared"] = bool(
            res["null_percentile"]["ll"] >= bar and res["half_signs_agree"]
        )
        out["candidates"][n] = res
        batch.extend(cells(m36, n, res, seasons, hp.DRAWS))
        h = res["held_out"]
        lines.append(
            f"{n}: games {res['games']} nonzero {res['nonzero_games']}; changed {h['changed']} "
            f"record {h['arm_right']}-{h['ref_right']}; acc {h['acc']['effect']:+.3f} "
            f"[{h['acc']['low']:+.3f},{h['acc']['high']:+.3f}] pp {h['acc']['pp']:.3f} "
            f"pct {res['null_percentile']['acc']:.1f}; ll {h['ll']['effect']:+.6f} "
            f"[{h['ll']['low']:+.6f},{h['ll']['high']:+.6f}] pp {h['ll']['pp']:.3f} "
            f"pct {res['null_percentile']['ll']:.1f}; brier {h['brier']['effect']:+.6f} "
            f"[{h['brier']['low']:+.6f},{h['brier']['high']:+.6f}] pp {h['brier']['pp']:.3f} "
            f"pct {res['null_percentile']['brier']:.1f}; null ll "
            f"[{res['null']['ll']['q05']:+.6f},{res['null']['ll']['q95']:+.6f}]; in-sample ll "
            f"{res['in_sample']['ll']:+.6f} gap {res['in_sample_minus_held_out']['ll']:+.6f}; "
            f"coef {res['coefficient_per_sd']:+.4f} "
            f"folds {res['folds_with_full_sign']}/{len(seasons)}; "
            f"halves {res['halves']['earlier']['coefficient_per_sd']:+.4f} / "
            f"{res['halves']['later']['coefficient_per_sd']:+.4f}; "
            f"survivor {res['survivor_declared']}"
        )
        print(lines[-1], f"{time.time() - started:.0f}s", flush=True)
    out["survivors"] = [n for n in NAMES if out["candidates"][n]["survivor_declared"]]
    c = out["controls"]
    lines.append(
        "controls: "
        + "; ".join(f"{k} acc {v['accuracy']:.4f} ll {v['log_loss']:.6f}" for k, v in c.items())
    )
    lines.append(
        f"survivors: {out['survivors']}; both-team games {both} of {len(frame)}; "
        f"corr {out['correlation_with_served_logit']}"
    )
    print(lines[-2], lines[-1], sep="\n", flush=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "weak_signals_batch.json").write_text(
        json.dumps({"cells": batch}, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    {"plan": plan, "pull": pull, "fit": fit, "build": build, "screen": screen}[sys.argv[1]]()
