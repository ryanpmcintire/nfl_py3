import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

FIELD = Path("data/splash/field")
SEED = 20261103
B = 4000
FIRST_HALF_WEEKS = 8

parser = argparse.ArgumentParser()
parser.add_argument("--last-week", type=int, default=8)
parser.add_argument("--our-points", type=int, default=None)
parser.add_argument("--out", type=Path, default=None)
args = parser.parse_args()
L = args.last_week

d = pd.read_parquet(FIELD / f"2026_weekly_points_w01-{L:02d}.parquet")
Y = d[[f"w{i}" for i in range(1, L + 1)]].values.astype(float)
bp = pd.read_parquet(FIELD / f"2026_field_best_picks_w01-{L:02d}.parquet")
G = bp[bp["week"] <= L].groupby("week")["game_id"].nunique().sort_index().to_numpy(float)
A = Y / G
weeks = list(range(L))
h = L // 2
splits = {
    "odd_even": (weeks[0::2], weeks[1::2]),
    f"w1-{h}_v_w{h + 1}-{L}": (weeks[:h], weeks[h:]),
}
if L > FIRST_HALF_WEEKS:
    splits[f"w1-{FIRST_HALF_WEEKS}_v_w{FIRST_HALF_WEEKS + 1}-{L}"] = (
        weeks[:FIRST_HALF_WEEKS],
        weeks[FIRST_HALF_WEEKS:],
    )


def half(Yv, idx):
    return Yv[:, idx].sum(1) / G[idx].sum()


def raw_r(Yv, s):
    a, b = splits[s]
    return np.corrcoef(half(Yv, a), half(Yv, b))[0, 1]


def rel(Yv, s):
    r = raw_r(Yv, s)
    return 2 * r / (1 + r)


rng = np.random.default_rng(SEED)
pw = Y.sum(0) / (G * len(Y))
out = {}
for s in splits:
    obs = rel(Y, s)
    perm = []
    for _ in range(B):
        P = np.array([rng.permutation(r) for r in A]) * G
        perm.append(rel(P, s))
    p50 = [rel(rng.binomial(G.astype(int), 0.5, size=Y.shape).astype(float), s) for _ in range(B)]
    pm = [rel(rng.binomial(G.astype(int), pw, size=Y.shape).astype(float), s) for _ in range(B)]
    idx = rng.integers(0, len(Y), (B, len(Y)))
    bs = [rel(Y[i], s) for i in idx]
    rs = [raw_r(Y[i], s) for i in idx]
    ci = np.percentile(bs, [2.5, 97.5])

    def f(x, observed=obs):
        return (
            float(np.mean(x)),
            float(np.percentile(x, 2.5)),
            float(np.percentile(x, 97.5)),
            float(np.mean(np.array(x) >= observed)),
        )

    out[s] = {
        "weeks_a": [w + 1 for w in splits[s][0]],
        "weeks_b": [w + 1 for w in splits[s][1]],
        "obs": obs,
        "raw_r": float(raw_r(Y, s)),
        "raw_r_ci": np.percentile(rs, [2.5, 97.5]).tolist(),
        "boot_ci": ci.tolist(),
        "boot_pplus": float(np.mean(np.array(bs) > 0)),
        "perm": f(perm),
        "coin50": f(p50),
        "market_week": f(pm),
    }
tot = Y.sum(1) / G.sum()
N = G.sum()
m = tot.mean()
vb = np.mean(tot * (1 - tot) / N)
summary = {
    "last_week": L,
    "entrants": len(Y),
    "games_per_week": G.astype(int).tolist(),
    "games": int(N),
    "field_rate": float(m),
    "var_obs": float(tot.var(ddof=1)),
    "var_binom": float(vb),
    "splits": out,
}
if args.our_points is not None:
    res = {}
    for lab, r in [
        ("pt", out["odd_even"]["obs"]),
        ("hi", out["odd_even"]["boot_ci"][1]),
        ("lo", 0),
    ]:
        t2 = max(r * tot.var(ddof=1), 0)
        k = t2 / (t2 + vb)
        mu = k * (args.our_points / N - m)
        sd = np.sqrt(k * vb)
        res[lab] = {
            "tau": float(np.sqrt(t2)),
            "k": float(k),
            "post_mean_pp": float(mu * 100),
            "post_sd_pp": float(sd * 100),
            "p_gt_median": float(norm.cdf(mu / sd)) if sd > 0 else 0.5,
        }
    summary["posterior"] = res
print(json.dumps(summary, indent=1))
if args.out is not None:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1) + "\n")
