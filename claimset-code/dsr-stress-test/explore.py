"""Exploration of Q1 to Q4 on the exploration series (TM18) only.

For each series of data/m1_train_explore.csv and each perturbation size r (TM6):
calibrate the noise share k, draw J DSR variants (TM7), fit ETS with automatic
selection (TM9) to the series and to every variant, and measure
- selection stability (TM11) and the rate of regime jumps (TM13),
- the parameter spread (TM12) of alpha, beta and gamma,
- the forecast spread (TM14), by horizon and averaged,
on two versions of the series:
- "full": all the training data (Q1 to Q3);
- "pseudo": the first T - h observations, with the MASE (TM15) of the forecasts of
  the unperturbed fit on the last h (the pseudo-holdout, TM4; Q4).

Per-series values go to $CLAIMSET_RUN_DIR/by_series.csv (and by_horizon.csv);
the results are their summaries by type and r, and for Q4 the Spearman
correlations across series between each instability measure and the MASE.

Usage: python explore.py [--nsim 30] [--r 0.05 0.1 0.25 0.5] [--seed 20261214]
       [--workers 4] [--limit N] [--data CSV]
"""

import argparse
import json
import os
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
K_LOW, K_HIGH, STEPS, TOL = 0.01, 50.0, 30, 0.02


def noise_scale(y, m):
    """TM5: mean absolute lag-m differences of log y."""
    x = np.log(y)
    return float(np.mean(np.abs(x[m:] - x[:-m])))


def draw(y, nsim, sd, seed):
    """TM7: DSR variants with noise sd, in the columns."""
    from greybox import dsrboot

    np.random.seed(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dsrboot(y, nsim=nsim, type="multiplicative", kind="parametric",
                       sd=sd, scale=False).boot


def realised(y, z, sigma):
    """TM8: RMS of the log deviations, divided by the noise scale."""
    return float(np.sqrt(np.mean((np.log(z) - np.log(y)[:, None]) ** 2)) / sigma)


def calibrate(y, sigma, r, nsim, seed):
    """TM6: bisection on log k until the realised perturbation is within TOL of r."""
    def f(k):
        return realised(y, draw(y, nsim, k * sigma, seed), sigma)

    lo, hi = np.log(K_LOW), np.log(K_HIGH)
    if f(K_LOW) > r * (1 + TOL) or f(K_HIGH) < r * (1 - TOL):
        return None, 0
    for step in range(1, STEPS + 1):
        mid = (lo + hi) / 2
        value = f(np.exp(mid))
        if abs(value / r - 1) <= TOL:
            return float(np.exp(mid)), step
        if value < r:
            lo = mid
        else:
            hi = mid
    return None, STEPS


def parse_form(name):
    """ETS(MAdM) -> ("M", "Ad", "M")."""
    body = re.match(r"ETS\((.*)\)", name).group(1)
    return body[0], body[1:-1], body[-1]


def regime_jump(a, b):
    """TM13: a trend, its damping or a seasonal component added or dropped."""
    (_, ta, sa), (_, tb, sb) = parse_form(a), parse_form(b)
    return ((ta == "N") != (tb == "N")) or (("d" in ta) != ("d" in tb)) or (
        (sa == "N") != (sb == "N"))


def fit_ets(y, m, h):
    """TM9: smooth.ES(model="ZXZ", lags=[m], ic="AICc"); form, parameters, forecasts."""
    import smooth

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = smooth.ES(model="ZXZ", lags=[m], ic="AICc")
        model.fit(y)
        forecast = np.asarray(model.predict(h=h).mean, dtype=float)
    gamma = model.persistence_seasonal_
    return {
        "form": model.model_name,
        "alpha": float(model.persistence_level_),
        "beta": None if model.persistence_trend_ is None else float(model.persistence_trend_),
        "gamma": float(gamma[0]) if gamma is not None and len(gamma) else None,
        "forecast": forecast,
    }


def iqr(values):
    v = np.array([x for x in values if x is not None], dtype=float)
    return float(np.subtract(*np.percentile(v, [75, 25]))) if len(v) > 1 else np.nan


def analyse(y, m, h, levels, nsim, seed):
    """Every measure of one version of a series at every level r."""
    sigma = noise_scale(y, m)
    scale = float(np.mean(np.abs(np.diff(y))))
    base = fit_ets(y, m, h)
    rows, horizons = [], []
    for ri, r in enumerate(levels):
        row = {"r": r, "form": base["form"], "sigma": sigma}
        k, steps = calibrate(y, sigma, r, nsim, seed + 10 * ri)
        row.update(k=k, calibration_steps=steps)
        if k is None:
            rows.append(row)
            continue
        z = draw(y, nsim, k * sigma, seed + 10 * ri + 5)
        row["realised"] = realised(y, z, sigma)
        fits, failed = [], 0
        for j in range(nsim):
            try:
                fits.append(fit_ets(z[:, j], m, h))
            except Exception:  # noqa: BLE001 (a failed fit is counted)
                failed += 1
        row["failed"] = failed
        if not fits:
            rows.append(row)
            continue
        same = [f for f in fits if f["form"] == base["form"]]
        row["selection_stability"] = len(same) / len(fits)
        row["regime_jump_rate"] = float(np.mean([regime_jump(base["form"], f["form"]) for f in fits]))
        row["n_same"] = len(same)
        for p in ("alpha", "beta", "gamma"):
            row[f"spread_{p}"] = iqr([f[p] for f in same]) if base[p] is not None else np.nan
        sd = np.std(np.vstack([f["forecast"] for f in fits]), axis=0, ddof=1) / scale
        row["forecast_spread"] = float(np.mean(sd))
        horizons += [{"r": r, "horizon": i + 1, "forecast_spread": float(v)} for i, v in enumerate(sd)]
        rows.append(row)
    return base, rows, horizons, scale


def one_series(task):
    series, kind, m, h, y, levels, nsim, seed, min_pseudo = task
    out, by_h = [], []
    _, rows, horizons, _ = analyse(y, m, h, levels, nsim, seed)
    out += [{"series": series, "type": kind, "version": "full", **r} for r in rows]
    by_h += [{"series": series, "type": kind, **r} for r in horizons]
    T = len(y)
    if T - h >= min_pseudo(m):
        base, rows, _, scale = analyse(y[:T - h], m, h, levels, nsim, seed + 500)
        mase = float(np.mean(np.abs(y[T - h:] - base["forecast"])) / scale)
        out += [{"series": series, "type": kind, "version": "pseudo", "mase": mase, **r}
                for r in rows]
    else:
        out.append({"series": series, "type": kind, "version": "pseudo", "excluded": True})
    return out, by_h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nsim", type=int, default=30)
    p.add_argument("--r", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.5])
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--data", default=str(HERE / "data" / "m1_train_explore.csv"))
    a = p.parse_args()

    train = pd.read_csv(a.data)
    info = train.groupby("series")[["type", "period", "h"]].first().sort_index()
    names = list(info.index)[: a.limit]
    tasks = []
    for i, s in enumerate(names):
        y = train.loc[train["series"] == s].sort_values("t")["y"].to_numpy(float)
        tasks.append((s, info.loc[s, "type"], int(info.loc[s, "period"]), int(info.loc[s, "h"]),
                      y, a.r, a.nsim, a.seed + 1000 * i, min_pseudo))

    with ProcessPoolExecutor(a.workers) as ex:
        parts = list(ex.map(one_series, tasks))
    df = pd.DataFrame([r for o, _ in parts for r in o])
    dh = pd.DataFrame([r for _, h in parts for r in h])
    run_dir = Path(os.environ.get("CLAIMSET_RUN_DIR", Path.cwd() / "explore_out"))
    run_dir.mkdir(exist_ok=True)
    df.to_csv(run_dir / "by_series.csv", index=False)
    dh.to_csv(run_dir / "by_horizon.csv", index=False)

    results = []

    def add(variable, value, **cond):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return
        results.append({"variable": variable, "value": float(value), "conditions": cond})

    if "excluded" not in df:
        df["excluded"] = False
    df["excluded"] = df["excluded"].fillna(False).astype(bool)
    kept = df[~df["excluded"]]
    for version in ("full", "pseudo"):
        add("number of series excluded as too short", df[(df["version"] == version) & df["excluded"]]["series"].nunique(), version=version, type="all")
        for kind in ("all", "yearly", "quarterly", "monthly"):
            part = kept[(kept["version"] == version) & ((kept["type"] == kind) | (kind == "all"))]
            for r, g in part.groupby("r"):
                c = {"version": version, "type": kind, "r": r}
                add("number of series", g["series"].nunique(), **c)
                add("calibration failures", g["k"].isna().sum(), **c)
                ok = g[g["k"].notna()]
                add("median noise share k", ok["k"].median(), **c)
                add("mean realised perturbation", ok["realised"].mean(), **c)
                add("failed ETS fits", ok["failed"].sum(), **c)
                add("mean selection stability", ok["selection_stability"].mean(), **c)
                add("share of series with selection stability 1", (ok["selection_stability"] == 1).mean(), **c)
                add("mean regime jump rate", ok["regime_jump_rate"].mean(), **c)
                for q in ("alpha", "beta", "gamma"):
                    add(f"median parameter spread of {q}", ok[f"spread_{q}"].median(), **c)
                    add(f"series with a parameter spread of {q}", ok[f"spread_{q}"].notna().sum(), **c)
                add("median forecast spread", ok["forecast_spread"].median(), **c)
                if version == "pseudo":
                    for measure in ("selection_stability", "regime_jump_rate", "spread_alpha", "forecast_spread"):
                        sub = ok[[measure, "mase"]].dropna()
                        if len(sub) > 10:
                            rho = spearmanr(sub[measure], sub["mase"]).statistic
                            add(f"Spearman correlation of {measure.replace('_', ' ')} and MASE", rho, n=len(sub), **c)
    if not dh.empty:
        for (kind, r, hz), g in dh.groupby(["type", "r", "horizon"]):
            add("median forecast spread", g["forecast_spread"].median(), version="full", type=kind, r=r, horizon=int(hz))
    pseudo = kept[(kept["version"] == "pseudo")].drop_duplicates("series")
    for kind in ("all", "yearly", "quarterly", "monthly"):
        part = pseudo[(pseudo["type"] == kind) | (kind == "all")]
        add("mean MASE", part["mase"].mean(), version="pseudo", type=kind)
        add("median MASE", part["mase"].median(), version="pseudo", type=kind)

    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        with open(path, "w") as f:
            json.dump(results, f)
    else:
        print(pd.DataFrame(results).to_string())


def min_pseudo(m):
    """The shortest pseudo-training data fitted: two seasonal cycles, and at least 8."""
    return max(2 * m, 8)


if __name__ == "__main__":
    main()
