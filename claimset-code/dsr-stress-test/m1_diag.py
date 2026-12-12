"""Q9 on the exploration series (TM18), pseudo-holdout design (TM4).

For each series with enough data, on its first T - h observations: full-pool ETS
(TM20) gives the AICc weight concentration (TM21), the selected and combined
forecasts and their combination gain (TM26) on the last h; fits at the five
earlier origins give the origin stability (TM25); DSR at every perturbation size
gives the selection and combination stability (TM22) and the robustness radius
(TM23). Reads only data/m1_train_explore.csv.

Per-series values go to $CLAIMSET_RUN_DIR/by_series.csv. The results: their
summaries, and the Spearman correlations (plain, and partial given the AICc weight
concentration) of each stability measure with the origin stability and with the
combination gain, overall and by type.

Usage: python m1_diag.py [--nsim 30] [--r 0.05 0.1 0.25 0.5] [--seed 20261216]
       [--workers 4] [--limit N] [--data CSV]
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from confounds import partial_spearman
from diag_common import dsr_measures, fit_cxc, radius

ORIGINS = 5


def min_length(m):
    return max(2 * m, 8)


def one_series(task):
    series, kind, m, h, y, levels, nsim, seed = task
    T = len(y)
    head = {"series": series, "type": kind}
    if T - h - ORIGINS < min_length(m):
        return [{**head, "excluded": True}]
    x, future = y[: T - h], y[T - h:]
    scale = float(np.mean(np.abs(np.diff(x))))
    base = fit_cxc(x, m, h)
    mase_sel = float(np.mean(np.abs(future - base["selected"])) / scale)
    mase_comb = float(np.mean(np.abs(future - base["combined"])) / scale)
    same, failed_origins = [], 0
    for o in range(1, ORIGINS + 1):
        try:
            same.append(fit_cxc(x[: len(x) - o], m)["form"] == base["form"])
        except Exception:  # noqa: BLE001 (a failed fit is counted)
            failed_origins += 1
    rows = dsr_measures(x, m, base, levels, nsim, seed)
    common = {**head, "excluded": False, "form": base["form"],
              "max_weight": max(base["weights"].values()),
              "mase_selected": mase_sel, "mase_combined": mase_comb,
              "combination_gain": mase_sel - mase_comb,
              "origin_stability": float(np.mean(same)) if same else np.nan,
              "failed_origin_fits": failed_origins, "radius": radius(rows),
              "mean_selection_stability": float(np.nanmean(
                  [r.get("selection_stability", np.nan) for r in rows]))}
    return [{**common, **r} for r in rows]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nsim", type=int, default=30)
    p.add_argument("--r", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.5])
    p.add_argument("--seed", type=int, default=20261216)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--data", default=str(HERE / "data" / "m1_train_explore.csv"))
    a = p.parse_args()

    train = pd.read_csv(a.data)
    info = train.groupby("series")[["type", "period", "h"]].first().sort_index()
    tasks = []
    for i, s in enumerate(list(info.index)[: a.limit]):
        y = train.loc[train["series"] == s].sort_values("t")["y"].to_numpy(float)
        tasks.append((s, info.loc[s, "type"], int(info.loc[s, "period"]), int(info.loc[s, "h"]),
                      y, a.r, a.nsim, a.seed + 1000 * i))
    with ProcessPoolExecutor(a.workers) as ex:
        df = pd.DataFrame([r for rs in ex.map(one_series, tasks) for r in rs])
    run_dir = Path(os.environ.get("CLAIMSET_RUN_DIR", Path.cwd() / "m1_out"))
    run_dir.mkdir(exist_ok=True)
    df.to_csv(run_dir / "by_series.csv", index=False)

    results = []

    def add(variable, value, **cond):
        if value is not None and np.isfinite(value):
            results.append({"variable": variable, "value": float(value), "conditions": cond})

    add("number of series excluded as too short", df[df["excluded"]]["series"].nunique(), type="all")
    kept = df[~df["excluded"]]
    add("calibration failures", kept["k"].isna().sum(), type="all")
    add("failed ETS fits of DSR variants", kept["failed"].fillna(0).sum(), type="all")
    add("failed ETS fits at earlier origins", kept.drop_duplicates("series")["failed_origin_fits"].sum(), type="all")

    series_measures = ["radius", "mean_selection_stability", "max_weight"]
    for kind in ("all", "yearly", "quarterly", "monthly"):
        part = kept[(kept["type"] == kind) | (kind == "all")]
        one = part.drop_duplicates("series")
        c = {"type": kind}
        add("number of series", len(one), **c)
        add("mean combination gain", one["combination_gain"].mean(), **c)
        add("median combination gain", one["combination_gain"].median(), **c)
        add("mean origin stability", one["origin_stability"].mean(), **c)
        add("mean AICc weight concentration", one["max_weight"].mean(), **c)
        add("mean robustness radius", one["radius"].mean(), **c)
        for target in ("origin_stability", "combination_gain"):
            tname = target.replace("_", " ")
            for m in series_measures:
                sub = one[[m, target]].dropna()
                if len(sub) > 10:
                    add(f"Spearman correlation of {m.replace('_', ' ')} and {tname}",
                        spearmanr(sub[m], sub[target]).statistic, n=len(sub), **c)
                if m != "max_weight":
                    sub = one[[m, target, "max_weight"]].dropna()
                    if len(sub) > 10:
                        add(f"partial Spearman correlation of {m.replace('_', ' ')} and {tname} given AICc weight concentration",
                            partial_spearman(sub[m].to_numpy(), sub[target].to_numpy(),
                                             sub[["max_weight"]].to_numpy()), n=len(sub), **c)
            for r, g in part.groupby("r"):
                for m in ("selection_stability", "combination_stability"):
                    sub = g[[m, target, "max_weight"]].dropna()
                    if len(sub) > 10:
                        cr = {**c, "r": r, "n": len(sub)}
                        add(f"Spearman correlation of {m.replace('_', ' ')} and {tname}",
                            spearmanr(sub[m], sub[target]).statistic, **cr)
                        add(f"partial Spearman correlation of {m.replace('_', ' ')} and {tname} given AICc weight concentration",
                            partial_spearman(sub[m].to_numpy(), sub[target].to_numpy(),
                                             sub[["max_weight"]].to_numpy()), **cr)
        # Combination gain by tercile of the mean selection stability
        if len(one) >= 30:
            tercile = pd.qcut(one["mean_selection_stability"].rank(method="first"), 3,
                              labels=["low", "middle", "high"])
            for t, g in one.groupby(tercile, observed=True):
                add("mean combination gain", g["combination_gain"].mean(),
                    **c, tercile_of_mean_selection_stability=str(t), n=len(g))

    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        with open(path, "w") as fh:
            json.dump(results, fh)
    else:
        print(pd.DataFrame(results).to_string())


if __name__ == "__main__":
    main()
