"""Q4 follow-up: do the instability measures relate to MASE beyond simple features?

Reads the per-series table of the exploration run (by_series.csv) and the
training data of the exploration series. On the pseudo-training data
(the first T - h observations) of each series it computes simple features:
- noise scale (TM5, in logs),
- relative scale D: mean absolute first difference divided by the mean level
  (the denominator of MASE and of the forecast spread, relative to the level),
- length T - h.
It then reports, for each perturbation size r and type:
- the Spearman correlation of each feature with the pseudo-holdout MASE;
- the Spearman correlation with MASE of the forecast spread rescaled by the level
  instead of the MASE scale (forecast spread times D);
- the partial Spearman correlation of each instability measure with MASE given the
  features (ranks regressed on the ranks of the features, then correlated).

Usage: python confounds.py BY_SERIES_CSV [--data CSV]
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
FEATURES = ["noise_scale", "relative_scale", "length"]
MEASURES = ["selection_stability", "regime_jump_rate", "spread_alpha", "forecast_spread"]


def features(y, m, h):
    x = y[: len(y) - h]
    lx = np.log(x)
    return {
        "noise_scale": float(np.mean(np.abs(lx[m:] - lx[:-m]))),
        "relative_scale": float(np.mean(np.abs(np.diff(x))) / np.mean(x)),
        "length": len(x),
    }


def partial_spearman(a, b, controls):
    """Correlation of the ranks of a and b after regressing both on the ranks of controls."""
    Z = np.column_stack([np.ones(len(a))] + [rankdata(c) for c in controls.T])
    ra, rb = rankdata(a), rankdata(b)
    ea = ra - Z @ np.linalg.lstsq(Z, ra, rcond=None)[0]
    eb = rb - Z @ np.linalg.lstsq(Z, rb, rcond=None)[0]
    return float(np.corrcoef(ea, eb)[0, 1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("by_series")
    p.add_argument("--data", default=str(HERE / "data" / "m1_train_explore.csv"))
    a = p.parse_args()

    train = pd.read_csv(a.data)
    info = train.groupby("series")[["period", "h"]].first()
    feats = pd.DataFrame({
        s: features(g.sort_values("t")["y"].to_numpy(float), int(info.loc[s, "period"]),
                    int(info.loc[s, "h"]))
        for s, g in train.groupby("series")
    }).T
    df = pd.read_csv(a.by_series)
    df = df[(df["version"] == "pseudo") & df["mase"].notna() & df["k"].notna()]
    df = df.join(feats, on="series")
    for f in FEATURES:
        df[f] = df[f].astype(float)
    df["forecast_spread_by_level"] = df["forecast_spread"] * df["relative_scale"]

    results = []

    def add(variable, value, **cond):
        if value is not None and np.isfinite(value):
            results.append({"variable": variable, "value": float(value), "conditions": cond})

    for kind in ("all", "yearly", "quarterly", "monthly"):
        part = df[(df["type"] == kind) | (kind == "all")]
        first = part.drop_duplicates("series")
        for f in FEATURES:
            add(f"Spearman correlation of {f.replace('_', ' ')} and MASE",
                spearmanr(first[f], first["mase"]).statistic, type=kind, n=len(first))
        for r, g in part.groupby("r"):
            c = {"type": kind, "r": r}
            add("Spearman correlation of forecast spread by level and MASE",
                spearmanr(g["forecast_spread_by_level"], g["mase"]).statistic, n=len(g), **c)
            for m in MEASURES:
                sub = g[[m, "mase", *FEATURES]].dropna()
                if len(sub) > 10:
                    add(f"partial Spearman correlation of {m.replace('_', ' ')} and MASE given the features",
                        partial_spearman(sub[m].to_numpy(), sub["mase"].to_numpy(),
                                         sub[FEATURES].to_numpy()), n=len(sub), **c)

    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        with open(path, "w") as fh:
            json.dump(results, fh)
    else:
        print(pd.DataFrame(results).to_string())


if __name__ == "__main__":
    main()
