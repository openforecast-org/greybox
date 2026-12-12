"""Pilot of the DSR stress test: time per ETS fit, failures, realised perturbation.

Reads only the training data (data/m1_train.csv). For a seeded sample of series of
each type, draws J DSR variants at each perturbation size k and fits ETS with
automatic selection to each. Writes, per type and k: the mean seconds per fit,
the number of failed fits, and the mean realised perturbation.

Usage: python pilot.py [--per-type 4] [--nsim 10] [--k 0.1 0.25 0.5 1 2]
       [--seed 20261212] [--workers 4]
"""

import argparse
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def noise_scale(y, m):
    """TM5: mean absolute lag-m differences of log y (lag 1 for m == 1)."""
    x = np.log(y)
    return float(np.mean(np.abs(x[m:] - x[:-m])))


def fit_ets(y, m):
    """TM9: smooth.ES(model="ZXZ", lags=[m], ic="AICc")."""
    import smooth

    model = smooth.ES(model="ZXZ", lags=[m], ic="AICc")
    model.fit(y)
    return model.model_name


def one_series(task):
    series, kind, m, y, ks, nsim, seed = task
    from greybox import dsrboot

    out = []
    sigma = noise_scale(y, m)
    for ki, k in enumerate(ks):
        np.random.seed(seed + ki)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            z = dsrboot(y, nsim=nsim, type="multiplicative", kind="parametric",
                        sd=k * sigma, scale=False).boot
        realised = float(np.sqrt(np.mean((np.log(z) - np.log(y)[:, None]) ** 2)) / sigma)
        seconds, failed = [], 0
        for j in range(nsim):
            t0 = time.perf_counter()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit_ets(z[:, j], m)
            except Exception:  # noqa: BLE001 (a failed fit is counted)
                failed += 1
            seconds.append(time.perf_counter() - t0)
        out.append({"series": series, "type": kind, "k": k, "realised": realised,
                    "seconds": float(np.mean(seconds)), "failed": failed})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-type", type=int, default=4)
    p.add_argument("--nsim", type=int, default=10)
    p.add_argument("--k", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0, 2.0])
    p.add_argument("--seed", type=int, default=20261212)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()

    train = pd.read_csv(HERE / "data" / "m1_train.csv")
    info = train.groupby("series")[["type", "period"]].first()
    rng = np.random.default_rng(a.seed)
    tasks = []
    for kind in ("yearly", "quarterly", "monthly"):
        names = sorted(info.index[info["type"] == kind])
        for i, s in enumerate(rng.choice(names, a.per_type, replace=False)):
            y = train.loc[train["series"] == s].sort_values("t")["y"].to_numpy(float)
            tasks.append((s, kind, int(info.loc[s, "period"]), y, a.k, a.nsim,
                          a.seed + 1000 * len(tasks)))

    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for rs in ex.map(one_series, tasks) for r in rs]
    df = pd.DataFrame(rows)
    run_dir = os.environ.get("CLAIMSET_RUN_DIR")
    if run_dir:
        df.to_csv(Path(run_dir) / "pilot_by_series.csv", index=False)

    results = []
    for (kind, k), g in df.groupby(["type", "k"]):
        cond = {"type": kind, "k": k}
        results += [
            {"variable": "seconds per ETS fit", "value": float(g["seconds"].mean()),
             "unit": "s", "conditions": cond},
            {"variable": "failed ETS fits", "value": int(g["failed"].sum()),
             "conditions": cond},
            {"variable": "realised perturbation", "value": float(g["realised"].mean()),
             "conditions": cond},
        ]
    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        with open(path, "w") as f:
            json.dump(results, f)
    else:
        print(df.groupby(["type", "k"])[["seconds", "failed", "realised"]].mean())


if __name__ == "__main__":
    main()
