"""Q9 in simulation (TM27): does DSR selection stability agree with the true one (TM24)?

For each of the 26 settings: simulate N independent samples, select a form on each
with full-pool ETS (TM20), and estimate the true selection stability. Perturb the
first n of them with DSR at every perturbation size r and measure their selection
and combination stability. Reads no M1 data.

Per-sample values go to $CLAIMSET_RUN_DIR/samples.csv, per-setting ones to
settings.csv. The results: the true and the DSR stability of each setting, and
the Spearman correlations, across settings and across samples, of the DSR
measures and of the AICc weight concentration (TM21) with the true stability.

Usage: python sim_diag.py [--N 200] [--n 10] [--nsim 30] [--r 0.05 0.1 0.25 0.5]
       [--seed 20261215] [--workers 4] [--settings N]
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confounds import partial_spearman
from diag_common import dsr_measures, fit_cxc

SIGMA, LEVEL = 5.0, 100.0


def settings():
    """TM27: the 26 settings."""
    out = []
    for T in (24, 48, 96):
        for b in (0.0, 0.1, 0.3, 1.0):
            out.append({"family": "AAN", "T": T, "m": 1, "slope": b, "phi": 1.0, "amplitude": 0.0})
        for phi in (0.8, 0.95):
            out.append({"family": "AAdN", "T": T, "m": 1, "slope": 1.0, "phi": phi, "amplitude": 0.0})
    for T in (48, 96):
        for a in (0.0, 0.5, 1.0, 3.0):
            out.append({"family": "ANA", "T": T, "m": 12, "slope": 0.0, "phi": 1.0, "amplitude": a})
    return out


def simulate(s, N, seed):
    import smooth

    if s["family"] == "ANA":
        season = list(s["amplitude"] * SIGMA * np.sin(2 * np.pi * np.arange(12) / 12))
        r = smooth.sim_es(model="ANA", obs=s["T"], nsim=N, frequency=12, persistence=[0.2, 0.05],
                          initial=[LEVEL], initial_season=season, seed=seed, sd=SIGMA)
    else:
        r = smooth.sim_es(model=s["family"], obs=s["T"], nsim=N, frequency=1,
                          persistence=[0.3, 0.02], phi=s["phi"],
                          initial=[LEVEL, s["slope"] * SIGMA], seed=seed, sd=SIGMA)
    return np.asarray(r.data, dtype=float).reshape(s["T"], N)


def one_setting(task):
    i, s, N, n, levels, nsim, seed = task
    Y = simulate(s, N, seed)
    forms, positive = [], Y.min(axis=0) > 0
    for j in range(N):
        try:
            forms.append(fit_cxc(Y[:, j], s["m"])["form"])
        except Exception:  # noqa: BLE001 (a failed fit is counted)
            forms.append(None)
    valid = [f for f in forms if f is not None]
    counts = pd.Series(valid).value_counts()
    Nv = len(valid)
    true = float((counts * (counts - 1)).sum() / (Nv * (Nv - 1)))
    setting = {"setting": i, **s, "true_stability": true, "failed_fits": N - Nv,
               "nonpositive_samples": int((~positive).sum()), "modal_form": counts.index[0],
               "modal_share": float(counts.iloc[0] / Nv)}
    samples = []
    for j in [j for j in range(N) if forms[j] is not None and positive[j]][:n]:
        y = Y[:, j]
        base = fit_cxc(y, s["m"])
        # Leave-one-out reliability of this sample's choice: p_{f0} (TM24)
        reliability = float((counts.get(base["form"], 0) - (forms[j] == base["form"])) / (Nv - 1))
        rows = dsr_measures(y, s["m"], base, levels, nsim, seed + 7919 * (j + 1))
        for row in rows:
            samples.append({"setting": i, "sample": j, "form": base["form"],
                            "max_weight": max(base["weights"].values()),
                            "reliability": reliability, **row})
    return setting, samples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--N", type=int, default=200)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--nsim", type=int, default=30)
    p.add_argument("--r", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.5])
    p.add_argument("--seed", type=int, default=20261215)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--settings", type=int, default=None)
    a = p.parse_args()

    tasks = [(i, s, a.N, a.n, a.r, a.nsim, a.seed + 100003 * i)
             for i, s in enumerate(settings()[: a.settings])]
    with ProcessPoolExecutor(a.workers) as ex:
        parts = list(ex.map(one_setting, tasks))
    st = pd.DataFrame([s for s, _ in parts])
    sm = pd.DataFrame([r for _, rs in parts for r in rs])
    run_dir = Path(os.environ.get("CLAIMSET_RUN_DIR", Path.cwd() / "sim_out"))
    run_dir.mkdir(exist_ok=True)
    st.to_csv(run_dir / "settings.csv", index=False)
    sm.to_csv(run_dir / "samples.csv", index=False)

    results = []

    def add(variable, value, **cond):
        if value is not None and np.isfinite(value):
            results.append({"variable": variable, "value": float(value), "conditions": cond})

    add("failed ETS fits in the true-stability samples", st["failed_fits"].sum(), setting="all")
    add("samples with a non-positive value", st["nonpositive_samples"].sum(), setting="all")
    add("calibration failures", sm["k"].isna().sum(), setting="all")
    add("failed ETS fits of DSR variants", sm["failed"].fillna(0).sum(), setting="all")
    for _, s in st.iterrows():
        c = {"setting": int(s["setting"]), "family": s["family"], "T": int(s["T"]),
             "slope": s["slope"], "phi": s["phi"], "amplitude": s["amplitude"]}
        add("true selection stability", s["true_stability"], **c)
        g = sm[sm["setting"] == s["setting"]]
        add("mean AICc weight concentration", g.drop_duplicates("sample")["max_weight"].mean(), **c)
        for r, gr in g.groupby("r"):
            add("mean selection stability", gr["selection_stability"].mean(), r=r, **c)

    per = sm.groupby(["setting", "r"])[["selection_stability", "combination_stability"]].mean().reset_index()
    per = per.merge(st[["setting", "true_stability"]], on="setting")
    mw = sm.drop_duplicates(["setting", "sample"]).groupby("setting")["max_weight"].mean()
    add("Spearman correlation across settings of AICc weight concentration and true selection stability",
        spearmanr(mw.loc[st["setting"]], st["true_stability"]).statistic, level="setting", n=len(st))
    for r, g in per.groupby("r"):
        c = {"level": "setting", "r": r, "n": len(g)}
        add("Spearman correlation across settings of selection stability and true selection stability",
            spearmanr(g["selection_stability"], g["true_stability"]).statistic, **c)
        add("Spearman correlation across settings of combination stability and true selection stability",
            spearmanr(g["combination_stability"], g["true_stability"]).statistic, **c)
        add("mean selection stability minus true selection stability",
            float((g["selection_stability"] - g["true_stability"]).mean()), **c)
    first = sm.drop_duplicates(["setting", "sample"])
    add("Spearman correlation across samples of AICc weight concentration and reliability",
        spearmanr(first["max_weight"], first["reliability"]).statistic, level="sample", n=len(first))
    for r, g in sm.groupby("r"):
        g = g.dropna(subset=["selection_stability"])
        c = {"level": "sample", "r": r, "n": len(g)}
        add("Spearman correlation across samples of selection stability and reliability",
            spearmanr(g["selection_stability"], g["reliability"]).statistic, **c)
        add("Spearman correlation across samples of combination stability and reliability",
            spearmanr(g["combination_stability"], g["reliability"]).statistic, **c)
        add("partial Spearman correlation across samples of selection stability and reliability given AICc weight concentration",
            partial_spearman(g["selection_stability"].to_numpy(), g["reliability"].to_numpy(),
                             g[["max_weight"]].to_numpy()), **c)

    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        with open(path, "w") as fh:
            json.dump(results, fh)
    else:
        print(pd.DataFrame(results).to_string())


if __name__ == "__main__":
    main()
