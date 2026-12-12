"""Shared code of Q9: full-pool ETS (TM20) and the DSR measures of one series."""

import warnings

import numpy as np
from explore import calibrate, draw, noise_scale, realised


def fit_cxc(y, m, h=None):
    """TM20: AICc weights and selected form; with h, also the selected and combined forecasts."""
    import smooth

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = smooth.ES(model="CXC", lags=[m], ic="AICc")
        model.fit(y)
        weights = {k: float(v) for k, v in model.ic_weights.items()}
        best = max(weights, key=weights.get)
        out = {"weights": weights, "form": best}
        if h is not None:
            out["combined"] = np.asarray(model.predict(h=h).mean, dtype=float)
            alone = smooth.ES(model=best, lags=[m], ic="AICc")
            alone.fit(y)
            out["selected"] = np.asarray(alone.predict(h=h).mean, dtype=float)
    return out


def total_variation(a, b):
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys)


def dsr_measures(y, m, base, levels, nsim, seed):
    """Selection stability, combination stability (TM22) and diagnostics at each r."""
    sigma = noise_scale(y, m)
    rows = []
    for ri, r in enumerate(levels):
        row = {"r": r}
        k, _ = calibrate(y, sigma, r, nsim, seed + 10 * ri)
        row["k"] = k
        if k is None:
            rows.append(row)
            continue
        z = draw(y, nsim, k * sigma, seed + 10 * ri + 5)
        row["realised"] = realised(y, z, sigma)
        fits, failed = [], 0
        for j in range(nsim):
            try:
                fits.append(fit_cxc(z[:, j], m))
            except Exception:  # noqa: BLE001 (a failed fit is counted)
                failed += 1
        row["failed"] = failed
        if fits:
            row["selection_stability"] = float(np.mean([f["form"] == base["form"] for f in fits]))
            row["combination_stability"] = 1 - float(np.mean(
                [total_variation(f["weights"], base["weights"]) for f in fits]))
        rows.append(row)
    return rows


def radius(rows, threshold=0.8):
    """TM23: the largest r with selection stability at least the threshold, else 0."""
    ok = [r["r"] for r in rows if r.get("selection_stability", -1) >= threshold]
    return max(ok) if ok else 0.0
