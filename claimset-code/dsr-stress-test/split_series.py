"""Split the M1 series into an exploration set and a confirmation set.

Stratified by type: a third of the series of each type (rounded) goes to
exploration, the rest to confirmation. The series the pilot (RN2) used go to
exploration first, since that run has already looked at them; the others are
drawn at random with a fixed seed. Writes the training periods of each set to
data/m1_train_explore.csv and data/m1_train_confirm.csv. The results are the
counts of series by type and set.

Usage: python split_series.py PILOT_BY_SERIES_CSV [--seed 20261213]
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pilot")
    p.add_argument("--seed", type=int, default=20261213)
    a = p.parse_args()

    train = pd.read_csv(HERE / "data" / "m1_train.csv")
    pilot = set(pd.read_csv(a.pilot)["series"])
    info = train.groupby("series")["type"].first()
    rng = np.random.default_rng(a.seed)

    explore = []
    for kind in ("yearly", "quarterly", "monthly"):
        names = sorted(info.index[info == kind])
        size = round(len(names) / 3)
        forced = [s for s in names if s in pilot]
        rest = [s for s in names if s not in pilot]
        explore += forced + list(rng.choice(rest, size - len(forced), replace=False))

    in_explore = train["series"].isin(explore)
    train[in_explore].to_csv(HERE / "data" / "m1_train_explore.csv", index=False)
    train[~in_explore].to_csv(HERE / "data" / "m1_train_confirm.csv", index=False)

    results = []
    for name, part in (("exploration", train[in_explore]), ("confirmation", train[~in_explore])):
        counts = part.groupby("type")["series"].nunique()
        for kind, n in counts.items():
            results.append({"variable": "number of series", "value": int(n),
                            "conditions": {"set": name, "type": kind}})
        results.append({"variable": "number of pilot series",
                        "value": int(part["series"].isin(pilot).groupby(part["series"]).first().sum()),
                        "conditions": {"set": name, "type": "all"}})
    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        with open(path, "w") as f:
            json.dump(results, f)


if __name__ == "__main__":
    main()
