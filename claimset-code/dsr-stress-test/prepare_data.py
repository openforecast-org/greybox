"""Split M1 (fcompdata) into the training periods and the holdout test periods.

Writes data/m1_train.csv and data/m1_holdout.csv (long format: series, type,
period, h, t, y), next to this script. The holdout file is declared on the
study's questions and no exploratory run may read it. The results are only
the counts of series by type, and the training lengths.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from fcompdata import M1

here = Path(__file__).resolve().parent
(here / "data").mkdir(exist_ok=True)

train, holdout = [], []
for i in range(1, len(M1) + 1):
    s = M1[i]
    x = np.asarray(s.x, dtype=float)
    xx = np.asarray(s.xx, dtype=float)
    common = {"series": s.sn, "type": s.type, "period": int(s.period), "h": int(s.h)}
    train += [{**common, "t": t + 1, "y": v} for t, v in enumerate(x)]
    holdout += [{**common, "t": len(x) + t + 1, "y": v} for t, v in enumerate(xx)]

train_df = pd.DataFrame(train)
holdout_df = pd.DataFrame(holdout)
train_df.to_csv(here / "data" / "m1_train.csv", index=False)
holdout_df.to_csv(here / "data" / "m1_holdout.csv", index=False)

results = []
lengths = train_df.groupby(["type", "series"]).size()
for kind, n in lengths.groupby(level=0):
    results.append({"variable": "number of series", "value": int(n.size),
                    "conditions": {"type": kind}})
    for stat, value in (("minimum", n.min()), ("median", n.median()),
                        ("maximum", n.max())):
        results.append({"variable": "training length", "value": float(value),
                        "conditions": {"type": kind, "statistic": stat}})

path = os.environ.get("CLAIMSET_RESULTS")
if path:
    with open(path, "w") as f:
        json.dump(results, f)
