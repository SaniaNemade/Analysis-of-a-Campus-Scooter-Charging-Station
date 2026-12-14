"""Replication runner: independent streams per replication, common random
numbers (CRN) across scenarios, summaries with 95% confidence intervals."""
import numpy as np
import pandas as pd

from . import params as P
from . import model as M

MASTER_SEED = 611


def draw_days(p, R, seed=MASTER_SEED, shape=None):
    """Pre-draw R independent weekdays. Replication j always uses child seed j,
    so every scenario sees the same students on day j (CRN)."""
    rf = P.rate_function(p, shape=shape)
    children = np.random.SeedSequence(seed).spawn(R)
    return [M.draw_day(p, rf, M.make_streams(s)) for s in children]


def run(p, c, limit, days):
    rows = [M.simulate_day(p, c, limit, d) for d in days]
    busy = np.array([r.pop("busy_by_hour") for r in rows])
    return pd.DataFrame(rows), busy


def ci(x):
    x = np.asarray(x, dtype=float)
    m, s = x.mean(), x.std(ddof=1)
    h = 1.96 * s / np.sqrt(len(x))
    return m, h


def summarize(df, keys=("p_blocked", "p_success", "utilization", "blocked", "mean_plug_h")):
    out = {}
    for k in keys:
        m, h = ci(df[k])
        out[k] = m
        out[k + "_hw"] = h
    return out
