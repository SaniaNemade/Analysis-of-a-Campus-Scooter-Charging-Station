"""
Model comparison: alternative model choices tested against held-out data and
their effect on the design decision.

  A. Arrival-rate model (validation): constant rate vs 2-hour blocks vs hourly NHPP,
     each fitted on October and scored on held-out November.
  B. Day-to-day variability (validation): Poisson only (CV 0) vs October CV (0.092)
     vs CV matched to November (0.143); scored on November's variance/mean.
  C. Release policy (design alternative): time limits vs releasing the port once the
     scooter reaches a target charge (auto-unlock + app alert).
Outputs: results/model_comparison_*.csv, figures/fig_compare_*.png
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

from scootersim import generators as g, params as P, runner as RN
from scootersim.style import plt, BLUE, ORANGE, GREEN, GREY, PURPLE, RED

RES, FIG, DATA = Path("results"), Path("figures"), Path("data")
base = dict(P.BASE)
h0, h1 = int(base["open_h"]), int(base["close_h"])
win = [str(h) for h in range(h0, h1)]
TARGET = 0.05

oct_c = pd.read_csv(DATA / "hourly_counts_oct2026.csv", index_col=0)[win]
nov_c = pd.read_csv(DATA / "hourly_counts_nov2026.csv", index_col=0)[win]
oct_mean = oct_c.mean(axis=0).to_numpy()
nov_share = nov_c.sum(axis=0).to_numpy() / nov_c.to_numpy().sum()
nov_daily = nov_c.sum(axis=1)


def shape_constant():
    return np.full(h1 - h0, 1.0 / (h1 - h0))


def shape_blocks(width=2):
    s = oct_mean.copy()
    for i in range(0, len(s), width):
        s[i:i + width] = s[i:i + width].mean()
    return s / s.sum()


def shape_hourly():
    return oct_mean / oct_mean.sum()


def ports_needed(p, limit, shape=None, R=600, seed=123):
    dd = RN.draw_days(p, R, seed=seed, shape=shape)
    lo, hi = 1, 150
    while lo < hi:
        mid = (lo + hi) // 2
        if RN.run(p, mid, limit, dd)[0]["p_blocked"].mean() <= TARGET:
            hi = mid
        else:
            lo = mid + 1
    return lo


def score_shape(shape, rng, D=4000):
    """Simulate October-level days with this shape; compare hourly shares with November."""
    rf = g.PiecewiseRate(oct_c.sum(axis=1).mean() * shape, h0)
    sim = np.zeros((D, h1 - h0))
    for d in range(D):
        t = g.nhpp_arrivals(rng, rf, 1.0)
        sim[d] = np.histogram(t, bins=rf.breaks_t)[0]
    boot = []
    for _ in range(2000):
        idx = rng.integers(0, D, len(nov_c))
        boot.append(sim[idx].sum(axis=0) / sim[idx].sum())
    band = np.percentile(np.array(boot), [2.5, 97.5], axis=0)
    share = sim.sum(axis=0) / sim.sum()
    return share, band


# ------------------------------------------------------------ A. arrival-rate model
rng = np.random.default_rng(611)
shapes = {"Constant rate": shape_constant(), "2-hour blocks": shape_blocks(2), "Hourly NHPP (base)": shape_hourly()}
rowsA, fitted = [], {}
for name, sh in shapes.items():
    share, band = score_shape(sh, rng)
    fitted[name] = (share, band)
    peak = sh.max() * P.daily_demand(base)           # busiest-hour arrival rate at base demand
    rowsA.append({
        "arrival model": name,
        "mean abs error vs Nov (pp)": 100 * np.abs(share - nov_share).mean(),
        "max abs error vs Nov (pp)": 100 * np.abs(share - nov_share).max(),
        "Nov hours inside 95% band": f"{int(((nov_share >= band[0]) & (nov_share <= band[1])).sum())}/{h1 - h0}",
        "peak arrivals per hour": peak,
        "ports needed (2 h limit)": ports_needed(base, 2.0, shape=sh),
    })
tabA = pd.DataFrame(rowsA)
tabA.to_csv(RES / "model_comparison_arrivals.csv", index=False)
print(tabA.round(2).to_string())

hrs = np.arange(h0, h1) + 0.5
fig, ax = plt.subplots(figsize=(4.6, 2.8))
for (name, (share, band)), col in zip(fitted.items(), [GREY, PURPLE, BLUE]):
    ax.plot(hrs, 100 * share, color=col, lw=1.6, label=name)
ax.plot(hrs, 100 * nov_share, "o", ms=4, color=ORANGE, label="November observed (held out)")
ax.set(xlabel="Hour of day", ylabel="Share of daily arrivals (%)", xticks=range(h0, h1 + 1, 2))
ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "fig_compare_arrivals.png")
plt.close(fig)

# ------------------------------------------------------------ B. day-to-day variability
lam_nov = nov_daily.mean()
cv_nov = math.sqrt(max(nov_daily.var(ddof=1) - lam_nov, 0)) / lam_nov
rowsB = []
for name, cv in [("Poisson only (CV 0)", 0.0), ("October CV (base)", base["day_cv"]), ("November-matched CV", cv_nov)]:
    rf = g.PiecewiseRate(lam_nov * shape_hourly(), h0)
    r2 = np.random.default_rng(7)
    daily = np.array([len(g.nhpp_arrivals(r2, rf, g.daily_multiplier(r2, cv))) for _ in range(4000)])
    p_cv = dict(base, day_cv=cv)
    rowsB.append({
        "variability model": name,
        "CV": cv,
        "model var/mean at Nov level": daily.var(ddof=1) / daily.mean(),
        "observed Nov var/mean": nov_daily.var(ddof=1) / lam_nov,
        "ports needed (2 h limit)": ports_needed(p_cv, 2.0),
    })
tabB = pd.DataFrame(rowsB)
tabB.to_csv(RES / "model_comparison_variability.csv", index=False)
print(tabB.round(3).to_string())

# ------------------------------------------------------------ C. release policy
R = 1000
days = RN.draw_days(base, R)
policies = {"No limit": None, "2 h limit": 2.0, "1.5 h limit": 1.5,
            "Release at 100% (full)": "soc:0.99", "Release at 80%": "soc:0.8"}
rowsC, curves = [], {}
for name, L in policies.items():
    res = []
    for c in range(8, 33, 2):
        s = RN.summarize(RN.run(base, c, L, days)[0])
        res.append({"policy": name, "ports": c, **s})
    df = pd.DataFrame(res)
    curves[name] = df
    ok = df[df["p_blocked"] <= TARGET]
    c_min = int(ok["ports"].min()) if len(ok) else None
    at = df[df["ports"] == 24].iloc[0]
    rowsC.append({"policy": name, "min ports (<=5% turned away, even counts)": c_min,
                  "turned away at 24 ports (%)": 100 * at["p_blocked"], "hw": 100 * at["p_blocked_hw"],
                  "leave with >=50% at 24 ports (%)": 100 * at["p_success"],
                  "mean plugged time (h)": at["mean_plug_h"],
                  "ports needed (exact)": ports_needed(base, L)})
tabC = pd.DataFrame(rowsC)
tabC.to_csv(RES / "model_comparison_policies.csv", index=False)
print(tabC.round(2).to_string())

# paired difference: release at 80% vs 2 h limit, both 20 ports
a = RN.run(base, 20, "soc:0.8", days)[0]["p_blocked"].to_numpy()
b = RN.run(base, 20, 2.0, days)[0]["p_blocked"].to_numpy()
m, h = RN.ci(a - b)
pd.DataFrame([{"comparison": "Release at 80% - 2 h limit, 20 ports", "diff_pp": 100 * m, "hw_pp": 100 * h}]).to_csv(
    RES / "model_comparison_paired.csv", index=False)
print(f"Release at 80% minus 2 h limit (20 ports): {100*m:.2f} +/- {100*h:.2f} pp")

cols = {"No limit": GREY, "2 h limit": BLUE, "1.5 h limit": GREEN, "Release at 100% (full)": PURPLE, "Release at 80%": RED}
fig, ax = plt.subplots(figsize=(4.6, 2.8))
for name, df in curves.items():
    ax.errorbar(df["ports"], 100 * df["p_blocked"], yerr=100 * df["p_blocked_hw"], marker="o", ms=3, capsize=2,
                color=cols[name], label=name)
ax.axhline(100 * TARGET, color="black", ls="--", lw=1)
ax.set(xlabel="Charging ports", ylabel="% turned away (95% CI)", ylim=(0, 30), xlim=(13, 33), xticks=range(14, 33, 2))
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "fig_compare_policies.png")
plt.close(fig)

# ------------------------------------------------------------ D. does the best policy depend on compliance?
rowsD = []
for q in [0.3, 0.5, 0.7, 0.9]:
    pq = dict(base, compliance=q)
    dq = RN.draw_days(pq, R)
    row = {"compliance": q}
    for name, L in [("2 h limit", 2.0), ("1.5 h limit", 1.5), ("Release at 80%", "soc:0.8")]:
        row[name + " (% turned away, 22 ports)"] = 100 * RN.run(pq, 22, L, dq)[0]["p_blocked"].mean()
    rowsD.append(row)
tabD = pd.DataFrame(rowsD)
tabD.to_csv(RES / "model_comparison_compliance.csv", index=False)
print(tabD.round(2).to_string())