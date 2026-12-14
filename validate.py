"""
Validation against held-out real data (November 2026 Citi Bike arrivals near Stevens).
The arrival generator is calibrated on October only, then compared with November on
  (1) the time-of-day shape of arrivals (share of daily arrivals in each hour), and
  (2) day-to-day variability (variance / mean of daily counts).
Station-occupancy timing is compared with the NYC DOT pilot (afternoon peak) in experiments.py.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from scootersim import generators as g, params as P
from scootersim.style import plt, BLUE, ORANGE

RES, FIG, DATA = Path("results"), Path("figures"), Path("data")
p = dict(P.BASE)
h0, h1 = int(p["open_h"]), int(p["close_h"])
win = [str(h) for h in range(h0, h1)]

oct_c = pd.read_csv(DATA / "hourly_counts_oct2026.csv", index_col=0)[win]
nov_c = pd.read_csv(DATA / "hourly_counts_nov2026.csv", index_col=0)[win]

# ---- model calibrated on October only (shape + level + CV) -------------------
oct_daily = oct_c.sum(axis=1)
lam_oct = oct_daily.mean()
extra = max(oct_daily.var(ddof=1) - lam_oct, 0)            # variance beyond Poisson
cv_oct = np.sqrt(extra) / lam_oct
rf = g.PiecewiseRate(oct_c.mean(axis=0).to_numpy(), h0)
rng = np.random.default_rng(611)
D = 4000
sim = np.zeros((D, h1 - h0))
for d in range(D):
    t = g.nhpp_arrivals(rng, rf, g.daily_multiplier(rng, cv_oct))
    sim[d] = np.histogram(t, bins=rf.breaks_t)[0]
sim_daily = sim.sum(axis=1)
sim_share = sim.sum(axis=0) / sim.sum()

# predictive band for a month of n_nov days (bootstrap of simulated months)
n_nov = len(nov_c)
boot = []
for _ in range(2000):
    idx = rng.integers(0, D, n_nov)
    boot.append(sim[idx].sum(axis=0) / sim[idx].sum())
band = np.percentile(np.array(boot), [2.5, 97.5], axis=0)

nov_share = nov_c.sum(axis=0).to_numpy() / nov_c.to_numpy().sum()
inside = int(((nov_share >= band[0]) & (nov_share <= band[1])).sum())

nov_daily = nov_c.sum(axis=1)
rep = {
    "oct_window_mean_per_day": float(lam_oct),
    "oct_cv_extra_poisson": float(cv_oct),
    "nov_window_mean_per_day": float(nov_daily.mean()),
    "share_corr_model_vs_nov": float(np.corrcoef(sim_share, nov_share)[0, 1]),
    "share_max_abs_diff_pp": float(100 * np.abs(sim_share - nov_share).max()),
    "share_mean_abs_diff_pp": float(100 * np.abs(sim_share - nov_share).mean()),
    "nov_hours_inside_model_band": f"{inside}/{h1 - h0}",
    "evening_share_15_19_model": float(sim_share[15 - h0:19 - h0].sum()),
    "evening_share_15_19_nov": float(nov_share[15 - h0:19 - h0].sum()),
    "var_over_mean_model_at_oct_level": float(sim_daily.var(ddof=1) / sim_daily.mean()),
    "var_over_mean_oct_obs": float(oct_daily.var(ddof=1) / oct_daily.mean()),
    "var_over_mean_nov_obs": float(nov_daily.var(ddof=1) / nov_daily.mean()),
    "nov_level_vs_oct_pct": float(100 * (nov_daily.mean() / lam_oct - 1)),
}
json.dump(rep, open(RES / "validation.json", "w"), indent=2)
print(json.dumps(rep, indent=2))

hrs = np.arange(h0, h1)
fig, ax = plt.subplots(figsize=(4.4, 2.7))
ax.fill_between(hrs + 0.5, band[0] * 100, band[1] * 100, step=None, color=BLUE, alpha=0.2,
                label=f"Model (Oct-calibrated), 95% band for {n_nov} days")
ax.plot(hrs + 0.5, sim_share * 100, color=BLUE, lw=1.5)
ax.plot(hrs + 0.5, nov_share * 100, "o", ms=4, color=ORANGE, label="November observed (held out)")
ax.set(xlabel="Hour of day", ylabel="Share of daily arrivals (%)", xticks=range(h0, h1 + 1, 2))
ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "fig_validation_nov.png")
