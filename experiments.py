"""
Simulation study:
  1. Number of replications from a pilot run (target 95% CI half-width).
  2. Scenario grid: ports x time-limit policy (CRN across scenarios).
  3. Paired differences between alternatives (CI of the difference).
  4. Time-of-day port occupancy for the recommended designs.
  5. Sensitivity analysis (one-at-a-time) and required ports vs adoption.
Outputs: results/*.csv|json, figures/*.png
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from scootersim import params as P, runner as RN
from scootersim.style import plt, POLICY_COLORS, BLUE, ORANGE, GREY, RED, GREEN

RES, FIG = Path("results"), Path("figures")
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
base = dict(P.BASE)
POLICIES = {"No limit": None, "3 h limit": 3.0, "2 h limit": 2.0, "1.5 h limit": 1.5}
PORTS = list(range(8, 33, 2))
TARGET = 0.05            # design goal: at most 5% of students turned away
out = {}

# ------------------------------------------------------------ 1. replications
pilot_days = RN.draw_days(base, 200, seed=7)
pilot, _ = RN.run(base, 20, None, pilot_days)
s0 = pilot["p_blocked"].std(ddof=1)
h_target = 0.005
R_needed = math.ceil((1.96 * s0 / h_target) ** 2)
R = int(math.ceil(max(R_needed, 1000) / 500) * 500)
out["pilot_sd_p_blocked"] = s0
out["R_needed"] = R_needed
out["R_used"] = R
print("pilot sd", s0, "R needed", R_needed, "R used", R)

days = RN.draw_days(base, R)
out["mean_arrivals_per_day"] = float(np.mean([len(d[0]) for d in days]))

# ------------------------------------------------------------ 2. scenario grid
rows, raw = [], {}
for pol, L in POLICIES.items():
    for c in PORTS:
        df, busy = RN.run(base, c, L, days)
        raw[(pol, c)] = (df, busy)
        rows.append({"policy": pol, "ports": c, **RN.summarize(df)})
grid = pd.DataFrame(rows)
grid.to_csv(RES / "scenarios.csv", index=False)


def min_ports(g, pol):
    s = g[(g["policy"] == pol) & (g["p_blocked"] <= TARGET)]
    return int(s["ports"].min()) if len(s) else None


rec = {pol: min_ports(grid, pol) for pol in POLICIES}
out["min_ports_for_5pct"] = rec
print("min ports", rec)

fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.8))
for pol in POLICIES:
    s = grid[grid["policy"] == pol]
    ax[0].errorbar(s["ports"], 100 * s["p_blocked"], yerr=100 * s["p_blocked_hw"], marker="o", ms=3,
                   capsize=2, color=POLICY_COLORS[pol], label=pol)
    ax[1].errorbar(s["ports"], 100 * s["utilization"], yerr=100 * s["utilization_hw"], marker="o", ms=3,
                   capsize=2, color=POLICY_COLORS[pol], label=pol)
ax[0].axhline(100 * TARGET, color=RED, ls="--", lw=1)
ax[0].text(PORTS[-1], 100 * TARGET + 1, "5% target", color=RED, ha="right", fontsize=7.5)
ax[0].set(title="(a) Students turned away (no free port)", xlabel="Charging ports", ylabel="% of arrivals (95% CI)")
ax[1].set(title="(b) Port utilization, 07:00–22:00", xlabel="Charging ports", ylabel="% of port-hours busy (95% CI)")
ax[0].legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "fig_main_results.png")
plt.close(fig)

# ------------------------------------------------------------ 3. paired differences (CRN)
def paired(a, b, key="p_blocked"):
    d = raw[a][0][key].to_numpy() - raw[b][0][key].to_numpy()
    m, h = RN.ci(d)
    # same comparison without pairing (independent-sample CI), to show the CRN gain
    va, vb = raw[a][0][key].var(ddof=1), raw[b][0][key].var(ddof=1)
    h_ind = 1.96 * math.sqrt((va + vb) / len(d))
    return {"A": f"{a[0]}, {a[1]} ports", "B": f"{b[0]}, {b[1]} ports",
            "diff_pp": 100 * m, "hw_pp": 100 * h, "hw_unpaired_pp": 100 * h_ind}


comparisons = [
    (("2 h limit", 20), ("No limit", 20)),
    (("1.5 h limit", 20), ("2 h limit", 20)),
    (("3 h limit", 20), ("No limit", 20)),
    (("2 h limit", rec["2 h limit"]), ("No limit", rec["No limit"])),
    (("No limit", 24), ("No limit", 20)),
]
pdiff = pd.DataFrame([paired(a, b) for a, b in comparisons])
pdiff.to_csv(RES / "paired_differences.csv", index=False)
print(pdiff.round(2).to_string())

# ------------------------------------------------------------ 4. time-of-day occupancy
fig, ax = plt.subplots(figsize=(4.4, 2.7))
hrs = np.arange(24)
for pol, c, col in [("No limit", rec["No limit"], GREY), ("2 h limit", rec["2 h limit"], BLUE)]:
    busy = raw[(pol, c)][1]
    ax.plot(hrs + 0.5, busy.mean(axis=0), color=col, lw=1.6, label=f"{pol}, {c} ports")
    ax.fill_between(hrs + 0.5, np.percentile(busy, 10, axis=0), np.percentile(busy, 90, axis=0),
                    color=col, alpha=0.15)
    ax.axhline(c, color=col, ls=":", lw=1)
ax.set(xlim=(7, 24), ylim=(0, 34), xticks=range(7, 25, 2), xlabel="Hour of day",
       ylabel="Ports in use (mean; band = 10th–90th pct day)")
ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "fig_time_of_day.png")
plt.close(fig)
peak_busy = raw[("No limit", rec["No limit"])][1].mean(axis=0)
out["peak_occupancy_hour"] = int(np.argmax(peak_busy))

# mean plugged time per policy (for comparison with the NYC pilot, ~2 h sessions)
out["mean_plug_h"] = {pol: float(grid[(grid["policy"] == pol) & (grid["ports"] == 20)]["mean_plug_h"].iloc[0])
                      for pol in POLICIES}

# ------------------------------------------------------------ 5a. sensitivity (one at a time)
SENS_R = 1000
rec_c, rec_pol = rec["2 h limit"], "2 h limit"
oct_shape = P.arrival_shape(base, "oct2026")
nov_shape = P.arrival_shape(base, "nov2026")
flat = np.zeros_like(oct_shape)
flat[1:11] = 1.0                       # uniform 08:00-18:00 (class-day only)
flat /= flat.sum()
factors = [
    ("Scooter adoption (1.5% / 4%)", "adoption", 0.015, 0.04, None),
    ("Time on campus, median (1.5 h / 3.5 h)", "dwell_median", 1.5, 3.5, None),
    ("Compliance with limit (30% / 100%)", "compliance", 0.30, 1.00, None),
    ("Share on campus per day (60% / 100%)", "attend", 0.60, 1.00, None),
    ("Charge every other day (40% / 70% need)", "need", 0.40, 0.70, None),
    ("Day-to-day variability CV (0 / 0.30)", "day_cv", 0.0, 0.30, None),
    ("Full-charge time (3 h / 5 h)", "full_charge_h", 3.0, 5.0, None),
    ("Speed threshold (40% / 60%)", "threshold", 0.40, 0.60, None),
    ("Arrival shape (Nov / flat 08-18)", "shape", nov_shape, flat, "shape"),
]
sens_rows = []
base_days_s = RN.draw_days(base, SENS_R, seed=99)
b_rec = RN.summarize(RN.run(base, rec_c, 2.0, base_days_s)[0])
b_nol = RN.summarize(RN.run(base, rec["No limit"], None, base_days_s)[0])
for label, key, lo, hi, kind in factors:
    for level, val in [("low", lo), ("high", hi)]:
        pv = dict(base)
        shape = None
        if kind == "shape":
            shape = val
        else:
            pv[key] = val
        dd = RN.draw_days(pv, SENS_R, seed=99, shape=shape)
        r2 = RN.summarize(RN.run(pv, rec_c, 2.0, dd)[0])
        r0 = RN.summarize(RN.run(pv, rec["No limit"], None, dd)[0])
        sens_rows.append({"factor": label, "level": level,
                          "p_blocked_2h": r2["p_blocked"], "hw_2h": r2["p_blocked_hw"],
                          "p_success_2h": r2["p_success"], "p_fail_2h": 1 - r2["p_success"],
                          "p_fail_hw_2h": r2["p_success_hw"],
                          "p_blocked_nolimit": r0["p_blocked"], "hw_nolimit": r0["p_blocked_hw"]})
sens = pd.DataFrame(sens_rows)
sens.to_csv(RES / "sensitivity.csv", index=False)
out["sens_base_2h"] = b_rec
out["sens_base_nolimit"] = b_nol

wide = sens.pivot(index="factor", columns="level", values="p_fail_2h")
wide["range"] = (wide["high"] - wide["low"]).abs()
wide = wide.sort_values("range")
fig, ax = plt.subplots(figsize=(4.8, 3.0))
from matplotlib.patches import Patch
y = np.arange(len(wide))
base_v = 100 * (1 - b_rec["p_success"])
for i, (f, r) in enumerate(wide.iterrows()):
    lo, hi = 100 * r["low"], 100 * r["high"]
    # draw the bar farther from the base first so the nearer one stays visible
    for v, col in sorted([(lo, GREEN), (hi, ORANGE)], key=lambda z: -abs(z[0] - base_v)):
        ax.barh(i, v - base_v, left=base_v, color=col, alpha=0.85, height=0.6)
ax.axvline(base_v, color="black", lw=1)
ax.set_yticks(y)
ax.set_yticklabels(wide.index, fontsize=7)
ax.set(xlabel=f"% leaving without a usable charge ({rec_c} ports, 2 h limit)")
ax.legend(handles=[Patch(color=GREEN, label="First value in brackets"),
                   Patch(color=ORANGE, label="Second value in brackets"),
                   Patch(facecolor="white", edgecolor="black", label=f"Base case: {base_v:.1f}%")],
          frameon=False, fontsize=7, loc="lower right")
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(FIG / "fig_tornado.png")
plt.close(fig)

# ------------------------------------------------------------ 5b. ports needed vs adoption
ADOPT = [0.01, 0.02, 0.026, 0.03, 0.04, 0.05, 0.06]
need_rows = []
for a in ADOPT:
    pa = dict(base, adoption=a)
    dd = RN.draw_days(pa, 600, seed=123)
    for pol in ["No limit", "2 h limit", "1.5 h limit"]:
        L = POLICIES[pol]
        lo, hi = 1, 120                  # P(blocked) falls as ports rise -> bisection
        while lo < hi:
            mid = (lo + hi) // 2
            if RN.run(pa, mid, L, dd)[0]["p_blocked"].mean() <= TARGET:
                hi = mid
            else:
                lo = mid + 1
        c = lo
        need_rows.append({"adoption": a, "policy": pol, "ports_needed": c,
                          "daily_demand": P.daily_demand(pa)})
need = pd.DataFrame(need_rows)
need.to_csv(RES / "ports_vs_adoption.csv", index=False)
fig, ax = plt.subplots(figsize=(4.4, 2.7))
for pol in ["No limit", "2 h limit", "1.5 h limit"]:
    s = need[need["policy"] == pol]
    ax.plot(100 * s["adoption"], s["ports_needed"], marker="o", ms=3.5, color=POLICY_COLORS[pol], label=pol)
ax.axvline(2.6, color=GREY, ls=":", lw=1)
ax.annotate("2022 survey: 2.6%", xy=(2.6, 0.95), xycoords=("data", "axes fraction"), xytext=(3, 0),
            textcoords="offset points", fontsize=7, color=GREY, va="top")
ax.set(xlabel="Scooter adoption (% of Stevens students)", ylabel="Ports for ≤5% turned away")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
fig.savefig(FIG / "fig_ports_vs_adoption.png")
plt.close(fig)

json.dump(out, open(RES / "experiments.json", "w"), indent=2, default=float)
print(json.dumps(out, indent=2, default=float))
print(sens.round(4).to_string())
print(need.to_string())
