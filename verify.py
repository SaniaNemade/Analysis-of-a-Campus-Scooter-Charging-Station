"""
Verification: (1) generators reproduce their target distributions,
(2) ODE solution matches a numerical RK4 solution, (3) hand-traced example,
(4) Erlang-B analytical benchmark for a stationary special case.
Outputs go to results/ and figures/.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import quad

from scootersim import generators as g, charging as ch, model as M, params as P
from scootersim.style import plt, BLUE, ORANGE, GREEN, GREY, RED

RES, FIG = Path("results"), Path("figures")
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
p = dict(P.BASE)
rng = np.random.default_rng(2026)
N = 20000
report = {}

# ------------------------------------------------------------ 1. generators
a, m, b = p["soc_arrive"]
soc = g.triangular_inv(rng.random(N), a, m, b)
tri = stats.triang(c=(m - a) / (b - a), loc=a, scale=b - a)
report["ks_triangular_p"] = stats.kstest(soc, tri.cdf).pvalue

dwell = g.lognormal_inv(rng.random(N), p["dwell_median"], p["dwell_sigma"])
logn = stats.lognorm(s=p["dwell_sigma"], scale=p["dwell_median"])
report["ks_dwell_p"] = stats.kstest(dwell, logn.cdf).pvalue

expo = g.exponential_inv(rng.random(N), 1.0)
report["ks_exponential_p"] = stats.kstest(expo, stats.expon.cdf).pvalue

mult = np.array([g.daily_multiplier(rng, p["day_cv"]) for _ in range(N)])
report["multiplier_mean"] = mult.mean()
report["multiplier_cv"] = mult.std() / mult.mean()

# NHPP: simulated hourly counts vs target rates over many days
rf = P.rate_function(p)
D = 3000
counts = np.zeros((D, len(rf.rates)))
daily = np.zeros(D)
for d in range(D):
    t = g.nhpp_arrivals(rng, rf, 1.0)
    daily[d] = len(t)
    counts[d] = np.histogram(t, bins=rf.breaks_t)[0]
sim_mean = counts.mean(0)
sim_hw = 1.96 * counts.std(0, ddof=1) / np.sqrt(D)
report["nhpp_hours_target_inside_ci"] = int(((rf.rates >= sim_mean - sim_hw) & (rf.rates <= sim_mean + sim_hw)).sum())
report["nhpp_hours"] = len(rf.rates)
report["nhpp_daily_mean"] = daily.mean()
report["nhpp_daily_var_over_mean"] = daily.var(ddof=1) / daily.mean()
report["nhpp_target_daily"] = rf.total

fig, ax = plt.subplots(1, 4, figsize=(11.5, 3.1))
hrs = rf.breaks_t[:-1]
ax[0].bar(hrs + 0.5, sim_mean, width=0.8, color=BLUE, alpha=0.55, label="Simulated (3,000 days)")
ax[0].step(rf.breaks_t, np.r_[rf.rates, rf.rates[-1]], where="post", color=ORANGE, lw=1.6, label="Target rate")
ax[0].set(title="(a) Arrivals: NHPP by hour", xlabel="Hour of day", ylabel="Arrivals per hour")
ax[0].set_ylim(0, 16.5)
ax[0].legend(frameon=False, loc="upper left", fontsize=8.5)
x = np.linspace(0, 0.55, 300)
ax[1].hist(soc, bins=40, density=True, color=BLUE, alpha=0.55)
ax[1].plot(x, tri.pdf(x), color=ORANGE, lw=1.6)
ax[1].set(title=f"(b) Charge on arrival\nKS p = {report['ks_triangular_p']:.2f}", xlabel="State of charge", ylabel="Density")
x = np.linspace(0, 9, 300)
ax[2].hist(dwell, bins=60, range=(0, 9), density=True, color=BLUE, alpha=0.55)
ax[2].plot(x, logn.pdf(x), color=ORANGE, lw=1.6)
ax[2].set(title=f"(c) Time on campus\nKS p = {report['ks_dwell_p']:.2f}", xlabel="Hours")
x = np.linspace(0.6, 1.4, 300)
ln_s = math.sqrt(math.log(1 + p["day_cv"] ** 2))
ax[3].hist(mult, bins=50, density=True, color=BLUE, alpha=0.55)
ax[3].plot(x, stats.lognorm(s=ln_s, scale=math.exp(-ln_s ** 2 / 2)).pdf(x), color=ORANGE, lw=1.6)
ax[3].set(title=f"(d) Daily demand level\nmean {mult.mean():.3f}, CV {report['multiplier_cv']:.3f}", xlabel="Multiplier")
for a_ in ax[1:]:
    a_.grid(False)
fig.tight_layout()
fig.savefig(FIG / "fig_generators.png")
plt.close(fig)

# ------------------------------------------------------------ 2. ODE check
grid = np.linspace(0, 5, 51)
analytic = ch.soc_after(np.zeros_like(grid), grid)
numeric = np.array([ch.soc_rk4(0.0, t) for t in grid])
report["ode_max_abs_error"] = float(np.max(np.abs(analytic - numeric)))
report["time_to_full_h"] = ch.time_to_reach(0.0, ch.FULL)
report["time_25_to_50_h"] = ch.time_to_reach(0.25, 0.50)

fig, ax = plt.subplots(figsize=(4.2, 2.6))
ax.axvspan(3, 5, color=GREY, alpha=0.12, label="Hiboy S2 spec: full in 3–5 h")
for full, col, lab in [(3, GREEN, "3 h charger"), (4, BLUE, "Base: 4 h"), (5, ORANGE, "5 h charger")]:
    r, k = ch.rates_for(full)
    ax.plot(grid, ch.soc_after(np.zeros_like(grid), grid, r, k), color=col, lw=1.6, label=lab)
ax.plot(grid[::4], numeric[::4], "o", ms=3, color="black", label="RK4 check (base)")
ax.axhline(0.5, color=RED, ls="--", lw=1)
ax.text(0.05, 0.52, "50%: full-speed threshold", color=RED, fontsize=7.5)
ax.axhline(0.8, color=GREY, ls=":", lw=1)
ax.text(0.05, 0.82, "CC → CV switch (80%)", color=GREY, fontsize=7.5)
ax.set(xlabel="Hours plugged in (from empty)", ylabel="State of charge", ylim=(0, 1.02))
ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "fig_charging_ode.png")
plt.close(fig)

# ------------------------------------------------------------ 3. hand trace
pt = dict(p)
day = (np.array([8.0, 8.5, 9.5]), np.array([0.20, 0.30, 0.40]),
       np.array([1.0, 2.0, 1.0]), np.array([True, True, True]))
tr = M.simulate_day(pt, 1, None, day, trace=True)
trace_rows = [{"time": f"{int(t)}:{int(round((t % 1) * 60)):02d}", "event": e, "student": i + 1,
               "action": a_, "busy ports after": b_} for t, e, i, a_, b_ in tr["log"]]
pd.DataFrame(trace_rows).to_csv(RES / "hand_trace.csv", index=False)
report["hand_trace_soc_out"] = [round(float(s), 3) for s in tr["soc_out"]]
report["hand_trace_blocked"] = tr["blocked"]
# expected by hand: student 1 plugs 8:00-9:00 -> 0.20 + 0.32*1 = 0.52; student 2 blocked;
# student 3 plugs 9:30-10:30 -> 0.40 + 0.32 = 0.72
report["hand_trace_matches"] = bool(np.allclose(tr["soc_out"], [0.52, 0.30, 0.72]) and tr["blocked"] == 1)


# ------------------------------------------------------------ 4. Erlang-B benchmark
def erlang_b(c, a):
    b = 1.0
    for j in range(1, c + 1):
        b = a * b / (j + a * b)
    return b


lam, T = 6.0, 4000.0          # constant 6 arrivals/h over a long horizon (steady state)


def mean_plugged(L):
    """Expected time a port is held (the Erlang-B service time) under each release rule,
    with everyone following the rule: E[min(D, release time)]."""
    if L is None:
        return logn.mean()
    if isinstance(L, str):                               # release at a target charge
        target = float(L.split(":")[1])
        r, k = ch.rates_for(p["full_charge_h"])

        def e_min(t):                                    # E[min(D, t)] = integral of P(D > x)
            return quad(lambda x: logn.sf(x), 0, t)[0]
        return quad(lambda s0: e_min(ch.time_to_reach(s0, target, r, k)) * tri.pdf(s0), a, b)[0]
    return quad(lambda t: logn.sf(t), 0, L)[0]


RULES = {"none": None, "3 h": 3.0, "2 h": 2.0, "1.5 h": 1.5, "release at 80%": "soc:0.8"}
service = {name: mean_plugged(L) for name, L in RULES.items()}
pe = dict(p, open_h=0.0, close_h=T, day_cv=0.0, compliance=1.0)
rf_const = g.PiecewiseRate(np.full(int(T), lam), 0.0)
rows = []
for seed in range(5):
    streams = M.make_streams(np.random.SeedSequence([611, seed]))
    d = M.draw_day(pe, rf_const, streams)
    for c in range(6, 27, 2):
        for name, L in RULES.items():
            r = M.simulate_day(pe, c, L, d)
            rows.append({"seed": seed, "c": c, "limit": name,
                         "sim": r["p_blocked"], "erlang_b": erlang_b(c, lam * service[name])})
eb = pd.DataFrame(rows)
ebs = eb.groupby(["limit", "c"], sort=False).agg(sim=("sim", "mean"), sim_sd=("sim", "std"),
                                               erlang_b=("erlang_b", "first")).reset_index()
ebs["sim_hw"] = 1.96 * ebs["sim_sd"] / np.sqrt(5)
# a case with no turn-aways at all has a zero-width CI; count it as a match when the formula
# value is also negligible (below 0.05%)
ebs["inside_ci"] = ((ebs["erlang_b"] - ebs["sim"]).abs() <= ebs["sim_hw"]) | \
    ((ebs["sim"] == 0) & (ebs["erlang_b"] < 0.0005))
ebs.to_csv(RES / "erlang_b_check.csv", index=False)
report["erlang_max_abs_diff"] = float((ebs["sim"] - ebs["erlang_b"]).abs().max())
report["erlang_inside_ci"] = f"{int(ebs['inside_ci'].sum())}/{len(ebs)}"
report["mean_plugged_h"] = service
report["offered_load"] = {k: lam * v for k, v in service.items()}

fig, ax = plt.subplots(figsize=(4.6, 3.0))
cols = {"none": GREY, "3 h": "#7b5cc4", "2 h": BLUE, "1.5 h": GREEN, "release at 80%": RED}
for name in RULES:
    s = ebs[ebs["limit"] == name]
    ax.plot(s["c"], s["erlang_b"], color=cols[name], lw=1.4, label="no limit" if name == "none" else name)
    ax.errorbar(s["c"], s["sim"], yerr=s["sim_hw"], fmt="o", ms=3.5, color=cols[name], mfc="white",
                capsize=2)
ax.plot([], [], "o", color="black", mfc="white", ms=3.5, label="simulation (95% CI)")
ax.plot([], [], "-", color="black", lw=1.4, label="Erlang-B formula")
ax.set(xlabel="Charging ports c", ylabel="Probability turned away")
ax.legend(frameon=False, fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig(FIG / "fig_erlang_b.png")
plt.close(fig)

json.dump(report, open(RES / "verification.json", "w"), indent=2, default=float)
print(json.dumps(report, indent=2, default=float))
print(ebs.round(4).to_string())