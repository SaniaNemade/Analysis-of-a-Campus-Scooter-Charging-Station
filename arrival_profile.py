"""
Step 1 - Real anchor: weekday e-bike arrivals at Citi Bike stations bordering
Stevens (Citi Bike JC trip data).
  October 2026  -> calibration (shape of the arrival-rate curve, day-to-day CV)
  November 2026 -> validation (held out)
Reads data/raw/JC-2026{10,11}-citibike-tripdata.zip
Writes data/arrival_rates_*.csv, data/hourly_counts_*.csv, figures/fig_arrival_profile.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scootersim.style import plt, BLUE, ORANGE

RAW, DATA, FIG = Path("data/raw"), Path("data"), Path("figures")
FIG.mkdir(exist_ok=True)

STEVENS_STATIONS = [
    "Stevens - River Ter & 6 St",
    "8 St & Washington St",
    "4 St & River St",
    "11 St & Washington St",
]
EXCLUDE_DATES = set(pd.to_datetime(["2026-11-25", "2026-11-26", "2026-11-27"]).date)  # Thanksgiving break


def hourly_counts(path):
    df = pd.read_csv(path, parse_dates=["ended_at"],
                     usecols=["rideable_type", "ended_at", "end_station_name"])
    df = df[df["end_station_name"].isin(STEVENS_STATIONS) & (df["rideable_type"] == "electric_bike")]
    df = df[df["ended_at"].dt.dayofweek < 5]
    df["date"] = df["ended_at"].dt.date
    df = df[~df["date"].isin(EXCLUDE_DATES)]
    df["hour"] = df["ended_at"].dt.hour
    days = sorted(df["date"].unique())
    return (df.groupby(["date", "hour"]).size().unstack(fill_value=0)
              .reindex(index=days, columns=range(24), fill_value=0))


def summary(counts):
    n = len(counts)
    m, se = counts.mean(axis=0), counts.std(axis=0, ddof=1) / np.sqrt(n)
    return pd.DataFrame({"mean_per_hour": m, "se": se, "ci95_low": m - 1.96 * se, "ci95_high": m + 1.96 * se})


if __name__ == "__main__":
    out = {}
    for tag, fname in [("oct2026", "JC-202610-citibike-tripdata.zip"), ("nov2026", "JC-202611-citibike-tripdata.zip")]:
        c = hourly_counts(RAW / fname)
        c.to_csv(DATA / f"hourly_counts_{tag}.csv")
        s = summary(c)
        s.round(4).to_csv(DATA / f"arrival_rates_{tag}.csv", index_label="hour")
        d = c.sum(axis=1)
        print(f"{tag}: weekdays={len(c)}, mean/day={d.mean():.1f}, var/mean={d.var(ddof=1)/d.mean():.2f}")
        out[tag] = (s, len(c))

    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    hrs = np.arange(24)
    for (tag, label, col) in [("oct2026", "Oct 2026 (calibration)", BLUE), ("nov2026", "Nov 2026 (validation, held out)", ORANGE)]:
        s, n = out[tag]
        ax.plot(hrs, s["mean_per_hour"], marker="o", ms=3, color=col, label=f"{label}, n={n} weekdays")
        ax.fill_between(hrs, s["ci95_low"], s["ci95_high"], color=col, alpha=0.18)
    ax.axvspan(7, 22, color="0.85", alpha=0.35, zorder=0, label="Station hours modeled (07–22)")
    ax.set(xticks=range(0, 24, 2), xlabel="Hour of day", ylabel="E-bike arrivals per hour (mean, 95% CI)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_arrival_profile.png")
