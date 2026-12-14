"""Base-case parameters. Sources are listed in the report's parameter table."""
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

BASE = {
    # --- demand ---------------------------------------------------------
    "students": 8367,          # Stevens headcount, Fall 2025 (fact sheet)
    "adoption": 0.026,         # 2 of 76 respondents ride scooters (Stevens 2022 survey)
    "attend": 0.80,            # share of owners on campus on a given weekday (assumption)
    "need": 0.50,              # full charge lasts 2 commute days -> charge every other day (author obs.)
    "open_h": 7.0,             # station accepts arrivals 07:00-22:00
    "close_h": 22.0,
    "day_cv": 0.092,           # extra-Poisson day-to-day CV, Oct 2026 Citi Bike, 07-22 window
    # --- per-student behaviour -------------------------------------------
    "soc_arrive": (0.05, 0.25, 0.50),   # Triangular(min, mode, max) state of charge on arrival
    "dwell_median": 2.5,       # hours on campus (LogNormal median) (assumption, class blocks)
    "dwell_sigma": 0.5,        # LogNormal log-sd (assumption)
    "compliance": 0.70,        # share who return to unplug at the time limit (assumption)
    # --- scooter / charging ---------------------------------------------
    "full_charge_h": 4.0,      # 0->99% (Hiboy S2 spec 3-5 h; author obs. ~4 h)
    "threshold": 0.50,         # below ~50% speed drops to ~10 mph (author obs.)
}


def daily_demand(p):
    """Expected scooter-charging arrivals per weekday."""
    return p["students"] * p["adoption"] * p["attend"] * p["need"]


def arrival_shape(p, month="oct2026"):
    """Hourly arrival shape from Citi Bike e-bike arrivals near Stevens,
    restricted to station hours and normalised to sum to 1."""
    df = pd.read_csv(DATA / f"arrival_rates_{month}.csv")
    h0, h1 = int(p["open_h"]), int(p["close_h"])
    shape = df.set_index("hour").loc[h0:h1 - 1, "mean_per_hour"].to_numpy()
    return shape / shape.sum()


def rate_function(p, month="oct2026", shape=None):
    from .generators import PiecewiseRate
    if shape is None:
        shape = arrival_shape(p, month)
    return PiecewiseRate(daily_demand(p) * shape, p["open_h"])
