"""
Discrete-event simulation of a scooter charging station near campus.

Entities : students arriving with a scooter that needs charging
Resources: c charging ports
Events   : ARRIVE (student reaches the station), UNPLUG (port released)

Rules
  * Arriving student plugs in if a port is free; otherwise turned away (no queue:
    students are going to class and cannot wait).
  * Without a time limit the scooter stays plugged until the student leaves campus.
  * With a time limit L, a compliant student (prob. q) returns at L and moves the
    scooter to a regular rack; a non-compliant one leaves it until departure.
  * With a charge-based release ("soc:0.8"), a compliant student's port is freed
    as soon as the scooter reaches that charge (auto-unlock + app alert).
  * Charge gained while plugged follows the CC-CV ODE (charging.py).
  * Success = leaves with state of charge >= threshold (full speed ride home).

State variables: number of busy ports B(t); the event list.
"""
import heapq
import numpy as np

from . import generators as g
from . import charging as ch

ARRIVE, UNPLUG = 1, 0          # UNPLUG sorts first when times tie


def make_streams(seed_seq):
    """Independent random-number streams, one per stochastic process.
    Same replication seed across scenarios -> common random numbers."""
    names = ["arrivals", "day", "soc", "dwell", "comply"]
    return {n: np.random.default_rng(s) for n, s in zip(names, seed_seq.spawn(len(names)))}


def draw_day(p, rate_fn, streams):
    """All random inputs for one weekday (drawn in arrival order -> synchronized CRN)."""
    m = g.daily_multiplier(streams["day"], p["day_cv"])
    t = g.nhpp_arrivals(streams["arrivals"], rate_fn, m)
    n = len(t)
    soc0 = g.triangular_inv(streams["soc"].random(n), *p["soc_arrive"])
    dwell = g.lognormal_inv(streams["dwell"].random(n), p["dwell_median"], p["dwell_sigma"])
    comply = streams["comply"].random(n) < p["compliance"]
    return t, soc0, dwell, comply


def simulate_day(p, c, limit, day, trace=False):
    """Run one weekday. `day` = (arrival times, soc0, dwell, comply)."""
    t_arr, soc0, dwell, comply = day
    r, k = ch.rates_for(p["full_charge_h"])
    n = len(t_arr)

    events = [(t, ARRIVE, i) for i, t in enumerate(t_arr)]
    heapq.heapify(events)
    busy, last_t, busy_area = 0, p["open_h"], 0.0
    plugged = np.zeros(n, dtype=bool)
    plug_dur = np.zeros(n)
    busy_hour_area = [0.0] * 48       # busy port-hours in each clock hour
    log = []

    def accumulate(t0, t1, b):
        nonlocal busy_area
        if b == 0 or t1 <= t0:
            return
        busy_area += b * (t1 - t0)
        while t0 < t1 and t0 < 48:      # split the interval at clock-hour boundaries
            h = int(t0)
            end = min(t1, h + 1.0)
            busy_hour_area[h] += b * (end - t0)
            t0 = end

    while events:
        t, kind, i = heapq.heappop(events)
        accumulate(last_t, t, busy)
        last_t = t
        if kind == ARRIVE:
            if busy < c:
                busy += 1
                plugged[i] = True
                stay = dwell[i]
                if limit is not None and comply[i]:
                    if isinstance(limit, str):            # "soc:0.8" = release when charged to 80%
                        target = float(limit.split(":")[1])
                        stay = min(stay, ch.time_to_reach(soc0[i], target, r, k))
                    else:                                 # fixed time limit in hours
                        stay = min(stay, limit)
                plug_dur[i] = stay
                heapq.heappush(events, (t + stay, UNPLUG, i))
                if trace:
                    log.append((t, "ARRIVE", i, "plug in", busy))
            elif trace:
                log.append((t, "ARRIVE", i, "turned away", busy))
        else:
            busy -= 1
            if trace:
                log.append((t, "UNPLUG", i, "port freed", busy))

    soc_out = np.where(plugged, ch.soc_after(soc0, plug_dur, r, k), soc0)
    success = soc_out >= p["threshold"]
    open_len = p["close_h"] - p["open_h"]
    out = {
        "arrivals": n,
        "blocked": int((~plugged).sum()),
        "p_blocked": (~plugged).mean() if n else 0.0,
        "p_success": success.mean() if n else 1.0,
        "successes": int(success.sum()),
        "utilization": busy_area / (c * open_len),
        "mean_plug_h": plug_dur[plugged].mean() if plugged.any() else 0.0,
        "busy_by_hour": np.array(busy_hour_area[:24]),   # mean busy ports in each clock hour
    }
    if trace:
        out["log"] = log
        out["soc_out"] = soc_out
    return out