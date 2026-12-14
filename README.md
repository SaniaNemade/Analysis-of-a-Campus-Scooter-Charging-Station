# Charge While You Learn — SYS 611 Final Project

Discrete-event simulation (with a CC–CV charging ODE) of a scooter charging
station near Stevens Institute of Technology. Finds how many ports and what
session time limit keep the share of students turned away at or below 5%.

## How to run (about 1 minute in total)

Requirements: Python 3.10+, `numpy`, `scipy`, `pandas`, `matplotlib`
(`pip install -r requirements.txt`). Graphviz `dot` is only needed to redraw Figure 1.

```
python run_all.py
```

This runs, in order:

| Step | Script | Produces |
| --- | --- | --- |
| 1 | `arrival_profile.py` | `data/arrival_rates_*.csv`, `data/hourly_counts_*.csv` from the raw Citi Bike files in `data/raw/` |
| 2 | `verify.py` | generator KS tests, ODE vs RK4, hand trace, Erlang-B benchmark → `results/verification.json`, `results/hand_trace.csv`, `results/erlang_b_check.csv`, Figures 2–4 |
| 3 | `validate.py` | held-out November comparison → `results/validation.json`, Figure 5 |
| 4 | `experiments.py` | replication count, scenario grid, paired differences, time-of-day, sensitivity, ports vs adoption → `results/*.csv`, `results/experiments.json`, Figures 6–9 |

Figure 1 (model diagram): `dot -Tpng -Gdpi=220 diagrams/model_activity.dot -o figures/fig_model_diagram.png`

### Google Colab

1. Upload the zip, then in a cell: `!unzip -q scooter_station_sim.zip && %cd scooter_station_sim`
2. `!python run_all.py`
3. Figures are in `figures/`, numbers in `results/`.

## Code layout

```
scootersim/
  generators.py  inverse-transform generators: exponential, triangular, lognormal, NHPP (time inversion), daily level
  charging.py    CC–CV ODE: exact solution, RK4 check, time-to-charge
  model.py       event-list simulation of one weekday (ARRIVE / UNPLUG events)
  params.py      base-case parameters and demand calculation
  runner.py      independent streams per replication, common random numbers, 95% CIs
  style.py       figure style
```

## Reproducibility

All randomness comes from `numpy.random.SeedSequence` (master seed 611). Each
replication day spawns separate streams for arrivals, daily level, charge on
arrival, time on campus and compliance; the same day index uses the same streams
in every scenario (common random numbers). Re-running gives identical results.

## Data

`data/raw/JC-202610-citibike-tripdata.zip`, `JC-202611-citibike-tripdata.zip`:
Citi Bike Jersey City trip histories, https://citibikenyc.com/system-data
