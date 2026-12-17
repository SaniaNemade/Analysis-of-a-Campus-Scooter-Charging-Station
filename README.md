# Analysis of a Campus Scooter Charging Station

SYS 611 Final Project, Stevens Institute of Technology (Fall 2026)

A discrete-event simulation, coupled with a battery-charging ODE, of a paid e-scooter
charging station near the Stevens campus in Hoboken, NJ. The study asks how many charging
ports, and what session rule, keep the share of students turned away at or below 5%.

## Key results

| Policy                | Ports needed (≤ 5% turned away) |
| --------------------- | ------------------------------- |
| No limit              | 28                              |
| Release when full     | 26                              |
| 2 h time limit        | 23–24                           |
| Release at 80% charge | 21                              |
| **1.5 h time limit**  | **20**                          |

- **Recommendation:** about 24 ports that release each scooter once it reaches 80% charge.
  This works for every scooter fleet tested (five common models): under 5% turned away and
  about the same charge as no limit, with 2–7 fewer ports.
- If nearly all scooters charge fast (Hiboy S2 type), a 1.5-hour limit with 20 ports is the
  cheapest option (4.7% turned away, 95% CI 4.4–5.0%), and it stays best at every compliance
  level tested (30–90%). With slower chargers it cuts charging short.
- A constant-rate (Erlang-B style) model would under-size the station by about 6 ports.
- Demand (scooter adoption) is the most influential input; see `results/ports_vs_adoption.csv`.
- **Verification:** generators pass KS tests; the ODE solution matches RK4 (error 1e-5); the hand
  trace matches; all 55 Erlang-B benchmark cases fall inside the simulation's 95% CI (max gap 0.16 pp).
- **Validation:** the October-calibrated arrival pattern predicts held-out November 2026 data
  (correlation 0.95, mean absolute error 0.6 pp per hour).
- Station is operationally feasible; cost and revenue were not studied.

## How to run (about 2 minutes)

Requirements: Python 3.10+, `numpy`, `scipy`, `pandas`, `matplotlib`.

```bash
pip install -r requirements.txt
python run_all.py
```

This runs six steps in order:

| Step | Script                | Produces                                                                                                                                                                                                                                                             |
| ---- | --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | `arrival_profile.py`  | Arrival pattern from the raw Citi Bike data → `data/arrival_rates_*.csv`, `data/hourly_counts_*.csv`                                                                                                                                                                 |
| 2    | `verify.py`           | Generator KS tests, ODE vs RK4, hand trace, Erlang-B benchmark for all five release rules → `results/verification.json`, `results/hand_trace.csv`, `results/erlang_b_check.csv`                                                                                      |
| 3    | `validate.py`         | Held-out November 2026 comparison → `results/validation.json`                                                                                                                                                                                                        |
| 4    | `experiments.py`      | Replication count, ports × time-limit scenarios, paired differences, time of day, sensitivity, ports vs adoption → `results/scenarios.csv`, `results/paired_differences.csv`, `results/sensitivity.csv`, `results/ports_vs_adoption.csv`, `results/experiments.json` |
| 5    | `model_comparison.py` | Alternative arrival and variability models (scored on November) and release policies → `results/model_comparison_*.csv`                                                                                                                                              |
| 6    | `fleet_comparison.py` | Same study for five scooter models (Gotrax GXL V2, Hiboy S2, Segway Max G30LP, Xiaomi 4 Pro, Segway Max G30P) → `results/fleet_comparison.csv`, `results/fleet_by_model.csv`, `results/fleet_threshold_check.csv`                                                    |

All figures are saved to `figures/`.

To redraw the report diagrams (system boundary and activity flowchart):

```bash
python diagrams/draw_diagrams.py
```

### Google Colab

```python
!git clone https://github.com/SaniaNemade/Analysis-of-a-Campus-Scooter-Charging-Station.git
%cd Analysis-of-a-Campus-Scooter-Charging-Station
!python run_all.py
```

## Repository layout

```
scootersim/
  generators.py   inverse-transform generators: exponential, triangular, lognormal,
                  non-homogeneous Poisson arrivals (time inversion), daily demand level
  charging.py     CC–CV charging ODE: exact solution, RK4 check, time-to-charge
  model.py        event-list simulation of one weekday (ARRIVE / UNPLUG events),
                  time-limit and charge-based release policies
  params.py       base-case parameters, daily demand, scooter models and fleets
  runner.py       independent random streams, common random numbers, 95% CIs
  style.py        figure style
data/             raw Citi Bike files (data/raw/) and processed arrival data
diagrams/         scripts for the system-boundary and flowchart diagrams
figures/          all figures
results/          all numerical results (CSV / JSON)
```

## Model summary

- **Arrivals:** non-homogeneous Poisson process; hourly shape from weekday e-bike arrivals at
  the four Citi Bike stations bordering Stevens (Oct 2026), scaled to
  8,367 students × 2.6% adoption × 0.8 on campus × 0.5 needing a charge ≈ 87 per weekday,
  with a LogNormal daily demand level (CV 0.092).
- **Charge on arrival:** Triangular(5%, 25%, 50%).
- **Time on campus:** LogNormal, median 2.5 h.
- **Charging:** constant-current / constant-voltage ODE, 0→99% in 4 h (Hiboy S2: 3–5 h).
  In the fleet study each student's scooter model is drawn at random (inverse transform of a
  discrete distribution) and charges at that model's speed (4–8.5 h for a full charge).
- **Station:** c ports, no queue (students who find no free port go to class).
- **Policies:** no limit, fixed time limits (1.5 / 2 / 3 h), or release at a target charge;
  70% of students comply with the rule.
- **Success:** leaving with at least 50% charge (full-speed ride home).

## Reproducibility

All randomness comes from `numpy.random.SeedSequence` (master seed 611). Each simulated day
spawns separate streams for arrivals, daily demand level, charge on arrival, time on campus,
compliance and scooter model (the model stream is spawned last, so the base-case streams are
unchanged). The same day index uses the same streams in every scenario (common random
numbers), so re-running gives identical results.

## Data sources

- Citi Bike Jersey City trip histories, October and November 2026: https://citibikenyc.com/system-data
- Stevens Institute of Technology, Facts and Figures (Fall 2025 headcount)
- Stevens Fall 2022 Student Commute Habits Survey
- Hiboy S2 specifications and ERideHero test results
- Gotrax GXL V2, Segway Max G30LP / G30P and Xiaomi 4 Pro manufacturer specifications
- NYC DOT, _Safer Charging, Safer Deliveries_ (public e-bike charging pilot)
