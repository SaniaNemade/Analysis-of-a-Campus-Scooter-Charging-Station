"""
Battery charging dynamics: constant-current / constant-voltage (CC-CV) ODE.

State of charge S(t) in [0, 1]:
    dS/dt = r                 if S < S_cv   (constant-current phase, linear)
    dS/dt = k * (1 - S)       if S >= S_cv  (constant-voltage phase, tapering)

Defaults give a 0 -> 99% charge in 4.0 h (Hiboy S2 spec: 3-5 h; author's
observation: ~4 h):   0.8/0.32 = 2.5 h  +  ln(20)/2 = 1.5 h.
"""
import numpy as np

S_CV = 0.80          # switch from CC to CV
R_CC = 0.32          # per hour, CC phase
K_CV = 2.0           # per hour, CV phase
FULL = 0.99          # "full" for reporting time-to-full


def rates_for(full_hours):
    """Scale both phases so a 0 -> 99% charge takes `full_hours`."""
    f = 4.0 / full_hours
    return R_CC * f, K_CV * f


def dsdt(s, r=R_CC, k=K_CV):
    return r if s < S_CV else k * (1.0 - s)


def soc_after(s0, t, r=R_CC, k=K_CV):
    """Exact solution of the ODE: state of charge after t hours plugged in."""
    s0 = np.asarray(s0, dtype=float)
    t = np.asarray(t, dtype=float)
    t_cc = np.maximum(S_CV - s0, 0.0) / r            # time left in CC phase
    in_cc = t <= t_cc
    s_cc = s0 + r * t                                # still in CC
    start_cv = np.maximum(s0, S_CV)
    t_in_cv = np.maximum(t - t_cc, 0.0)
    s_cv = 1.0 - (1.0 - start_cv) * np.exp(-k * t_in_cv)
    return np.where(in_cc, s_cc, s_cv)


def soc_rk4(s0, t, r=R_CC, k=K_CV, h=1e-3):
    """Numerical (RK4) solution, used only to verify soc_after()."""
    s, n = float(s0), int(round(t / h))
    for _ in range(n):
        k1 = dsdt(s, r, k)
        k2 = dsdt(s + h * k1 / 2, r, k)
        k3 = dsdt(s + h * k2 / 2, r, k)
        k4 = dsdt(s + h * k3, r, k)
        s += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return s


def time_to_reach(s0, target, r=R_CC, k=K_CV):
    """Hours needed to go from s0 to target (inverse of soc_after)."""
    if target <= s0:
        return 0.0
    if target <= S_CV:
        return (target - s0) / r
    t_cc = max(S_CV - s0, 0.0) / r
    start = max(s0, S_CV)
    return t_cc + np.log((1 - start) / (1 - target)) / k
