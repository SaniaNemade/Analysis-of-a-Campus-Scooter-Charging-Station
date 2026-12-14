"""
Process generators built with inverse-transform sampling.

Every generator takes uniform random numbers U ~ U(0,1) from a numpy Generator
and maps them through the inverse CDF of the target distribution.
"""
import numpy as np
from scipy.stats import norm


# ---------------------------------------------------------------- basic inverses
def exponential_inv(u, rate):
    """Inverse CDF of Exponential(rate): F^-1(u) = -ln(1-u)/rate."""
    return -np.log1p(-u) / rate


def triangular_inv(u, a, m, b):
    """Inverse CDF of Triangular(min=a, mode=m, max=b)."""
    u = np.asarray(u, dtype=float)
    fc = (m - a) / (b - a)
    left = a + np.sqrt(u * (b - a) * (m - a))
    right = b - np.sqrt((1 - u) * (b - a) * (b - m))
    return np.where(u < fc, left, right)


def lognormal_inv(u, median, sigma):
    """Inverse CDF of LogNormal with given median and log-sd sigma.
    F^-1(u) = median * exp(sigma * Phi^-1(u))."""
    return median * np.exp(sigma * norm.ppf(u))


# ---------------------------------------------------------------- arrival process
class PiecewiseRate:
    """Piecewise-constant arrival-rate function lambda(t) (arrivals per hour).

    rates[k] applies on [t0 + k, t0 + k + 1) hours. The cumulative intensity
    Lambda(t) is piecewise linear, so it can be inverted exactly.
    """

    def __init__(self, rates, t0):
        self.rates = np.asarray(rates, dtype=float)
        self.t0 = float(t0)
        self.breaks_t = self.t0 + np.arange(len(self.rates) + 1)
        self.breaks_L = np.concatenate([[0.0], np.cumsum(self.rates)])

    @property
    def total(self):
        return self.breaks_L[-1]

    def inverse_cumulative(self, s):
        """Lambda^-1(s): exact, because Lambda is piecewise linear."""
        return np.interp(s, self.breaks_L, self.breaks_t)


def nhpp_arrivals(rng, rate_fn, multiplier=1.0):
    """Non-homogeneous Poisson arrival times by time-inversion.

    1. Generate a unit-rate Poisson process on [0, M * Lambda(T)] using
       exponential inter-arrival times (inverse transform: -ln(1-U)).
    2. Map each point back to clock time with t = Lambda^-1(s / M).
    """
    total = multiplier * rate_fn.total
    times = []
    s = 0.0
    while True:
        s += exponential_inv(rng.random(), 1.0)
        if s > total:
            break
        times.append(s / multiplier)
    return rate_fn.inverse_cumulative(np.array(times))


def daily_multiplier(rng, cv):
    """Day-to-day demand level: LogNormal with mean 1 and coefficient of variation cv.
    Captures the extra-Poisson variation seen in the Citi Bike data."""
    if cv <= 0:
        return 1.0
    sigma = np.sqrt(np.log(1 + cv ** 2))
    median = np.exp(-sigma ** 2 / 2)           # gives mean exactly 1
    return float(lognormal_inv(rng.random(), median, sigma))
