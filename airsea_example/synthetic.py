"""
synthetic.py — two synthetic datasets that share their marginals and differ only in dependence.

Created: 2026-12-11
Goal:
    Show Sklar's theorem at work. Draw the four sampled drivers (sea
    temperature, air-sea temperature difference, relative humidity, wind
    speed) from the same truncated-normal marginals twice: once composed with
    a Student-t copula fitted to the observations, and once with the
    independence copula. Heights are drawn uniformly over 2-25 m in both.

Inputs:  data/driver_fit.json (marginal parameters and a Kendall's tau
         matrix, written by scripts/fit_drivers.py from the public NOAA PSL
         ship record).
Outputs: dict of numpy arrays: tsea, t_diff, RH, W, z_u, z_t, z_q, dq.

Decisions and assumptions:
    # DECISION: Student-t copula with nu = 4, as in the research version.
    # ASSUMPTION: the copula correlation comes from Kendall's tau through
    #   rho = sin(pi tau / 2), which holds for every elliptical copula.
    #   The research version fits the copula by maximum likelihood.
    # ASSUMPTION: heights are instrument properties, not weather, so they are
    #   drawn outside the copula, independently, U(2, 25) m.
    # LIMITATION: dq is derived from (tsea, t_diff, RH), so its marginal
    #   changes with the copula. "Same marginals" holds for the four drivers.

References:
    Sklar (1959); Nelsen (2006), An Introduction to Copulas; Demarta and
    McNeil (2005), Int. Stat. Rev. 73, 111-129.

Modifications: (none)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

from .bulk import humidity_difference

DRIVERS = ["tsea", "t_diff", "RH", "W"]
DEFAULT_FIT = Path(__file__).resolve().parents[1] / "data" / "driver_fit.json"


def load_fit(path=DEFAULT_FIT):
    with open(path) as f:
        return json.load(f)


def _truncnorm_ppf(u, m):
    a = (m["lo"] - m["mean"]) / m["sd"]
    b = (m["hi"] - m["mean"]) / m["sd"]
    return stats.truncnorm.ppf(u, a, b, loc=m["mean"], scale=m["sd"])


def correlation_from_tau(tau):
    R = np.sin(np.pi * np.asarray(tau) / 2.0)
    np.fill_diagonal(R, 1.0)
    # Nearest positive-definite matrix, in case the tau matrix is not.
    w, V = np.linalg.eigh(R)
    R = V @ np.diag(np.maximum(w, 1e-6)) @ V.T
    d = np.sqrt(np.diag(R))
    return R / np.outer(d, d)


def sample_copula(kind, n, R, nu=4, rng=None):
    """Uniform scores U (n x d) from a Student-t copula or the independence copula."""
    rng = np.random.default_rng(rng)
    d = R.shape[0]
    if kind == "independence":
        return rng.uniform(size=(n, d))
    if kind == "copula":
        Z = rng.multivariate_normal(np.zeros(d), R, size=n)
        chi = rng.chisquare(nu, size=(n, 1))
        T = Z / np.sqrt(chi / nu)
        return stats.t.cdf(T, df=nu)
    raise ValueError(f"kind must be 'copula' or 'independence', not {kind!r}")


def make_synthetic(kind, n=20_000, fit=None, seed=42, z_range=(2.0, 25.0)):
    """Generate one synthetic dataset. Same seed and marginals for both kinds."""
    fit = fit or load_fit()
    rng = np.random.default_rng(seed)
    R = correlation_from_tau(fit["kendall_tau"])
    U = sample_copula(kind, n, R, nu=fit.get("copula_nu", 4), rng=rng)
    out = {v: _truncnorm_ppf(U[:, j], fit["marginals"][v]) for j, v in enumerate(DRIVERS)}
    for z in ("z_u", "z_t", "z_q"):
        out[z] = rng.uniform(*z_range, size=n)
    out["dq"] = humidity_difference(out["tsea"], out["t_diff"], out["RH"])
    return out


def kendall_matrix(data, names):
    """Kendall's tau between every pair of named columns."""
    k = len(names)
    T = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            T[i, j] = T[j, i] = stats.kendalltau(data[names[i]], data[names[j]])[0]
    return T
