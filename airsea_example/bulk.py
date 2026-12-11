"""
bulk.py — a simplified, neutral-stability bulk flux formula.

Created: 2026-12-11
Goal:
    Label synthetic near-surface states with momentum, sensible-heat, and
    latent-heat fluxes, using a formula short enough to read in one sitting.
    It stands in for COARE 3.6, which the research version uses.

Inputs:  wind speed W [m/s], sea temperature tsea [K], air-sea temperature
         difference t_diff = tsea - tair [K], relative humidity RH [0-1],
         measurement heights z_u, z_t, z_q [m].
Outputs: tau [N/m^2], Qsen [W/m^2], Qlat [W/m^2], plus the transfer
         coefficients C_D, C_H, C_E and the humidity difference dq [kg/kg].

Decisions and assumptions:
    # ASSUMPTION: neutral stratification. COARE 3.6 integrates Monin-Obukhov
    #   stability corrections (psi_m, psi_h); this module sets them to zero.
    #   The height dependence that matters for the example is kept: C_D still
    #   depends on z through ln(z/z0), which is why measurement height is a
    #   physical input to the network.
    # ASSUMPTION: Charnock roughness with a smooth-flow term (z0 = a u*^2/g +
    #   0.11 nu/u*), a = 0.011, and the COARE 3.0 scalar roughness
    #   z0t = z0q = min(1.15e-4, 5.5e-5 Rr^-0.6).
    # ASSUMPTION: constant air density, cp, and Lv; surface humidity is 98% of
    #   saturation over seawater.
    # LIMITATION: no gustiness, warm layer, cool skin, or wave dependence.

References:
    Fairall et al. (2003), J. Climate 16, 571-591 (COARE 3.0).
    Edson et al. (2013), J. Phys. Oceanogr. 43, 1589-1610 (COARE 3.5).
    Stull (1988), An Introduction to Boundary Layer Meteorology.

Modifications: (none)
"""
from __future__ import annotations

import numpy as np

KAPPA = 0.4          # von Karman constant
G = 9.81             # gravity [m/s^2]
NU_AIR = 1.5e-5      # kinematic viscosity of air [m^2/s]
RHO_AIR = 1.2        # air density [kg/m^3]
CP_AIR = 1004.0      # specific heat of air [J/(kg K)]
LV = 2.5e6           # latent heat of vaporization [J/kg]
CHARNOCK = 0.011     # Charnock coefficient (COARE 3.0 value at moderate wind)


def qsat(T_K, p_hPa=1013.0):
    """Saturation specific humidity [kg/kg] from the Bolton (1980) vapor pressure."""
    T_C = np.asarray(T_K, dtype=float) - 273.15
    e = 6.112 * np.exp(17.67 * T_C / (T_C + 243.5))       # hPa
    return 0.622 * e / (p_hPa - 0.378 * e)


def humidity_difference(tsea, t_diff, RH, p_hPa=1013.0):
    """dq = q_sea - q_air [kg/kg]. Derived, never sampled (as in the paper)."""
    tair = np.asarray(tsea) - np.asarray(t_diff)
    q_sea = 0.98 * qsat(tsea, p_hPa)
    q_air = np.asarray(RH) * qsat(tair, p_hPa)
    return q_sea - q_air


def neutral_drag(W, z_u, charnock=CHARNOCK, n_iter=6):
    """Neutral drag coefficient C_D(z_u) and roughness z0, by fixed-point iteration."""
    W = np.maximum(np.asarray(W, dtype=float), 0.3)
    z_u = np.asarray(z_u, dtype=float)
    ustar = 0.035 * W                                     # first guess
    for _ in range(n_iter):
        z0 = charnock * ustar**2 / G + 0.11 * NU_AIR / ustar
        ustar = KAPPA * W / np.log(z_u / z0)
    cd = (KAPPA / np.log(z_u / z0)) ** 2
    return cd, z0, ustar


def transfer_coefficients(W, z_u, z_t, z_q, charnock=CHARNOCK):
    """Neutral C_D, C_H, C_E for instruments at z_u (wind), z_t (temperature), z_q (humidity)."""
    cd, z0, ustar = neutral_drag(W, z_u, charnock)
    Rr = z0 * ustar / NU_AIR
    z0t = np.minimum(1.15e-4, 5.5e-5 * Rr ** -0.6)       # COARE 3.0 scalar roughness
    ln_u = np.log(np.asarray(z_u) / z0)
    ch = KAPPA**2 / (ln_u * np.log(np.asarray(z_t) / z0t))
    ce = KAPPA**2 / (ln_u * np.log(np.asarray(z_q) / z0t))
    return cd, ch, ce


def bulk_fluxes(W, tsea, t_diff, RH, z_u, z_t, z_q, charnock=CHARNOCK):
    """Return a dict of fluxes, coefficients, and dq for each state.

    tau  = rho C_D W^2
    Qsen = rho cp C_H W (T_sea - T_air)
    Qlat = rho Lv C_E W (q_sea - q_air)
    """
    W = np.asarray(W, dtype=float)
    cd, ch, ce = transfer_coefficients(W, z_u, z_t, z_q, charnock)
    dq = humidity_difference(tsea, t_diff, RH)
    return {
        "tau": RHO_AIR * cd * W**2,
        "Qsen": RHO_AIR * CP_AIR * ch * W * np.asarray(t_diff),
        "Qlat": RHO_AIR * LV * ce * W * dq,
        "cD": cd, "cH": ch, "cE": ce, "dq": dq,
    }
