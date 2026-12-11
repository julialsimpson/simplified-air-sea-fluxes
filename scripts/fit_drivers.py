"""
fit_drivers.py — fit the driver marginals and dependence from the NOAA PSL ship record.

Created: 2026-12-11
Goal:
    Write data/driver_fit.json (truncated-normal marginals and Kendall's tau
    for tsea, t_diff, RH, W) and data/observed_heights.json (instrument
    heights in the ship record). Only fitted summaries are committed; no
    observational rows are redistributed.

Inputs:  a quality-controlled NetCDF of the NOAA PSL hourly ship flux
         synthesis with variables tsea [K], t_diff [K], RH [0-1], W [m/s],
         z_wspd, z_tair [m], year, and the six covariance targets.
Outputs: data/driver_fit.json, data/observed_heights.json

Usage:
    python scripts/fit_drivers.py path/to/psl_qc.nc

Decisions and assumptions:
    # DECISION: fit on the training years only (1996-2008), so nothing from the
    #   validation (2009-2015) or test (2016-2020) years enters the synthetic data.
    # DECISION: keep rows on which all six targets (three fluxes, three
    #   coefficients) are present, as the research version does.
    # SOURCE: NOAA Physical Sciences Laboratory, hourly ship flux synthesis
    #   (FluxBase). Public US government data.

Modifications: (none)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airsea_example.synthetic import DRIVERS, kendall_matrix  # noqa: E402

TARGETS = ["tau_covariance", "Qsen_covariance", "Qlat_covariance",
           "cD_covariance", "cH_covariance", "cE_covariance"]


def main(path):
    ds = xr.open_dataset(path)
    keep = np.ones(ds.sizes["time"], bool)
    for t in TARGETS:
        keep &= np.isfinite(ds[t].values)
    n_all = int(keep.sum())
    train = keep & (ds["year"].values <= 2008)
    d = {v: ds[v].values[train] for v in DRIVERS}

    fit = {
        "source": "NOAA PSL hourly ship flux synthesis, QC'd; training years 1996-2008",
        "n_rows_fit": int(train.sum()),
        "n_rows_all_years": n_all,
        "copula_family": "student_t",
        "copula_nu": 4,
        "drivers": DRIVERS,
        "units": {"tsea": "K", "t_diff": "K (tsea - tair)", "RH": "fraction", "W": "m/s"},
        "marginals": {v: {"family": "truncnorm",
                          "mean": float(np.mean(x)), "sd": float(np.std(x)),
                          "lo": float(np.min(x)), "hi": float(np.max(x))}
                      for v, x in d.items()},
        "kendall_tau": kendall_matrix(d, DRIVERS).round(4).tolist(),
    }
    out = Path(__file__).resolve().parents[1] / "data"
    out.mkdir(exist_ok=True)
    (out / "driver_fit.json").write_text(json.dumps(fit, indent=2))

    heights = {}
    for name, var in (("wind", "z_wspd"), ("temperature", "z_tair")):
        z = np.round(ds[var].values[keep], 1)
        u, c = np.unique(z, return_counts=True)
        heights[name] = [{"z_m": float(a), "rows": int(b)} for a, b in zip(u, c)]
    heights["note"] = ("Ship instrument heights after QC (all years). Buoy heights are from "
                       "the OOI and CLIMODE metadata quoted in the paper draft.")
    heights["buoys"] = {"OOI wind": [4.85, 5.85], "OOI temperature/humidity": [4.25, 5.25],
                        "CLIMODE wind": [3.95], "CLIMODE temperature/humidity": [3.05]}
    (out / "observed_heights.json").write_text(json.dumps(heights, indent=2))
    print(f"fit on {fit['n_rows_fit']} rows; wrote {out/'driver_fit.json'}")


if __name__ == "__main__":
    main(sys.argv[1])
