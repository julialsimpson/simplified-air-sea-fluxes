"""
demo.py — the whole pipeline on a toy problem, end to end, in about a minute on a laptop.

Created: 2026-12-11
Goal:
    Walk through each step of the research workflow with small, fully synthetic
    data: fit -> synthesize (copula vs independence) -> label with a bulk
    formula -> pretrain -> fine-tune (first layer frozen vs trainable) -> test
    at ship heights and at buoy heights -> follow first-layer sensitivity.

Inputs:  data/driver_fit.json, data/observed_heights.json
Outputs: results/toy_scores.csv, results/toy_sensitivity.csv,
         results/toy_scores.png, results/toy_sensitivity.png

Usage:
    python -m airsea_example.demo            # full toy run
    python -m airsea_example.demo --quick    # smoke test (seconds)

Decisions and assumptions:
    # ASSUMPTION (TOY): there are no real observations in this repository. The
    #   "ship record" is synthetic: drivers drawn with the fitted dependence,
    #   heights taken from the real ship instrument heights (one pair per
    #   campaign), fluxes from the same bulk formula with a different Charnock
    #   coefficient (0.018 instead of 0.011), a multiplicative bias per campaign
    #   (instrument identity), and 15% hourly noise.
    # ASSUMPTION (TOY): the "buoy record" uses the OOI instrument heights,
    #   the same physics, no campaign bias, and the same noise.
    # LIMITATION: numbers from this script describe the toy only. They are not
    #   results about the ocean and are not the paper's results.

Modifications: (none)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .bulk import bulk_fluxes
from .network import MLP, first_layer_sensitivity, r2, train
from .synthetic import load_fit, make_synthetic

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["W", "t_diff", "dq", "z_u", "z_t", "z_q"]
TARGETS = ["tau", "Qsen", "Qlat"]
HEIGHT_INPUTS = ["z_t", "z_q"]     # metadata reliance as defined in the paper (Eq. 6)


def label(d, charnock=0.011):
    f = bulk_fluxes(d["W"], d["tsea"], d["t_diff"], d["RH"], d["z_u"], d["z_t"], d["z_q"], charnock)
    d.update({k: f[k] for k in TARGETS})
    return d


def toy_record(fit, heights, n_campaigns, rows_per_campaign, seed, buoy=False):
    """A synthetic stand-in for an observational record. See the module docstring."""
    rng = np.random.default_rng(seed)
    d = make_synthetic("copula", n_campaigns * rows_per_campaign, fit, seed=seed)
    camp = np.repeat(np.arange(n_campaigns), rows_per_campaign)
    if buoy:
        zu = rng.choice([4.85, 5.85], n_campaigns)[camp]
        zt = rng.choice([4.25, 5.25], n_campaigns)[camp]
    else:
        zw = [h["z_m"] for h in heights["wind"]]
        zh = [h["z_m"] for h in heights["temperature"]]
        zu = rng.choice(zw, n_campaigns)[camp]
        zt = rng.choice(zh, n_campaigns)[camp]
    d["z_u"], d["z_t"], d["z_q"] = zu, zt, zt.copy()
    d = label(d, charnock=0.018)
    bias = 1.0 if buoy else np.exp(rng.normal(0, 0.15, (n_campaigns, 3)))[camp]
    noise = np.exp(rng.normal(0, 0.15, (len(camp), 3)))
    for j, t in enumerate(TARGETS):
        b = bias if np.isscalar(bias) else bias[:, j]
        d[t] = d[t] * b * noise[:, j]
    d["campaign"] = camp
    return d


def matrix(d, keys, idx=slice(None)):
    return np.column_stack([np.asarray(d[k])[idx] for k in keys])


class Scaler:
    def __init__(self, A):
        self.mu, self.sd = A.mean(0), A.std(0) + 1e-12

    def __call__(self, A):
        return (A - self.mu) / self.sd

    def inv(self, A):
        return A * self.sd + self.mu


def score(model, xs, ys, d, tag):
    yhat = ys.inv(model.predict(xs(matrix(d, FEATURES))))
    y = matrix(d, TARGETS)
    return {f"{tag}_{t}": r2(y[:, j], yhat[:, j]) for j, t in enumerate(TARGETS)}


def run(quick=False, out=ROOT / "results"):
    out.mkdir(exist_ok=True)
    fit = load_fit()
    heights = json.loads((ROOT / "data" / "observed_heights.json").read_text())
    n_syn = 4_000 if quick else 30_000
    ep_pre, ep_ft = (5, 10) if quick else (60, 200)

    # Toy observations: 8 ship campaigns split by campaign (5 train / 1 val / 2 test).
    ship = toy_record(fit, heights, 8, 150 if quick else 600, seed=7)
    tr, va, te = (np.isin(ship["campaign"], c) for c in ([0, 1, 2, 3, 4], [5], [6, 7]))
    buoy = toy_record(fit, heights, 3, 300 if quick else 1500, seed=11, buoy=True)
    ys = Scaler(matrix(ship, TARGETS, tr))          # observational target statistics, both stages
    sub = lambda d, m: {k: np.asarray(v)[m] for k, v in d.items()}  # noqa: E731
    ship_te = sub(ship, te)

    rows, sens_rows = [], []
    # Observations only.
    xo = Scaler(matrix(ship, FEATURES, tr))
    comp, _ = train(MLP(), xo(matrix(ship, FEATURES, tr)), ys(matrix(ship, TARGETS, tr)),
                    xo(matrix(ship, FEATURES, va)), ys(matrix(ship, TARGETS, va)),
                    lr=1e-2, epochs=ep_ft, patience=40)
    rows.append({"model": "ComparisonNN", "arm": "-", "fc1": "-",
                 **score(comp, xo, ys, ship_te, "ship"), **score(comp, xo, ys, buoy, "buoy")})

    for arm in ("copula", "independence"):
        syn = label(make_synthetic(arm, n_syn, fit, seed=42))
        n = len(syn["W"]); i = np.random.default_rng(42).permutation(n)
        s_tr, s_va = i[: int(0.6 * n)], i[int(0.6 * n): int(0.8 * n)]
        xs = Scaler(matrix(syn, FEATURES, s_tr))      # synthetic feature statistics
        pre, _ = train(MLP(), xs(matrix(syn, FEATURES, s_tr)), ys(matrix(syn, TARGETS, s_tr)),
                       xs(matrix(syn, FEATURES, s_va)), ys(matrix(syn, TARGETS, s_va)),
                       lr=1e-2, epochs=ep_pre, patience=15)
        rows.append({"model": "PretrainNN", "arm": arm, "fc1": "-",
                     **score(pre, xs, ys, ship_te, "ship"), **score(pre, xs, ys, buoy, "buoy")})
        for frozen in (True, False):
            rec = lambda m: {f"s_{k}": v for k, v in first_layer_sensitivity(m, FEATURES).items()}  # noqa: E731
            ft, hist = train(_copy(pre), xs(matrix(ship, FEATURES, tr)), ys(matrix(ship, TARGETS, tr)),
                             xs(matrix(ship, FEATURES, va)), ys(matrix(ship, TARGETS, va)),
                             lr=3e-3, epochs=ep_ft, patience=0, freeze_first=frozen, record=rec)
            fc1 = "frozen" if frozen else "trainable"
            rows.append({"model": "FinetuneNN", "arm": arm, "fc1": fc1, "best_epoch": ft.best_epoch,
                         **score(ft, xs, ys, ship_te, "ship"), **score(ft, xs, ys, buoy, "buoy")})
            for h in hist:
                sens_rows.append({"arm": arm, "fc1": fc1, "epoch": h["epoch"], "val_mse": h["val_mse"],
                                  "height_share": sum(h[f"s_{k}"] for k in HEIGHT_INPUTS)})

    _write_csv(out / "toy_scores.csv", rows)
    _write_csv(out / "toy_sensitivity.csv", sens_rows)
    try:
        from .plots import plot_scores, plot_sensitivity
        plot_scores(rows, out / "toy_scores.png")
        plot_sensitivity(sens_rows, out / "toy_sensitivity.png")
    except ImportError:
        print("matplotlib not installed; skipped figures")
    for r in rows:
        print(f"{r['model']:13s} {r['arm']:13s} {r['fc1']:10s} "
              + " ".join(f"{k}={v:6.3f}" for k, v in r.items() if k.startswith(("ship", "buoy"))))
    return rows, sens_rows


def _copy(m):
    import copy
    return copy.deepcopy(m)


def _write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--quick", action="store_true", help="tiny run for smoke testing")
    run(quick=p.parse_args().quick)
