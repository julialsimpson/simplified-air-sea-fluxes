"""
test_example.py — fast checks for the simplified example.

Created: 2026-12-11
Goal:    Catch regressions in the bulk formula, the synthetic generator, the
         network, and the JavaScript mirror of the bulk formula.
Modifications: (none)
"""
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from airsea_example.bulk import bulk_fluxes, neutral_drag
from airsea_example.network import MLP, first_layer_sensitivity
from airsea_example.synthetic import DRIVERS, make_synthetic

ROOT = Path(__file__).resolve().parents[1]


def test_drag_decreases_with_height():
    cd_low, _, _ = neutral_drag(8.0, 5.0)
    cd_high, _, _ = neutral_drag(8.0, 20.0)
    assert cd_low > cd_high
    assert 0.8e-3 < cd_high < 1.6e-3          # typical neutral values at moderate wind


def test_flux_signs():
    f = bulk_fluxes(8.0, 297.15, 1.4, 0.76, 17.7, 15.0, 15.0)
    assert f["tau"] > 0 and f["Qsen"] > 0 and f["Qlat"] > 0


def test_marginals_match_and_dependence_differs():
    a = make_synthetic("copula", 20_000, seed=1)
    b = make_synthetic("independence", 20_000, seed=1)
    from scipy import stats
    for v in DRIVERS:
        assert stats.ks_2samp(a[v], b[v]).statistic < 0.03, v
    assert abs(stats.kendalltau(a["tsea"], a["W"])[0]) > 0.15
    assert abs(stats.kendalltau(b["tsea"], b["W"])[0]) < 0.03


def test_network_size_and_sensitivity():
    m = MLP()
    assert m.n_parameters() == 163
    s = first_layer_sensitivity(m, list("abcdef"))
    assert abs(sum(s.values()) - 1) < 1e-12


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_javascript_bulk_matches_python():
    js = (ROOT / "docs" / "assets" / "airsea.js").read_text()
    block = js[js.index("const KAPPA"):js.index("async function load")]
    block = re.sub(r"^export ", "", block, flags=re.M)
    out = subprocess.run(["node", "-e", block + "console.log(JSON.stringify(bulk(8,297.15,1.4,0.76,17.7)))"],
                         capture_output=True, text=True, check=True).stdout
    import json
    j = json.loads(out)
    p = bulk_fluxes(8, 297.15, 1.4, 0.76, 17.7, 17.7, 17.7)
    for jk, pk in (("cd", "cD"), ("tau", "tau"), ("qsen", "Qsen"), ("qlat", "Qlat")):
        assert np.isclose(j[jk], float(p[pk]), rtol=1e-9), jk


def test_demo_quick(tmp_path):
    from airsea_example.demo import run
    rows, sens = run(quick=True, out=tmp_path)
    assert len(rows) == 7 and len(sens) > 0
