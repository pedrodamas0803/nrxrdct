"""Tests for the Ebel X-ray tube model in nrxrdct.laue.simulation."""
from __future__ import annotations

import numpy as np
import pytest
import xraylib

from nrxrdct.laue.simulation import (
    _make_spectrum_fn,
    filter_transmission,
    xray_tube_spectrum,
)

E_GRID = np.arange(1_000.0, 45_000.0, 2.0)


def _tube(anode="Cu", kV=40.0, mA=1.0, E=E_GRID, **kw):
    kw.setdefault("take_off_deg", 20.0)
    return xray_tube_spectrum(anode, kV, mA, E, **kw)


def _line(t, name):
    row = t["lines"].loc[t["lines"]["line"] == name]
    assert len(row) == 1, f"line {name} missing"
    return row.iloc[0]


def test_duane_hunt_cutoff():
    t = _tube("W", kV=30.0, include_lines=False)
    E, c = t["energy_eV"], t["flux_continuum"]
    assert np.all(c[E >= 30_000.0] == 0.0)
    assert np.all(c[(E > 1_500.0) & (E < 29_900.0)] > 0.0)


def test_linear_in_current():
    t1, t3 = _tube(mA=1.0), _tube(mA=3.0)
    np.testing.assert_allclose(t3["flux_total"], 3.0 * t1["flux_total"], rtol=1e-12)


def test_continuum_scales_with_anode_Z():
    """Ebel continuum ∝ Z (up to the Z-dependent exponent and self-absorption)."""
    cu = _tube("Cu", include_lines=False)["flux_continuum"]
    w = _tube("W", include_lines=False)["flux_continuum"]
    i = np.searchsorted(E_GRID, 20_000.0)
    assert 1.5 < w[i] / cu[i] < 74 / 29 * 1.5


def test_cu_k_line_ratios():
    t = _tube("Cu", kV=40.0)
    ka1, ka2 = _line(t, "KL3"), _line(t, "KL2")
    kb = _line(t, "KM3").intensity + _line(t, "KM2").intensity
    assert ka1.energy_eV == pytest.approx(8047.8, abs=1.0)
    assert 1.8 < ka1.intensity / ka2.intensity < 2.1
    assert 0.10 < kb / (ka1.intensity + ka2.intensity) < 0.20


def test_k_lines_only_above_k_edge():
    k_edge_kV = xraylib.EdgeEnergy(42, xraylib.K_SHELL)   # Mo, ~20 keV
    below = _tube("Mo", kV=k_edge_kV - 1.0)
    above = _tube("Mo", kV=k_edge_kV + 5.0)
    assert not (below["lines"]["shell"] == "K").any()
    assert (above["lines"]["shell"] == "K").any()
    assert (below["lines"]["shell"] == "L3").any()


def test_line_area_conserved_on_coarse_grid():
    """Lines integrate to their listed intensity even when not resolved."""
    for step in (1.0, 50.0):
        E = np.arange(5_000.0, 12_000.0, step)
        t = _tube("Cu", E=E, filters=[("Be", 0.125)])
        inside = t["lines"].query("5100 < energy_eV < 11900")
        assert np.trapz(t["flux_lines"], E) == pytest.approx(
            inside["intensity"].sum(), rel=0.02)


def test_gaussian_line_width():
    t = _tube("Cu", line_width=150.0)
    assert np.allclose(t["lines"]["width_eV"], 150.0)
    E, f = t["energy_eV"], t["flux_lines"]
    window = (E > 7_500.0) & (E < 8_600.0)
    half = f[window] >= 0.5 * f[window].max()
    # Kα1+Kα2 are only 20 eV apart: the blend stays close to 150 eV FWHM.
    assert 145.0 <= np.ptp(E[window][half]) < 180.0


def test_filters_harden_spectrum():
    bare = _tube("W", include_lines=False)["flux_continuum"]
    filt = _tube("W", include_lines=False, filters=[("Al", 0.5)])["flux_continuum"]
    ratio = filt / np.where(bare > 0, bare, 1.0)
    lo, hi = np.searchsorted(E_GRID, [8_000.0, 30_000.0])
    assert ratio[lo] < ratio[hi] < 1.0


def test_filter_transmission_beer_lambert():
    E = np.array([10_000.0, 20_000.0])
    T = filter_transmission(E, [("Al", 1.0)])
    mu = np.array([xraylib.CS_Total(13, e / 1e3) for e in E])
    np.testing.assert_allclose(T, np.exp(-mu * xraylib.ElementDensity(13) * 0.1))
    # Compound with explicit density
    T2 = filter_transmission(E, [("Al2O3", 0.5, 3.95)])
    assert np.all((T2 > 0) & (T2 < 1))


def test_filter_compound_without_density_raises():
    with pytest.raises(ValueError, match="density"):
        filter_transmission(np.array([10_000.0]), [("Al2O3", 0.5)])


def test_take_off_angle_absorption():
    """Lower take-off angle → longer path in anode → less soft continuum."""
    lo = _tube("W", include_lines=False, take_off_deg=5.0)["flux_continuum"]
    hi = _tube("W", include_lines=False, take_off_deg=45.0)["flux_continuum"]
    i = np.searchsorted(E_GRID, 6_000.0)
    assert lo[i] < hi[i]


def test_accepts_atomic_number():
    a, b = _tube("Cu"), _tube(29)
    np.testing.assert_array_equal(a["flux_total"], b["flux_total"])


@pytest.mark.parametrize("kwargs", [
    dict(anode="Xx"),
    dict(E=np.array([1.0])),
    dict(E=np.array([2_000.0, 1_000.0])),
    dict(kV=-1.0),
    dict(take_off_deg=0.0),
    dict(line_width="wide"),
])
def test_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        _tube(**kwargs)


def test_tabulated_source_roundtrip():
    t = _tube("W", kV=40.0, filters=[("Be", 0.125)])
    sw = _make_spectrum_fn("tabulated",
                           {"energy_eV": t["energy_eV"], "flux": t["flux_total"]})
    vals = sw(t["energy_eV"])
    np.testing.assert_allclose(vals, t["flux_total"] / t["flux_total"].max(), atol=1e-12)
    assert sw(50_000.0) == 0.0
