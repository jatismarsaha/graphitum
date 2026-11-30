"""Tauc plot and optical band gap."""
import numpy as np


def tauc(wavelength_nm, absorbance, exponent=2.0):
    """Photon energy (eV) and (A*hv)^n; n = 2 direct, 1/2 indirect allowed."""
    wl = np.asarray(wavelength_nm, float)
    hv = 1239.84193 / wl
    return hv, (np.asarray(absorbance, float) * hv) ** exponent


def tauc_gap(hv, t, xmin, xmax):
    """Band gap from a straight-line fit of the Tauc curve between xmin and xmax (eV)."""
    m = np.isfinite(hv) & np.isfinite(t) & (hv >= xmin) & (hv <= xmax)
    if m.sum() < 2:
        raise ValueError("pick a range with at least 2 points on the linear edge")
    b, a = np.polyfit(hv[m], t[m], 1)
    if b == 0:
        raise ValueError("flat region: no band edge here")
    return -a / b, a, b
