"""Peak finding and multiple-peak fitting (Gauss, Lorentz, Voigt)."""
import math

import numpy as np
from scipy import signal
from scipy.optimize import curve_fit
from scipy.special import voigt_profile

from .signal import clean

LN2 = math.log(2)


def _fwhm_x(x, widths, left, right):
    idx = np.arange(len(x))
    return np.interp(right, idx, x) - np.interp(left, idx, x)


def find_peaks(x, y, prominence=None, min_distance=1):
    xs, ys = clean(x, y)
    if len(xs) < 3:
        return []
    prom = prominence if prominence is not None else 0.05 * float(np.ptp(ys))
    idx, props = signal.find_peaks(ys, prominence=prom, distance=max(1, int(min_distance)))
    if not len(idx):
        return []
    widths, _, left, right = signal.peak_widths(ys, idx, rel_height=0.5)
    fwhm = _fwhm_x(xs, widths, left, right)
    return [{"center": float(xs[i]), "height": float(ys[i]), "fwhm": float(w),
             "prominence": float(pr), "area": float(ys[i] * w * 1.0645)}  # Gaussian-shape estimate
            for i, w, pr in zip(idx, fwhm, props["prominences"])]


def _gauss_pk(x, xc, w, A): return A / (w * np.sqrt(np.pi / 2)) * np.exp(-2 * ((x - xc) / w) ** 2)
def _lorentz_pk(x, xc, w, A): return 2 * A / np.pi * w / (4 * (x - xc) ** 2 + w ** 2)
VOIGT_K = 1.6376  # equal Gaussian and Lorentzian widths f give a total FWHM of 1.6376*f


def _voigt_pk(x, xc, w, A):
    """Voigt with equal G and L widths, scaled so its FWHM is about w."""
    f = w / VOIGT_K
    return A * voigt_profile(x - xc, f / (2 * np.sqrt(2 * LN2)), f / 2)

PEAK_SHAPES = {"Gauss": _gauss_pk, "Lorentz": _lorentz_pk, "Voigt": _voigt_pk}


def _peak_props(shape, xc, w, A):
    f = PEAK_SHAPES[shape]
    if shape == "Gauss":
        fwhm = w * np.sqrt(np.log(4))
    elif shape == "Lorentz":
        fwhm = w
    else:
        xs = np.linspace(xc - 5 * w, xc + 5 * w, 4001)
        ys = f(xs, xc, w, A)
        above = xs[ys >= ys.max() / 2]
        fwhm = above.max() - above.min()
    return {"center": float(xc), "height": float(f(np.array([xc]), xc, w, A)[0]),
            "fwhm": float(fwhm), "area": float(A)}


def multipeak_fit(x, y, shape="Gauss", centers=None, prominence=None):
    """Fit a constant baseline plus N peaks. Returns per-peak properties and curves."""
    xs, ys = clean(x, y)
    f = PEAK_SHAPES[shape]
    if centers is None:
        found = find_peaks(xs, ys, prominence)
        if not found:
            raise ValueError("no peaks found; lower the prominence")
        seeds = [(p["center"], p["fwhm"] or np.ptp(xs) / 20, p["height"]) for p in found]
    else:
        seeds = [(c, np.ptp(xs) / 20, float(np.interp(c, xs, ys))) for c in centers]
    y0 = float(np.min(ys))
    p0 = [y0]
    for c, fw, h in seeds:
        w = fw / (np.sqrt(np.log(4)) if shape == "Gauss" else 1)
        area = (h - y0) * fw * 1.06
        p0 += [c, w, max(area, 1e-12)]
    n = len(seeds)

    def model(xx, *p):
        out = np.full_like(xx, p[0], dtype=float)
        for k in range(n):
            out = out + f(xx, *p[1 + 3 * k: 4 + 3 * k])
        return out

    lo = [-np.inf] + [xs.min(), 1e-12 * np.ptp(xs), 0] * n
    hi = [np.inf] + [xs.max(), np.ptp(xs) * 2, np.inf] * n
    p0 = np.clip(p0, np.array(lo) + 1e-15, np.array(hi) - 1e-15)
    p, cov = curve_fit(model, xs, ys, p0=p0, bounds=(lo, hi), maxfev=50000)
    resid = ys - model(xs, *p)
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    peaks = [_peak_props(shape, *p[1 + 3 * k: 4 + 3 * k]) for k in range(n)]
    return {
        "shape": shape, "baseline": float(p[0]), "peaks": peaks,
        "R2": 1 - float(np.sum(resid ** 2)) / ss_tot if ss_tot else math.nan,
        "total": lambda xx: model(np.asarray(xx, float), *p),
        "component": lambda k, xx: p[0] + f(np.asarray(xx, float), *p[1 + 3 * k: 4 + 3 * k]),
        "xmin": float(xs.min()), "xmax": float(xs.max()),
    }
