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
    # a "peak" whose half-height span runs into the first or last point is a rising edge or a cut-off
    # shoulder, not a peak whose position can be told: leave it out
    keep = (left > 0) & (right < len(xs) - 1)
    return [{"center": float(xs[i]), "height": float(ys[i]), "fwhm": float(w),
             "prominence": float(pr), "area": float(ys[i] * w * 1.0645)}  # Gaussian-shape estimate
            for i, w, pr, k in zip(idx, fwhm, props["prominences"], keep) if k]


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


BASELINES = {"constant": 0, "linear": 1, "quadratic": 2}
AREA_PER_HW = {"Gauss": 1.0645, "Lorentz": np.pi / 2, "Voigt": 1.30}  # area / (height * FWHM)


def _rough_baseline(xs, ys, deg):
    """A polynomial under the data: refit to the lower points a few times, so peaks don't lift it."""
    keep = np.ones(len(xs), bool)
    for _ in range(6):
        c = np.polyfit(xs[keep], ys[keep], deg)
        r = ys - np.polyval(c, xs)
        keep = r <= np.percentile(r, 40)
        if keep.sum() <= deg + 1:
            break
    return np.polyval(c, xs)


def multipeak_fit(x, y, shape="Gauss", centers=None, prominence=None, baseline="constant"):
    """Fit a baseline (constant, linear or quadratic, fitted together with the peaks) plus N peaks.

    centers: starting centres; each fitted centre stays within half the distance to its neighbours,
    so close peaks cannot swap or merge. Without them peaks are found automatically.
    Returns per-peak centre, height, FWHM and area with standard errors, and the curves."""
    xs, ys = clean(x, y)
    f = PEAK_SHAPES[shape]
    if baseline not in BASELINES:
        raise ValueError(f"unknown baseline {baseline!r}: use constant, linear or quadratic")
    nb = BASELINES[baseline] + 1
    if len(xs) < 3:
        raise ValueError("multi-peak fitting needs more data points")
    span = float(np.ptp(xs)) or 1.0
    base = _rough_baseline(xs, ys, nb - 1) if nb > 1 else np.full(len(xs), float(np.min(ys)))
    d = ys - base
    if centers is None:
        found = find_peaks(xs, d, prominence)
        if not found:
            raise ValueError("no peaks found; lower the prominence")
        seeds = [(p["center"], p["fwhm"] or span / 20) for p in found]
    else:
        seeds = [(float(c), span / 20) for c in sorted(centers)]
        if any(not xs.min() <= c <= xs.max() for c, _ in seeds):
            raise ValueError("every centre must lie inside the data's x range")
    n = len(seeds)
    cs = np.array([c for c, _ in seeds])
    gaps = np.diff(cs)
    if np.any(gaps <= 0):
        raise ValueError("two of the given peak centres are the same; give each peak once")
    left = np.r_[np.inf, gaps]
    right = np.r_[gaps, np.inf]
    xm = float(xs.mean())
    p0 = list(np.polyfit(xs - xm, base, nb - 1)[::-1]) if nb > 1 else [float(base[0])]
    lo, hi = [-np.inf] * nb, [np.inf] * nb
    for k, (c, fw) in enumerate(seeds):
        fw = min(fw, left[k], right[k], span / 20 if centers is not None else np.inf)
        h = max(float(np.interp(c, xs, d)), 1e-12)
        w = fw / (np.sqrt(np.log(4)) if shape == "Gauss" else 1)
        p0 += [c, w, h * fw * AREA_PER_HW[shape]]
        lo += [max(xs.min(), c - left[k] / 2), 1e-12 * span, 0]
        hi += [min(xs.max(), c + right[k] / 2), span * 2, np.inf]
    lo, hi = np.array(lo), np.array(hi)
    p0 = np.clip(p0, lo + 1e-12 * span, hi - 1e-12 * span)

    def model(xx, *p):
        out = np.polyval(p[:nb][::-1], xx - xm)
        for k in range(n):
            out = out + f(xx, *p[nb + 3 * k: nb + 3 + 3 * k])
        return out

    p, cov = curve_fit(model, xs, ys, p0=p0, bounds=(lo, hi), maxfev=50000)
    cov = np.asarray(cov, float)
    resid = ys - model(xs, *p)
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    peaks, warnings = [], []
    for k in range(n):
        j = nb + 3 * k
        xc, w, A = p[j: j + 3]
        q = _peak_props(shape, xc, w, A)
        C = cov[j: j + 3, j: j + 3]
        f1 = float(f(np.array([xc]), xc, w, 1.0)[0])  # height per unit area: height = A * f1, f1 ~ 1/w
        with np.errstate(all="ignore"):
            g = np.array([0.0, -A * f1 / w, f1])  # d height / d (xc, w, A)
            errs = [math.sqrt(C[0, 0]), math.sqrt(max(g @ C @ g, 0)), q["fwhm"] / w * math.sqrt(C[1, 1]),
                    math.sqrt(C[2, 2])]
        for key, e in zip(("center", "height", "fwhm", "area"), errs):
            q[key + "_err"] = float(e) if math.isfinite(e) else math.nan
        peaks.append(q)
        if min(xc - lo[j], hi[j] - xc) < 1e-6 * span:
            warnings.append(f"peak {k + 1} ended at the edge of its allowed range (x = {xc:.6g}); "
                            "check its starting centre")
    if not np.all(np.isfinite(np.diag(cov))):
        warnings.append("standard errors could not be estimated: some peaks may be redundant")
    coefs = np.polynomial.Polynomial(p[:nb])(np.polynomial.Polynomial([-xm, 1.0])).coef  # in powers of x
    coefs = [float(c) for c in np.r_[coefs, np.zeros(nb)][:nb]]
    return {
        "shape": shape, "baseline": coefs[0], "baseline_kind": baseline, "baseline_coefs": coefs,
        "peaks": peaks, "warnings": warnings,
        "R2": 1 - float(np.sum(resid ** 2)) / ss_tot if ss_tot else math.nan,
        "total": lambda xx: model(np.asarray(xx, float), *p),
        "base": lambda xx: np.polyval(p[:nb][::-1], np.asarray(xx, float) - xm),
        "component": lambda k, xx: (np.polyval(p[:nb][::-1], np.asarray(xx, float) - xm)
                                    + f(np.asarray(xx, float), *p[nb + 3 * k: nb + 3 + 3 * k])),
        "xmin": float(xs.min()), "xmax": float(xs.max()),
    }
