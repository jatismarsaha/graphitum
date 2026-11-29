"""Signal processing, peak analysis and statistics. Pure numpy/scipy, no Qt."""
import math

import numpy as np
from scipy import integrate as si
from scipy import interpolate as sip
from scipy import ndimage, signal, sparse, stats
from scipy.optimize import curve_fit
from scipy.sparse.linalg import spsolve
from scipy.special import voigt_profile

LN2 = math.log(2)


def clean(x, y):
    """Drop non-finite pairs and sort by x."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    o = np.argsort(x[m], kind="stable")
    return x[m][o], y[m][o]


# ---------------------------------------------------------------- mathematics

def integrate(x, y):
    xs, ys = clean(x, y)
    if len(xs) < 2:
        raise ValueError("integration needs at least 2 points")
    cum = si.cumulative_trapezoid(ys, xs, initial=0)
    return xs, cum, float(cum[-1])


def differentiate(x, y):
    xs, ys = clean(x, y)
    if len(xs) < 3:
        raise ValueError("differentiation needs at least 3 points")
    return xs, np.gradient(ys, xs)


def smooth(y, method="Savitzky-Golay", window=11, order=2):
    y = np.asarray(y, float)
    n = len(y)
    if n < 3:
        return y.copy()
    window = max(3, int(window))
    window += 0 if window % 2 else 1
    window = min(window, n if n % 2 else n - 1)
    ok = np.isfinite(y)
    if not ok.any():
        return y.copy()
    filled = np.where(ok, y, np.interp(np.arange(n), np.flatnonzero(ok), y[ok]))
    if method == "Savitzky-Golay":
        return signal.savgol_filter(filled, window, min(order, window - 1))
    if method == "Adjacent Average":
        return ndimage.uniform_filter1d(filled, window, mode="nearest")
    if method == "FFT Filter":
        f = np.fft.rfft(filled)
        f[max(1, len(f) // window):] = 0  # keep the lowest 1/window of the spectrum
        return np.fft.irfft(f, n)
    raise ValueError(f"unknown smoothing method {method}")


def normalize(y, method="Max = 1"):
    y = np.asarray(y, float)
    if method == "Max = 1":
        m = np.nanmax(np.abs(y))
        return y / m if m else y
    if method == "Range 0-1":
        lo, hi = np.nanmin(y), np.nanmax(y)
        return (y - lo) / (hi - lo) if hi > lo else y * 0
    if method == "Z-score":
        sd = np.nanstd(y, ddof=1)
        return (y - np.nanmean(y)) / sd if sd else y * 0
    raise ValueError(f"unknown normalization {method}")


def interpolate(x, y, xnew, kind="Linear"):
    xs, ys = clean(x, y)
    xs, idx = np.unique(xs, return_index=True)
    ys = ys[idx]
    if kind == "Linear":
        return np.interp(xnew, xs, ys, left=np.nan, right=np.nan)
    if kind == "Cubic Spline":
        return sip.CubicSpline(xs, ys, extrapolate=False)(xnew)
    if kind == "Akima":
        return sip.Akima1DInterpolator(xs, ys)(xnew)
    raise ValueError(f"unknown interpolation {kind}")


def fft(x, y):
    xs, ys = clean(x, y)
    if len(xs) < 4:
        raise ValueError("FFT needs at least 4 points")
    dt = float(np.mean(np.diff(xs)))
    amp = np.abs(np.fft.rfft(ys - ys.mean())) * 2 / len(ys)
    return np.fft.rfftfreq(len(ys), dt), amp


# ---------------------------------------------------------------- baselines

def baseline_als(y, lam=1e5, p=0.01, niter=10):
    """Asymmetric least squares baseline (Eilers & Boelens 2005)."""
    y = np.asarray(y, float)
    n = len(y)
    if n < 3:
        return y.copy()
    D = sparse.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(n, n - 2))
    DD = lam * D.dot(D.T)
    w = np.ones(n)
    z = y
    for _ in range(niter):
        W = sparse.spdiags(w, 0, n, n)
        z = spsolve((W + DD).tocsc(), w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def baseline_poly(x, y, order=2, niter=50):
    """Polynomial baseline that iteratively clips peaks above it."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    work = y.copy()
    for _ in range(niter):
        c = np.polyfit(x, work, order)
        base = np.polyval(c, x)
        new = np.minimum(work, base)
        if np.allclose(new, work):
            break
        work = new
    return np.polyval(c, x)


# ---------------------------------------------------------------- peaks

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


# ---------------------------------------------------------------- optics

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


# ---------------------------------------------------------------- statistics

def _finite(a):
    a = np.asarray(a, float)
    return a[np.isfinite(a)]


def descriptive(a):
    a = _finite(a)
    n = len(a)
    if not n:
        return {"N": 0}
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    sd = float(np.std(a, ddof=1)) if n > 1 else math.nan
    out = {"N": n, "Mean": float(a.mean()), "SD": sd, "SE": sd / math.sqrt(n) if n > 1 else math.nan,
           "Min": float(a.min()), "Q1": float(q1), "Median": float(med), "Q3": float(q3),
           "Max": float(a.max()), "Sum": float(a.sum())}
    if n > 2:
        out["Skewness"] = float(stats.skew(a, bias=False))
    if n > 3:
        out["Kurtosis"] = float(stats.kurtosis(a, bias=False))
    return out


def normality(a):
    a = _finite(a)
    if len(a) < 3:
        raise ValueError("normality test needs at least 3 values")
    w, p = stats.shapiro(a)
    return {"W": float(w), "p": float(p), "normal (p > 0.05)": bool(p > 0.05)}


def ttest_one(a, mu=0.0):
    r = stats.ttest_1samp(_finite(a), mu)
    return {"t": float(r.statistic), "p": float(r.pvalue)}


def ttest_two(a, b, equal_var=False):
    r = stats.ttest_ind(_finite(a), _finite(b), equal_var=equal_var)
    return {"t": float(r.statistic), "p": float(r.pvalue)}


def ttest_paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    m = np.isfinite(a) & np.isfinite(b)
    r = stats.ttest_rel(a[m], b[m])
    return {"t": float(r.statistic), "p": float(r.pvalue)}


def anova_oneway(groups):
    gs = [_finite(g) for g in groups]
    if len(gs) < 2 or any(len(g) < 2 for g in gs):
        raise ValueError("ANOVA needs 2+ groups with 2+ values each")
    f, p = stats.f_oneway(*gs)
    tk = stats.tukey_hsd(*gs)
    pairs = [(i, j, float(tk.statistic[i, j]), float(tk.pvalue[i, j]))
             for i in range(len(gs)) for j in range(i + 1, len(gs))]
    return {"F": float(f), "p": float(p), "tukey": pairs}


def correlation(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        raise ValueError("correlation needs at least 3 paired values")
    pr, pp = stats.pearsonr(a[m], b[m])
    sr, sp = stats.spearmanr(a[m], b[m])
    return {"Pearson r": float(pr), "Pearson p": float(pp), "Spearman rho": float(sr), "Spearman p": float(sp)}


def frequency(a, bins="auto"):
    a = _finite(a)
    if not len(a):
        raise ValueError("no values to count")
    counts, edges = np.histogram(a, bins=bins)
    return (edges[:-1] + edges[1:]) / 2, counts.astype(float), edges
