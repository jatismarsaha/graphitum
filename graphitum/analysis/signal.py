"""Smoothing, derivative, integral, interpolation, FFT and baselines."""
import numpy as np
from scipy import integrate as si
from scipy import interpolate as sip
from scipy import ndimage, signal, sparse
from scipy.sparse.linalg import spsolve


def clean(x, y):
    """Drop non-finite pairs and sort by x."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    o = np.argsort(x[m], kind="stable")
    return x[m][o], y[m][o]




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


def baseline_anchors(x, y, anchors_x, kind="Linear"):
    """Baseline through user-chosen anchor points (y read from the data at each x)."""
    xs, ys = clean(x, y)
    ax_ = np.unique(np.asarray([a for a in anchors_x if np.isfinite(a)], float))
    if len(ax_) < 2:
        raise ValueError("give at least 2 anchor points")
    ay = np.interp(ax_, xs, ys)
    if kind == "Cubic Spline" and len(ax_) >= 3:
        return sip.CubicSpline(ax_, ay, extrapolate=True)(np.asarray(x, float))
    return np.interp(np.asarray(x, float), ax_, ay)


def power_spectrum(x, y):
    """One-sided power spectral density (periodogram, Hann window)."""
    xs, ys = clean(x, y)
    if len(xs) < 8:
        raise ValueError("a power spectrum needs at least 8 points")
    fs = 1.0 / float(np.mean(np.diff(xs)))
    return signal.periodogram(ys, fs=fs, window="hann", detrend="constant")
