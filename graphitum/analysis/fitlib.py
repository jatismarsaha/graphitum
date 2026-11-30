"""Fitting-function library, grouped by category.

Every entry: (category, function, parameter names, starting-value guesser, formula text,
example parameters, example x range). The examples document each model and drive the test
that every model can recover its own curve.
"""
import numpy as np
from scipy.special import erf, voigt_profile

LN2 = np.log(2)
RT = np.sqrt(np.pi / 2)
KB = 8.617333262e-5  # Boltzmann constant, eV/K


def _o(x):
    return np.argsort(x)


def _first_last(x, y):
    o = _o(x)
    return float(y[o[0]]), float(y[o[-1]]), float(x[o[0]]), float(x[o[-1]])


def _peak(x, y):
    y0 = float(np.percentile(y, 5))
    i = int(np.argmax(y))
    h = float(y[i]) - y0
    above = x[y > y0 + h / 2]
    fwhm = float(above.max() - above.min()) if len(above) > 1 else float(np.ptp(x)) / 10 or 1.0
    return y0, float(x[i]), max(h, 1e-12), max(fwhm, 1e-12)


def _span(x):
    return float(np.ptp(x)) or 1.0


# ---------------------------------------------------------------- guessers by family

def g_peak_area(scale):
    """Peaks parametrised by area A and width w; `scale` = height * width per unit area."""
    def g(x, y):
        y0, xc, h, fwhm = _peak(x, y)
        return [y0, xc, fwhm, h * fwhm * scale]
    return g


def g_peak_amp(width_div=1.0):
    def g(x, y):
        y0, xc, h, fwhm = _peak(x, y)
        return [y0, xc, fwhm / width_div, h]
    return g


def g_sigmoid(x, y):
    a1, a2, xf, xl = _first_last(x, y)
    return [a1, a2, float(np.median(x)), _span(x) / 10]


def g_decay(n):
    def g(x, y):
        f, l, xf, xl = _first_last(x, y)
        t = _span(x) / 3
        out = [l]
        for k in range(n):
            tk = t / (3 ** (n - 1 - k)) if n > 1 else t
            out += [(f - l) / n * np.exp(xf / tk), tk]
        return out
    return g


def g_grow(x, y):
    f, l, xf, xl = _first_last(x, y)
    t = _span(x) / 3
    d = np.exp(xl / t) - np.exp(xf / t)
    a = (l - f) / d if d else 1.0
    return [f - a * np.exp(xf / t), a, t]


def g_assoc(x, y):
    f, l, xf, xl = _first_last(x, y)
    return [f, l - f, _span(x) / 3]


def g_line_through(fn):
    """Linearisable models: fit a straight line to transformed data."""
    def g(x, y):
        try:
            with np.errstate(all="ignore"):
                return fn(x, y)
        except Exception:
            return None
    return g


def _loglog(x, y):
    m = (x > 0) & (y > 0)
    if m.sum() < 2:
        return [1.0, 1.0]
    b, la = np.polyfit(np.log(x[m]), np.log(y[m]), 1)
    return [float(np.exp(la)), float(b)]


def _semilog(x, y):
    m = y > 0
    if m.sum() < 2:
        return [1.0, 0.1]
    b, la = np.polyfit(x[m], np.log(y[m]), 1)
    return [float(np.exp(la)), float(b)]


def g_sine(x, y):
    o = _o(x)
    xs, ys = x[o], y[o]
    amp = np.abs(np.fft.rfft(ys - ys.mean()))
    k = int(np.argmax(amp[1:]) + 1) if len(amp) > 1 else 1
    period = _span(xs) / k
    # phase: try a few and keep the best
    best = None
    for xc in np.linspace(xs[0], xs[0] + period, 8, endpoint=False):
        r = np.sum((ys - (ys.mean() + np.ptp(ys) / 2 * np.sin(np.pi * (xs - xc) / (period / 2)))) ** 2)
        if best is None or r < best[0]:
            best = (r, xc)
    return [float(ys.mean()), float(np.ptp(ys)) / 2, float(best[1]), period / 2]


def g_ones(n):
    return lambda x, y: [1.0] * n


# ---------------------------------------------------------------- the library

def _hill(x, s, e, k, n):
    xn = np.power(np.abs(x), n)
    return s + (e - s) * xn / (np.power(np.abs(k), n) + xn)


LIB = {
    # -- peak functions
    "Gauss": ("Peak", lambda x, y0, xc, w, A: y0 + A / (w * RT) * np.exp(-2 * ((x - xc) / w) ** 2),
              ["y0", "xc", "w", "A"], g_peak_area(RT / 1.1774), "y0 + A/(w*sqrt(pi/2))*exp(-2((x-xc)/w)^2)",
              [1, 5, 1.2, 8], (0, 10)),
    "GaussAmp": ("Peak", lambda x, y0, xc, w, A: y0 + A * np.exp(-((x - xc) ** 2) / (2 * w ** 2)),
                 ["y0", "xc", "w", "A"], g_peak_amp(2.3548), "y0 + A*exp(-(x-xc)^2/(2w^2))", [1, 5, 0.6, 4], (0, 10)),
    "Lorentz": ("Peak", lambda x, y0, xc, w, A: y0 + 2 * A / np.pi * w / (4 * (x - xc) ** 2 + w ** 2),
                ["y0", "xc", "w", "A"], g_peak_area(np.pi / 2), "y0 + (2A/pi)*w/(4(x-xc)^2 + w^2)",
                [0.5, 4, 0.8, 3], (0, 10)),
    "Voigt": ("Peak", lambda x, y0, xc, A, wG, wL: y0 + A * voigt_profile(
        x - xc, np.abs(wG) / (2 * np.sqrt(2 * LN2)), np.abs(wL) / 2),
              ["y0", "xc", "A", "wG", "wL"],
              lambda x, y: (lambda p: [p[0], p[1], p[2] * p[3] * 1.3, p[3] / 1.6376, p[3] / 1.6376])(_peak(x, y)),
              "y0 + A*Voigt(x-xc; FWHM_G=wG, FWHM_L=wL)", [0.2, 5, 3, 0.8, 0.6], (0, 10)),
    "PseudoVoigt": ("Peak", lambda x, y0, xc, w, A, mu: y0 + A * (
        mu * 2 / np.pi * w / (4 * (x - xc) ** 2 + w ** 2)
        + (1 - mu) * np.sqrt(4 * LN2) / (np.sqrt(np.pi) * w) * np.exp(-4 * LN2 * (x - xc) ** 2 / w ** 2)),
                    ["y0", "xc", "w", "A", "mu"],
                    lambda x, y: (lambda p: [p[0], p[1], p[3], p[2] * p[3] * 1.3, 0.5])(_peak(x, y)),
                    "y0 + A*(mu*Lorentz + (1-mu)*Gauss), same FWHM w", [0.3, 5, 1.2, 4, 0.4], (0, 10)),
    "PearsonVII": ("Peak", lambda x, y0, xc, w, H, m: y0 + H / (1 + 4 * (2 ** (1 / np.abs(m)) - 1) * ((x - xc) / w) ** 2) ** np.abs(m),
                   ["y0", "xc", "w", "H", "m"],
                   lambda x, y: (lambda p: [p[0], p[1], p[3], p[2], 2.0])(_peak(x, y)),
                   "y0 + H/(1 + 4(2^(1/m)-1)((x-xc)/w)^2)^m", [0.2, 5, 1.0, 5, 1.8], (0, 10)),
    "BiGauss": ("Peak", lambda x, y0, xc, H, w1, w2: y0 + H * np.exp(-0.5 * ((x - xc) / np.where(x < xc, w1, w2)) ** 2),
                ["y0", "xc", "H", "w1", "w2"],
                lambda x, y: (lambda p: [p[0], p[1], p[2], p[3] / 2.355, p[3] / 2.355])(_peak(x, y)),
                "asymmetric Gaussian: sigma w1 left of xc, w2 right", [0.3, 4, 5, 0.6, 1.4], (0, 10)),
    "Asym2Sig": ("Peak", lambda x, y0, xc, A, w1, w2, w3: y0 + A / (1 + np.exp(-(x - xc + w1 / 2) / w2)) * (
        1 - 1 / (1 + np.exp(-(x - xc - w1 / 2) / w3))),
                 ["y0", "xc", "A", "w1", "w2", "w3"],
                 lambda x, y: (lambda p: [p[0], p[1], p[2] * 1.2, p[3], p[3] / 6, p[3] / 6])(_peak(x, y)),
                 "double-sigmoidal (asymmetric) peak", [0.2, 5, 4, 2, 0.3, 0.5], (0, 10)),
    "ExtremeValue": ("Peak", lambda x, y0, xc, w, A: y0 + A * np.exp(-np.exp(-(x - xc) / w) - (x - xc) / w + 1),
                     ["y0", "xc", "w", "A"], g_peak_amp(2.45), "Gumbel peak: y0 + A*exp(-exp(-z) - z + 1), z = (x-xc)/w",
                     [0.1, 4, 0.8, 3], (0, 10)),
    "LogNormal": ("Peak", lambda x, y0, xc, w, A: y0 + A / (np.sqrt(2 * np.pi) * w * x) * np.exp(-(np.log(x / xc)) ** 2 / (2 * w ** 2)),
                  ["y0", "xc", "w", "A"],
                  lambda x, y: (lambda p: [p[0], max(p[1], 1e-6), 0.3, p[2] * np.sqrt(2 * np.pi) * 0.3 * max(p[1], 1e-6)])(_peak(x, y)),
                  "y0 + A/(sqrt(2pi)*w*x)*exp(-ln(x/xc)^2/(2w^2))", [0.1, 3, 0.4, 5], (0.2, 10)),
    "Weibull peak": ("Peak", lambda x, y0, xc, A, w, k: y0 + A * (k / w) * (np.clip(x - xc, 0, None) / w) ** (k - 1) * np.exp(-(np.clip(x - xc, 0, None) / w) ** k),
                     ["y0", "xc", "A", "w", "k"],
                     lambda x, y: (lambda p: [p[0], float(np.min(x)), p[2] * p[3] * 1.2, p[1] - float(np.min(x)) or 1.0, 2.0])(_peak(x, y)),
                     "y0 + A*(k/w)*((x-xc)/w)^(k-1)*exp(-((x-xc)/w)^k)", [0.1, 0.5, 6, 3, 2.5], (0.5, 12)),
    # -- exponential
    "ExpDecay1": ("Exponential", lambda x, y0, A1, t1: y0 + A1 * np.exp(-x / t1), ["y0", "A1", "t1"], g_decay(1),
                  "y0 + A1*exp(-x/t1)", [2, 10, 3], (0, 10)),
    "ExpDecay2": ("Exponential", lambda x, y0, A1, t1, A2, t2: y0 + A1 * np.exp(-x / t1) + A2 * np.exp(-x / t2),
                  ["y0", "A1", "t1", "A2", "t2"], g_decay(2), "y0 + A1*exp(-x/t1) + A2*exp(-x/t2)  (TRPL bi-exponential)",
                  [1, 6, 0.8, 4, 5], (0, 20)),
    "ExpDecay3": ("Exponential", lambda x, y0, A1, t1, A2, t2, A3, t3: y0 + A1 * np.exp(-x / t1) + A2 * np.exp(-x / t2) + A3 * np.exp(-x / t3),
                  ["y0", "A1", "t1", "A2", "t2", "A3", "t3"], g_decay(3), "y0 + sum of three exponential decays",
                  [0.5, 5, 0.3, 4, 3, 2, 25], (0, 100)),
    "ExpGrow1": ("Exponential", lambda x, y0, A1, t1: y0 + A1 * np.exp(x / t1), ["y0", "A1", "t1"], g_grow,
                 "y0 + A1*exp(x/t1)", [1, 0.5, 3], (0, 10)),
    "ExpAssoc": ("Exponential", lambda x, y0, A1, t1: y0 + A1 * (1 - np.exp(-x / t1)), ["y0", "A1", "t1"], g_assoc,
                 "y0 + A1*(1 - exp(-x/t1))  (rise to maximum)", [1, 5, 2], (0, 10)),
    "Exponential": ("Exponential", lambda x, a, b: a * np.exp(b * x), ["a", "b"], g_line_through(_semilog),
                    "a*exp(b*x)", [2, 0.3], (0, 8)),
    "StretchedExp": ("Exponential", lambda x, y0, A, t, beta: y0 + A * np.exp(-(np.abs(x) / t) ** beta),
                     ["y0", "A", "t", "beta"],
                     lambda x, y: (lambda p: [p[0], p[1], p[2], 0.8])(g_decay(1)(x, y)),
                     "y0 + A*exp(-(x/t)^beta)  (KWW)", [0.2, 5, 3, 0.6], (0, 20)),
    # -- growth and sigmoidal
    "Boltzmann": ("Growth/Sigmoidal", lambda x, A1, A2, x0, dx: A2 + (A1 - A2) / (1 + np.exp((x - x0) / dx)),
                  ["A1", "A2", "x0", "dx"], g_sigmoid, "A2 + (A1-A2)/(1+exp((x-x0)/dx))", [1, 9, 5, 0.7], (0, 10)),
    "Logistic": ("Growth/Sigmoidal", lambda x, A1, A2, x0, p: A2 + (A1 - A2) / (1 + np.power(np.abs(x / x0), p)),
                 ["A1", "A2", "x0", "p"], lambda x, y: g_sigmoid(x, y)[:3] + [2.0],
                 "A2 + (A1-A2)/(1+(x/x0)^p)", [1, 9, 4, 3], (0.1, 10)),
    "DoseResp": ("Growth/Sigmoidal", lambda x, A1, A2, LOGx0, p: A1 + (A2 - A1) / (1 + 10 ** ((LOGx0 - x) * p)),
                 ["A1", "A2", "LOGx0", "p"], lambda x, y: g_sigmoid(x, y)[:3] + [1.0],
                 "A1 + (A2-A1)/(1+10^((LOGx0-x)*p))", [5, 95, -6, 1.2], (-9, -3)),
    "Hill": ("Growth/Sigmoidal", _hill, ["START", "END", "k", "n"], lambda x, y: g_sigmoid(x, y)[:3] + [2.0],
             "START + (END-START)*x^n/(k^n + x^n)", [1, 9, 4, 3], (0.1, 10)),
    "Gompertz": ("Growth/Sigmoidal", lambda x, a, xc, k: a * np.exp(-np.exp(-k * (x - xc))),
                 ["a", "xc", "k"], lambda x, y: [float(np.max(y)), float(np.median(x)), 4 / _span(x)],
                 "a*exp(-exp(-k(x-xc)))", [8, 4, 1.2], (0, 10)),
    "Richards": ("Growth/Sigmoidal", lambda x, a, xc, k, d: a * (1 + (d - 1) * np.exp(-k * (x - xc))) ** (1 / (1 - d)),
                 ["a", "xc", "k", "d"], lambda x, y: [float(np.max(y)), float(np.median(x)), 4 / _span(x), 2.0],
                 "a*(1+(d-1)exp(-k(x-xc)))^(1/(1-d))", [8, 4, 1.2, 2.5], (0, 10)),
    "Avrami": ("Growth/Sigmoidal", lambda x, k, n: 1 - np.exp(-k * np.abs(x) ** n), ["k", "n"],
               lambda x, y: [1 / max(float(np.median(x)), 1e-9) ** 2, 2.0], "1 - exp(-k*x^n)  (crystallised fraction)",
               [0.02, 2.5], (0.01, 10)),
    "WeibullCDF": ("Growth/Sigmoidal", lambda x, a, l, k: a * (1 - np.exp(-(np.abs(x) / l) ** k)), ["a", "l", "k"],
                   lambda x, y: [float(np.max(y)), float(np.median(x)), 2.0], "a*(1 - exp(-(x/l)^k))", [5, 4, 2.2], (0.01, 10)),
    "ErfStep": ("Growth/Sigmoidal", lambda x, y0, A, xc, w: y0 + A / 2 * (1 + erf((x - xc) / (np.sqrt(2) * w))),
                ["y0", "A", "xc", "w"], lambda x, y: (lambda s: [s[0], s[1] - s[0], s[2], s[3]])(g_sigmoid(x, y)),
                "y0 + A/2*(1 + erf((x-xc)/(sqrt2*w)))  (edge / knife-edge)", [1, 6, 5, 0.8], (0, 10)),
    # -- power and saturation
    "Power": ("Power", lambda x, a, b: a * np.power(np.abs(x), b), ["a", "b"], g_line_through(_loglog), "a*x^b",
              [2, 1.5], (0.1, 10)),
    "Allometric2": ("Power", lambda x, a, b, c: a + b * np.power(np.abs(x), c), ["a", "b", "c"],
                    lambda x, y: [float(np.min(y))] + (_loglog(x, y - np.min(y) + 1e-9 * np.ptp(y))),
                    "a + b*x^c", [1, 2, 1.3], (0.1, 10)),
    "Langmuir": ("Power", lambda x, Qm, K: Qm * K * x / (1 + K * x), ["Qm", "K"],
                 lambda x, y: [float(np.max(y)) * 1.2, 2 / max(float(np.median(x)), 1e-9)],
                 "Qm*K*x/(1 + K*x)  (adsorption isotherm)", [8, 0.6], (0, 20)),
    "Freundlich": ("Power", lambda x, K, n: K * np.power(np.abs(x), 1 / n), ["K", "n"],
                   lambda x, y: (lambda p: [p[0], 1 / p[1] if p[1] else 1.0])(_loglog(x, y)), "K*x^(1/n)",
                   [2, 2.5], (0.1, 20)),
    "MichaelisMenten": ("Power", lambda x, Vmax, Km: Vmax * x / (Km + x), ["Vmax", "Km"],
                        lambda x, y: [float(np.max(y)) * 1.2, float(np.median(x))], "Vmax*x/(Km + x)", [10, 2], (0, 20)),
    # -- rational, logarithmic, polynomial-like
    "Reciprocal": ("Rational", lambda x, a, b: a + b / x, ["a", "b"],
                   lambda x, y: list(np.polyfit(1 / x, y, 1)[::-1]) if np.all(x != 0) else [1.0, 1.0],
                   "a + b/x", [1, 4], (0.5, 10)),
    "Rational0": ("Rational", lambda x, a, b, c: (b + c * x) / (1 + a * x), ["a", "b", "c"], g_ones(3),
                  "(b + c*x)/(1 + a*x)", [0.5, 1, 3], (0, 10)),
    "Logarithm": ("Logarithm", lambda x, a, b: a + b * np.log(x), ["a", "b"],
                  lambda x, y: list(np.polyfit(np.log(x[x > 0]), y[x > 0], 1)[::-1]) if (x > 0).sum() > 1 else [1.0, 1.0],
                  "a + b*ln(x)", [1, 2], (0.5, 20)),
    "Linear": ("Polynomial", lambda x, a, b: a + b * x, ["a", "b"], lambda x, y: list(np.polyfit(x, y, 1)[::-1]),
               "a + b*x", [1, 2], (0, 10)),
    "Proportional": ("Polynomial", lambda x, b: b * x, ["b"],
                     lambda x, y: [float(np.sum(x * y) / max(np.sum(x * x), 1e-300))], "b*x (through the origin)",
                     [2.5], (0, 10)),
    "Parabola": ("Polynomial", lambda x, A, B, C: A + B * x + C * x ** 2, ["A", "B", "C"],
                 lambda x, y: list(np.polyfit(x, y, 2)[::-1]), "A + B*x + C*x^2", [1, -2, 0.5], (0, 10)),
    "Cubic": ("Polynomial", lambda x, A, B, C, D: A + B * x + C * x ** 2 + D * x ** 3, ["A", "B", "C", "D"],
              lambda x, y: list(np.polyfit(x, y, 3)[::-1]), "A + B*x + C*x^2 + D*x^3", [1, -2, 0.5, 0.05], (0, 10)),
    # -- waveform
    "Sine": ("Waveform", lambda x, y0, A, xc, w: y0 + A * np.sin(np.pi * (x - xc) / w), ["y0", "A", "xc", "w"], g_sine,
             "y0 + A*sin(pi*(x-xc)/w)", [1, 2, 0.5, 1.7], (0, 10)),
    "SineDamp": ("Waveform", lambda x, y0, A, xc, w, t0: y0 + A * np.exp(-x / t0) * np.sin(np.pi * (x - xc) / w),
                 ["y0", "A", "xc", "w", "t0"], lambda x, y: g_sine(x, y) + [_span(x) / 2],
                 "y0 + A*exp(-x/t0)*sin(pi*(x-xc)/w)", [0.5, 4, 0.3, 1.2, 6], (0, 15)),
    "SineSqr": ("Waveform", lambda x, y0, A, xc, w: y0 + A * np.sin(np.pi * (x - xc) / w) ** 2,
                ["y0", "A", "xc", "w"], lambda x, y: (lambda s: [s[0] - s[1], 2 * s[1], s[2] - s[3] / 2, 2 * s[3]])(g_sine(x, y)),  # sin^2 z = (1 - cos 2z)/2
                "y0 + A*sin^2(pi*(x-xc)/w)", [1, 3, 0.4, 3], (0, 10)),
    "Cosine": ("Waveform", lambda x, y0, A, f, phi: y0 + A * np.cos(2 * np.pi * f * x + phi), ["y0", "A", "f", "phi"],
               lambda x, y: (lambda s: [s[0], s[1], 1 / (2 * s[3]), -np.pi * s[2] / s[3] - np.pi / 2])(g_sine(x, y)),
               "y0 + A*cos(2pi*f*x + phi)", [1, 2, 0.3, 0.5], (0, 10)),
    # -- physics and materials
    "Arrhenius": ("Physics/Materials", lambda T, A, Ea: A * np.exp(-Ea / (KB * T)), ["A", "Ea"],
                  lambda T, y: (lambda p: [float(np.exp(p[1])), float(-p[0] * KB)])(
                      np.polyfit(1 / T[y > 0], np.log(y[y > 0]), 1)) if (y > 0).sum() > 1 else [1.0, 0.1],
                  "A*exp(-Ea/(kB*T)), T in K, Ea in eV", [5e3, 0.35], (250, 400)),
    "Urbach": ("Physics/Materials", lambda E, E0, Eu: np.exp((E - E0) / Eu), ["E0", "Eu"],
               lambda E, y: (lambda p: [float(-np.log(max(p[0], 1e-300)) / p[1]) if p[1] else float(np.mean(E)),
                                        1 / p[1] if p[1] else 0.05])(_semilog(E, y)),
               "exp((E-E0)/Eu): absorption tail; Eu = Urbach energy, E0 = energy where y reaches 1",
               [1.6, 0.025], (1.4, 1.6)),
    "Diode": ("Physics/Materials", lambda V, I0, n: I0 * (np.exp(V / (n * 0.025852)) - 1), ["I0", "n"],
              lambda V, y: [max(float(np.min(np.abs(y[y != 0]))) if np.any(y != 0) else 1e-12, 1e-15), 1.5],
              "I0*(exp(V/(n*kT/q)) - 1), kT/q = 25.85 mV", [1e-9, 1.6], (0, 0.6)),
    "CurieWeiss": ("Physics/Materials", lambda T, C, theta: C / (T - theta), ["C", "theta"],
                   lambda T, y: (lambda p: [1 / p[0] if p[0] else 1.0, -p[1] / p[0] if p[0] else 0.0])(np.polyfit(T, 1 / y, 1))
                   if np.all(y != 0) else [1.0, 0.0], "C/(T - theta)", [2.0, 50], (100, 300)),
    "TaucDirect": ("Physics/Materials", lambda E, A, Eg: A * np.sqrt(np.clip(E - Eg, 0, None)) / E, ["A", "Eg"],
                   lambda E, y: [float(np.max(y * E)) / np.sqrt(max(_span(E), 1e-9)), float(np.min(E)) + 0.1 * _span(E)],
                   "A*sqrt(E-Eg)/E: direct-gap absorption edge", [5, 1.55], (1.3, 2.2)),
    "Planck": ("Physics/Materials", lambda lam, A, T: A / lam ** 5 / (np.exp(1.438777e7 / (lam * T)) - 1), ["A", "T"],
               lambda lam, y: [float(np.max(y)) * float(lam[np.argmax(y)]) ** 5 * (np.exp(1.438777e7 / (lam[np.argmax(y)] * 2.897771955e6 / lam[np.argmax(y)])) - 1),
                               2.897771955e6 / float(lam[np.argmax(y)])],
               "A/lambda^5/(exp(hc/(lambda kB T))-1), lambda in nm", [1e15, 3000], (300, 2500)),
    "DebyeRelax": ("Physics/Materials", lambda x, e_inf, de, tau: e_inf + de / (1 + (2 * np.pi * x * tau) ** 2),
                   ["e_inf", "de", "tau"],
                   lambda x, y: (lambda f, l, *_: [l, f - l, 1 / (2 * np.pi * float(np.median(x)))])(*_first_last(x, y)),
                   "e_inf + de/(1+(2pi f tau)^2): real permittivity", [3, 20, 1e-3], (1, 1e4)),
}

CATEGORIES = sorted({v[0] for v in LIB.values()})


def by_category():
    out = {}
    for name, entry in LIB.items():
        out.setdefault(entry[0], []).append(name)
    return out
