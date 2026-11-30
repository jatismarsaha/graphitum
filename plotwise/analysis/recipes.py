"""Field-specific analyses that return the numbers each field reports, plus plain-language
interpretation of statistical results and a test-selection advisor."""
import math

import numpy as np

from .fitting import fit
from .signal import clean

KB_EV = 8.617333262e-5   # Boltzmann constant, eV/K
R_GAS = 8.314462618      # J/(mol K)


# ---------------------------------------------------------------- solar cells

def solar_cell_jv(v, j, pin=100.0, area=None):
    """Photovoltaic parameters from an illuminated J-V curve.

    v in volts, j in mA/cm² (either sign convention: the photocurrent may be positive or negative).
    pin is the incident power in mW/cm² (100 = AM1.5G one sun).
    Returns Voc (V), Jsc (mA/cm²), Vmp, Jmp, Pmax (mW/cm²), FF (%), PCE (%), Rs and Rsh (ohm·cm²).
    """
    v, j = clean(v, j)
    if len(v) < 5:
        raise ValueError("a J-V curve needs at least 5 points")
    if np.interp(0.0, v, j) < 0:  # photocurrent negative at short circuit: flip to the "generator" convention
        j = -j
    jsc = float(np.interp(0.0, v, j))
    if jsc <= 0:
        raise ValueError("no photocurrent at 0 V: is this an illuminated J-V curve?")
    sign = np.sign(j)
    cross = np.flatnonzero((sign[:-1] > 0) & (sign[1:] <= 0))
    if not len(cross):
        raise ValueError("the current never crosses zero, so Voc is outside the measured range")
    i = cross[0]
    voc = float(v[i] - j[i] * (v[i + 1] - v[i]) / (j[i + 1] - j[i]))
    vg = np.linspace(0, voc, 2000)
    jg = np.interp(vg, v, j)
    p = vg * jg
    k = int(np.argmax(p))
    pmax = float(p[k])
    ff = 100 * pmax / (voc * jsc)
    # series resistance from the slope near Voc, shunt resistance from the slope near Jsc
    near_voc = (v > voc - 0.05 * voc) & (v < voc + 0.05 * voc)
    near_jsc = np.abs(v) < max(0.1 * voc, 1e-9)
    def resistance(mask):
        """1/slope in ohm·cm² (j is mA/cm²); inf when the slope is not resolved above its own noise."""
        if mask.sum() < 4:
            return math.nan
        (s, _), cov = np.polyfit(v[mask], j[mask], 1, cov=True)
        if s >= 0 or abs(s) < 2 * math.sqrt(abs(cov[0, 0])):
            return math.inf
        return float(-1000.0 / s)

    rs, rsh = resistance(near_voc), resistance(near_jsc)
    out = {"Voc (V)": voc, "Jsc (mA/cm²)": jsc, "Vmp (V)": float(vg[k]), "Jmp (mA/cm²)": float(jg[k]),
           "Pmax (mW/cm²)": pmax, "FF (%)": ff, "PCE (%)": 100 * pmax / pin, "Rs (Ω·cm²)": rs, "Rsh (Ω·cm²)": rsh}
    if area:
        out["Isc (mA)"] = jsc * area
    return out


# ---------------------------------------------------------------- biology, pharmacology, chemistry

def dose_response(conc, response, log_input=False):
    """Four-parameter logistic dose-response: IC50/EC50, Hill slope, bottom and top."""
    x, y = clean(conc, response)
    lx = x if log_input else np.log10(np.where(x > 0, x, np.nan))
    ok = np.isfinite(lx)
    r = fit("DoseResp", lx[ok], y[ok])
    a1, a2, logx0, p = r["values"]
    return {"IC50/EC50": 10 ** logx0, "log IC50": logx0, "log IC50 error": r["errors"][2], "Hill slope": p,
            "Bottom": min(a1, a2), "Top": max(a1, a2), "R2": r["R2"], "fit": r}


def michaelis_menten(s, v):
    r = fit("MichaelisMenten", *clean(s, v))
    vmax, km = r["values"]
    return {"Vmax": vmax, "Vmax error": r["errors"][0], "Km": km, "Km error": r["errors"][1],
            "kcat/Km (per unit enzyme)": vmax / km if km else math.nan, "R2": r["R2"], "fit": r}


def arrhenius(temperature_k, rate):
    """Activation energy from rate constants at several temperatures (ln k vs 1/T)."""
    t, k = clean(temperature_k, rate)
    m = (t > 0) & (k > 0)
    if m.sum() < 3:
        raise ValueError("Arrhenius needs 3+ positive temperatures (K) and rates")
    (slope, inter), cov = np.polyfit(1 / t[m], np.log(k[m]), 1, cov=True)
    ea_ev = -slope * KB_EV
    return {"Ea (eV)": ea_ev, "Ea error (eV)": math.sqrt(cov[0, 0]) * KB_EV, "Ea (kJ/mol)": -slope * R_GAS / 1000,
            "Pre-factor A": math.exp(inter), "R2": float(np.corrcoef(1 / t[m], np.log(k[m]))[0, 1] ** 2)}


def first_order_kinetics(t, c):
    """Exponential decay of a concentration: rate constant and half-life."""
    r = fit("ExpDecay1", *clean(t, c))
    tau = r["values"][2]
    return {"k (1/time)": 1 / tau, "half-life": tau * math.log(2), "lifetime tau": tau, "R2": r["R2"], "fit": r}


def doubling_time(t, od, window=5):
    """Doubling time from the steepest stretch of log(OD) (exponential growth phase)."""
    t, od = clean(t, od)
    m = od > 0
    t, ly = t[m], np.log(od[m])
    if len(t) < window + 1:
        raise ValueError(f"need at least {window + 1} positive readings")
    best = None
    for i in range(len(t) - window + 1):
        s, b = np.polyfit(t[i:i + window], ly[i:i + window], 1)
        if best is None or s > best[0]:
            best = (s, i)
    rate, i = best
    if rate <= 0:
        raise ValueError("the readings never increase, so there is no growth phase")
    return {"growth rate (1/time)": rate, "doubling time": math.log(2) / rate,
            "exponential phase from": float(t[i]), "exponential phase to": float(t[i + window - 1])}


def urbach_energy(energy_ev, absorbance, e_lo, e_hi):
    """Urbach energy from the slope of ln(absorbance) in the band-tail range."""
    e, a = clean(energy_ev, absorbance)
    m = (e >= e_lo) & (e <= e_hi) & (a > 0)
    if m.sum() < 3:
        raise ValueError("choose a range with 3+ positive points on the absorption tail")
    slope, _ = np.polyfit(e[m], np.log(a[m]), 1)
    if slope <= 0:
        raise ValueError("absorbance does not rise with energy in that range")
    return {"Urbach energy (meV)": 1000 / slope}


# ---------------------------------------------------------------- plain-language results

def interpret_p(p, alpha=0.05, what="the groups differ"):
    """One plain sentence for a p-value."""
    if not np.isfinite(p):
        return "The test could not give a p-value for this data."
    ps = "p < 0.001" if p < 0.001 else f"p = {p:.3g}"
    if p < alpha:
        return f"Yes, {what} at the {alpha:g} level ({ps})."
    return f"No evidence that {what} at the {alpha:g} level ({ps}). This does not prove they are the same."


def interpret_r(r):
    a = abs(r)
    size = "very strong" if a >= 0.9 else "strong" if a >= 0.7 else "moderate" if a >= 0.4 else "weak" if a >= 0.2 else "negligible"
    return f"{size.capitalize()} {'positive' if r > 0 else 'negative'} relationship (r = {r:.3f})."


# ---------------------------------------------------------------- which test should I use?

GOALS = ["Compare groups", "Relationship between two variables", "Check if my data is normal",
         "Agreement between two methods", "Find structure in many variables"]


def advise(goal, groups=2, paired=False, normal=True):
    """Recommend a statistical test. Returns (test, menu path, reason)."""
    if goal == "Relationship between two variables":
        return ("Pearson correlation" if normal else "Spearman correlation",
                "Statistics > Correlation (Pearson, Spearman)",
                "Pearson for straight-line relationships in normal data; Spearman for any monotonic trend or ranks.")
    if goal == "Check if my data is normal":
        return ("Shapiro-Wilk test + Q-Q plot", "Statistics > Normality Test; Plot > Statistical > Q-Q",
                "The test gives a p-value; the Q-Q plot shows where the data departs from normal.")
    if goal == "Agreement between two methods":
        return ("Bland-Altman plot", "Plot > Statistical > Bland-Altman Plot",
                "Correlation measures association, not agreement; Bland-Altman shows the bias and limits of agreement.")
    if goal == "Find structure in many variables":
        return ("PCA, then clustering", "Statistics > Multivariate",
                "PCA shows which variables move together; K-means or hierarchical clustering groups similar samples.")
    groups = int(groups)
    if groups <= 1:
        return ("One-sample t-test" if normal else "Wilcoxon signed-rank (one sample)",
                "Statistics > One-Sample t-Test" if normal else "Statistics > Nonparametric Tests > Wilcoxon",
                "Compares one group's mean (or median) with a reference value.")
    if groups == 2:
        if paired:
            return ("Paired t-test" if normal else "Wilcoxon signed-rank",
                    "Statistics > Paired t-Test" if normal else "Statistics > Nonparametric Tests > Wilcoxon Signed-Rank",
                    "The same samples measured twice (before/after): compare the differences.")
        return ("Welch two-sample t-test" if normal else "Mann-Whitney U",
                "Statistics > Two-Sample t-Test" if normal else "Statistics > Nonparametric Tests > Mann-Whitney U",
                "Two independent groups. Welch's version does not assume equal variances.")
    if paired:
        return ("Repeated-measures ANOVA" if normal else "Friedman test",
                "Statistics > ANOVA Extras > Repeated-Measures ANOVA" if normal
                else "Statistics > Nonparametric Tests > Friedman",
                "The same subjects under 3+ conditions.")
    return ("One-way ANOVA with Tukey post-hoc" if normal else "Kruskal-Wallis",
            "Statistics > One-Way ANOVA (with Tukey)" if normal else "Statistics > Nonparametric Tests > Kruskal-Wallis",
            "3+ independent groups. If the result is significant, the post-hoc test shows which pairs differ.")
