"""Descriptive statistics and hypothesis tests."""
import math

import numpy as np
from scipy import stats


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


def anova_twoway(values, factor_a, factor_b, interaction=True):
    """Two-way ANOVA (type II sums of squares) on long-format data: one value per row,
    with the level of factor A and factor B for that row."""
    import pandas as pd
    import statsmodels.api as sm
    from statsmodels.formula.api import ols
    df = pd.DataFrame({"v": np.asarray(values, float), "a": [str(v) for v in factor_a],
                       "b": [str(v) for v in factor_b]})
    df = df[np.isfinite(df["v"])]
    if df["a"].nunique() < 2 or df["b"].nunique() < 2:
        raise ValueError("each factor needs at least 2 levels")
    model = ols("v ~ C(a) * C(b)" if interaction else "v ~ C(a) + C(b)", data=df).fit()
    table = sm.stats.anova_lm(model, typ=2)
    names = {"C(a)": "Factor A", "C(b)": "Factor B", "C(a):C(b)": "A × B", "Residual": "Error"}
    return [{"source": names.get(i, i), "df": float(r["df"]), "SS": float(r["sum_sq"]),
             "F": float(r["F"]) if np.isfinite(r["F"]) else math.nan,
             "p": float(r["PR(>F)"]) if np.isfinite(r["PR(>F)"]) else math.nan}
            for i, r in table.iterrows()]


def correlation_matrix(columns, method="pearson"):
    """Pairwise correlation matrix (pairwise-complete observations)."""
    import pandas as pd
    n = max(len(c) for c in columns)
    df = pd.DataFrame({i: np.concatenate([np.asarray(c, float), np.full(n - len(c), np.nan)])
                       for i, c in enumerate(columns)})
    return df.corr(method=method).to_numpy()
