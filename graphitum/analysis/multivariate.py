"""Nonparametric tests, variance and outlier tests, ANOVA extras, multivariate methods,
and the data behind statistical plots (Q-Q, ECDF, Bland-Altman)."""
import math

import numpy as np
from scipy import stats


def _finite(a):
    a = np.asarray(a, float)
    return a[np.isfinite(a)]


def _pair(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    m = np.isfinite(a) & np.isfinite(b)
    return a[m], b[m]


# ---------------------------------------------------------------- nonparametric tests

def mann_whitney(a, b):
    r = stats.mannwhitneyu(_finite(a), _finite(b), alternative="two-sided")
    return {"U": float(r.statistic), "p": float(r.pvalue)}


def wilcoxon_signed(a, b=None):
    """Paired (a vs b) or one-sample (a vs 0) Wilcoxon signed-rank test."""
    r = stats.wilcoxon(_finite(a)) if b is None else stats.wilcoxon(*_pair(a, b))
    return {"W": float(r.statistic), "p": float(r.pvalue)}


def kruskal(groups):
    gs = [_finite(g) for g in groups]
    if len(gs) < 2 or any(len(g) < 1 for g in gs):
        raise ValueError("Kruskal-Wallis needs 2+ non-empty groups")
    h, p = stats.kruskal(*gs)
    return {"H": float(h), "p": float(p)}


def friedman(groups):
    """Friedman test: one row per subject, one column per condition."""
    n = min(len(g) for g in groups)
    m = np.vstack([np.asarray(g, float)[:n] for g in groups])
    m = m[:, np.all(np.isfinite(m), axis=0)]
    if m.shape[0] < 3 or m.shape[1] < 2:
        raise ValueError("Friedman needs 3+ conditions with 2+ complete subjects")
    chi, p = stats.friedmanchisquare(*m)
    return {"chi2": float(chi), "p": float(p)}


def ks_two(a, b):
    r = stats.ks_2samp(_finite(a), _finite(b))
    return {"D": float(r.statistic), "p": float(r.pvalue)}


# ---------------------------------------------------------------- variance, outliers, counts

def levene(groups):
    w, p = stats.levene(*[_finite(g) for g in groups])
    return {"W": float(w), "p": float(p)}


def f_test(a, b):
    a, b = _finite(a), _finite(b)
    f = np.var(a, ddof=1) / np.var(b, ddof=1)
    d1, d2 = len(a) - 1, len(b) - 1
    return {"F": float(f), "p": float(2 * min(stats.f.cdf(f, d1, d2), stats.f.sf(f, d1, d2)))}


def grubbs(a, alpha=0.05):
    """Two-sided Grubbs test for a single outlier."""
    a = _finite(a)
    n = len(a)
    if n < 3:
        raise ValueError("the Grubbs test needs at least 3 values")
    sd = np.std(a, ddof=1)
    i = int(np.argmax(np.abs(a - a.mean())))
    if sd == 0:
        return {"G": 0.0, "critical": math.nan, "value": float(a[i]), "outlier": False}
    g = abs(a[i] - a.mean()) / sd
    t = stats.t.ppf(1 - alpha / (2 * n), n - 2)
    crit = (n - 1) / math.sqrt(n) * math.sqrt(t ** 2 / (n - 2 + t ** 2))
    return {"G": float(g), "critical": float(crit), "value": float(a[i]), "outlier": bool(g > crit)}


DIXON_Q95 = {3: 0.970, 4: 0.829, 5: 0.710, 6: 0.625, 7: 0.568, 8: 0.526, 9: 0.493, 10: 0.466}


def dixon_q(a):
    """Dixon Q test at 95% on the most extreme value (3 to 10 values)."""
    a = np.sort(_finite(a))
    n = len(a)
    if n not in DIXON_Q95:
        raise ValueError("the Dixon Q test is defined here for 3 to 10 values")
    rng = a[-1] - a[0]
    if rng == 0:
        return {"Q": 0.0, "critical": DIXON_Q95[n], "value": float(a[0]), "outlier": False}
    lo, hi = (a[1] - a[0]) / rng, (a[-1] - a[-2]) / rng
    q, v = (lo, a[0]) if lo > hi else (hi, a[-1])
    return {"Q": float(q), "critical": DIXON_Q95[n], "value": float(v), "outlier": bool(q > DIXON_Q95[n])}


def chi2_independence(table):
    """Chi-square test of independence on a table of counts (rows x columns)."""
    t = np.asarray(table, float)
    t = t[np.all(np.isfinite(t), axis=1)]
    chi, p, dof, _ = stats.chi2_contingency(t)
    return {"chi2": float(chi), "dof": int(dof), "p": float(p)}


def proportion_test(successes, trials, p0=0.5):
    r = stats.binomtest(int(successes), int(trials), p0)
    ci = r.proportion_ci()
    return {"proportion": successes / trials, "p": float(r.pvalue), "CI low": float(ci.low),
            "CI high": float(ci.high)}


# ---------------------------------------------------------------- ANOVA extras

def anova_rm(groups):
    """One-way repeated-measures ANOVA: rows = subjects, columns = conditions."""
    import pandas as pd
    from statsmodels.stats.anova import AnovaRM
    n = min(len(g) for g in groups)
    m = np.vstack([np.asarray(g, float)[:n] for g in groups]).T
    m = m[np.all(np.isfinite(m), axis=1)]
    if m.shape[0] < 2 or m.shape[1] < 2:
        raise ValueError("repeated-measures ANOVA needs 2+ conditions and 2+ complete subjects")
    df = pd.DataFrame([{"s": i, "c": j, "v": m[i, j]} for i in range(m.shape[0]) for j in range(m.shape[1])])
    t = AnovaRM(df, "v", "s", within=["c"]).fit().anova_table
    return {"F": float(t["F Value"].iloc[0]), "df1": float(t["Num DF"].iloc[0]),
            "df2": float(t["Den DF"].iloc[0]), "p": float(t["Pr > F"].iloc[0])}


def pairwise(groups, method="holm"):
    """All pairwise Welch t-tests with a correction: bonferroni, holm, sidak or fdr_bh.
    Returns [(i, j, mean difference, raw p, adjusted p)]."""
    from statsmodels.stats.multitest import multipletests
    gs = [_finite(g) for g in groups]
    pairs = [(i, j) for i in range(len(gs)) for j in range(i + 1, len(gs))]
    raw = [float(stats.ttest_ind(gs[i], gs[j], equal_var=False).pvalue) for i, j in pairs]
    adj = multipletests(raw, method=method)[1]
    return [(i, j, float(gs[i].mean() - gs[j].mean()), p, float(q)) for (i, j), p, q in zip(pairs, raw, adj)]


def games_howell(groups):
    """Games-Howell post-hoc test (unequal variances and group sizes). [(i, j, diff, p)]"""
    gs = [_finite(g) for g in groups]
    out = []
    for i in range(len(gs)):
        for j in range(i + 1, len(gs)):
            a, b = gs[i], gs[j]
            va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
            d = a.mean() - b.mean()
            df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
            q = abs(d) / math.sqrt(va + vb) * math.sqrt(2)
            out.append((i, j, float(d), float(stats.studentized_range.sf(q, len(gs), df))))
    return out


# ---------------------------------------------------------------- multivariate

def _matrix(columns):
    n = min(len(c) for c in columns)
    X = np.column_stack([np.asarray(c, float)[:n] for c in columns])
    keep = np.all(np.isfinite(X), axis=1)
    return X[keep], np.flatnonzero(keep)


def _scale(X):
    sd = X.std(axis=0, ddof=1)
    return (X - X.mean(axis=0)) / np.where(sd == 0, 1, sd)


def pca(columns, standardize=True):
    """Principal component analysis: scores, loadings, eigenvalues and explained variance (%)."""
    X, rows = _matrix(columns)
    if X.shape[0] < 3 or X.shape[1] < 2:
        raise ValueError("PCA needs 2+ variables and 3+ complete observations")
    if standardize and np.any(X.std(axis=0) == 0):
        raise ValueError("a variable is constant, so it cannot be standardized")
    X = _scale(X) if standardize else X - X.mean(axis=0)
    _, S, Vt = np.linalg.svd(X, full_matrices=False)
    var = S ** 2 / (X.shape[0] - 1)
    Vt = Vt * np.sign(Vt[np.arange(len(Vt)), np.argmax(np.abs(Vt), axis=1)])[:, None]  # stable signs
    return {"scores": X @ Vt.T, "loadings": Vt.T * np.sqrt(var), "eigenvalues": var,
            "explained": 100 * var / var.sum(), "rows": rows}


def kmeans(columns, k=3, standardize=True, seed=0):
    from scipy.cluster.vq import kmeans2
    X, rows = _matrix(columns)
    if len(X) < k:
        raise ValueError("there are fewer complete rows than clusters")
    _, labels = kmeans2(_scale(X) if standardize else X, k, minit="++", seed=seed)
    return {"labels": labels + 1, "rows": rows}


def hierarchical(columns, k=3, method="ward", standardize=True):
    from scipy.cluster.hierarchy import fcluster, linkage
    X, rows = _matrix(columns)
    if len(X) < 2:
        raise ValueError("hierarchical clustering needs 2+ complete rows")
    L = linkage(_scale(X) if standardize else X, method=method)
    return {"linkage": L, "labels": fcluster(L, k, criterion="maxclust"), "rows": rows}


# ---------------------------------------------------------------- data for statistical plots

def qq_points(a, dist="norm"):
    """(theoretical quantiles, ordered values, slope, intercept, r) for a normal probability plot."""
    a = _finite(a)
    if len(a) < 3:
        raise ValueError("a Q-Q plot needs at least 3 values")
    (th, ob), (slope, inter, r) = stats.probplot(a, dist=dist)
    return th, ob, float(slope), float(inter), float(r)


def ecdf(a):
    a = np.sort(_finite(a))
    if not len(a):
        raise ValueError("no values")
    return a, np.arange(1, len(a) + 1) / len(a)


def bland_altman(a, b):
    """(means, differences, bias, lower and upper 95% limits of agreement)."""
    x, y = _pair(a, b)
    if len(x) < 3:
        raise ValueError("Bland-Altman needs at least 3 paired values")
    mean, diff = (x + y) / 2, x - y
    bias, sd = float(diff.mean()), float(diff.std(ddof=1))
    return mean, diff, bias, bias - 1.96 * sd, bias + 1.96 * sd
