import numpy as np
import pytest
from scipy import stats as ss

from graphitum.analysis import multivariate as mv

R = np.random.default_rng(11)
A, B, C = R.normal(0, 1, 40), R.normal(1, 1, 40), R.normal(2, 1, 40)


def test_nonparametric():
    assert mv.mann_whitney(A, B)["p"] < 0.01 and mv.mann_whitney(A, A + 0)["p"] > 0.9
    assert mv.wilcoxon_signed(A, A + 0.5 + R.normal(0, 0.1, 40))["p"] < 1e-6
    assert mv.wilcoxon_signed(R.normal(0, 1, 40))["p"] > 0.001
    assert mv.kruskal([A, B, C])["p"] < 1e-6
    assert mv.friedman([A, A + 1, A + 2])["p"] < 1e-6
    assert mv.ks_two(A, C)["p"] < 1e-6
    with pytest.raises(ValueError):
        mv.friedman([[1, 2], [3, 4]])


def test_variance_outliers_counts():
    assert mv.levene([A, A * 3])["p"] < 0.01
    assert mv.f_test(A, A * 3)["p"] < 0.01
    g = mv.grubbs(np.r_[A, 8.0])
    assert g["outlier"] and g["value"] == 8.0
    assert not mv.grubbs(A)["outlier"]
    assert mv.dixon_q([1.0, 1.1, 1.2, 1.05, 5.0])["outlier"]
    assert not mv.dixon_q([1.0, 1.1, 1.2, 1.05, 1.15])["outlier"]
    assert mv.chi2_independence([[30, 5], [5, 30]])["p"] < 1e-6
    p = mv.proportion_test(70, 100)
    assert p["p"] < 0.001 and p["CI low"] < 0.7 < p["CI high"]


def test_anova_extras_match_references():
    r = mv.anova_rm([A, A + 0.5 + R.normal(0, 0.3, 40), A + 1 + R.normal(0, 0.3, 40)])
    assert r["p"] < 1e-10 and r["df1"] == 2
    pw = mv.pairwise([A, B, C], "bonferroni")
    assert len(pw) == 3 and all(q >= p for *_, p, q in pw)
    gh = mv.games_howell([A, B, C])
    assert gh[2][3] < 0.01 and len(gh) == 3


def test_pca_kmeans_hierarchical():
    x = R.normal(0, 1, 200)
    p = mv.pca([x, 2 * x + R.normal(0, 0.05, 200), R.normal(0, 1, 200)])
    assert p["explained"][0] > 60 and abs(p["explained"].sum() - 100) < 1e-9
    assert np.allclose(np.corrcoef(p["scores"].T)[0, 1], 0, atol=1e-9)  # components uncorrelated
    two = [np.r_[R.normal(0, 0.1, 30), R.normal(5, 0.1, 30)], np.r_[R.normal(0, 0.1, 30), R.normal(5, 0.1, 30)]]
    for labels in (mv.kmeans(two, 2)["labels"], mv.hierarchical(two, 2)["labels"]):
        assert len(set(labels[:30])) == 1 and len(set(labels[30:])) == 1 and labels[0] != labels[-1]
    with pytest.raises(ValueError):
        mv.pca([np.ones(10), x[:10]])


def test_plot_data_helpers():
    th, ob, slope, inter, r = mv.qq_points(R.normal(5, 2, 500))
    assert abs(slope - 2) < 0.2 and abs(inter - 5) < 0.2 and r > 0.99
    xs, ys = mv.ecdf([3, 1, 2])
    assert xs.tolist() == [1, 2, 3] and ys[-1] == 1
    mean, diff, bias, lo, hi = mv.bland_altman(A, A + 0.5)
    assert abs(bias + 0.5) < 1e-12 and lo < bias < hi
    assert ss.normaltest(R.normal(0, 1, 500)).pvalue > 0.001  # reference: the RNG is sane
