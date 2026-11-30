import numpy as np

from graphitum.analysis import fitting
from graphitum.analysis import fitting_more as fm

R = np.random.default_rng(8)
X = np.linspace(0, 10, 150)


def test_global_fit_shares_a_lifetime():
    d1 = 0.1 + 5 * np.exp(-X / 2.5) + R.normal(0, 0.02, X.size)
    d2 = 0.3 + 9 * np.exp(-X / 2.5) + R.normal(0, 0.02, X.size)
    g = fm.global_fit("ExpDecay1", [(X, d1), (X, d2)], shared=["t1"])
    assert abs(g["shared"]["t1"][0] - 2.5) < 0.05 and g["shared"]["t1"][1] > 0
    assert abs(g["per"][0]["A1"][0] - 5) < 0.2 and abs(g["per"][1]["A1"][0] - 9) < 0.3
    assert min(g["R2"]) > 0.99 and "t1" not in g["per"][0]


def test_robust_fit_resists_outliers():
    y = 1 + 2 * X + R.normal(0, 0.1, X.size)
    y[::15] += 30
    plain, robust = fitting.fit("Linear", X, y), fm.fit_robust("Linear", X, y)
    assert abs(robust["values"][0] - 1) < 0.2 and abs(robust["values"][1] - 2) < 0.05
    assert abs(plain["values"][0] - 1) > 1  # the ordinary fit is pulled up by the outliers
    assert robust["outliers"] >= 8


def test_odr_with_x_and_y_errors():
    xt = np.linspace(0, 10, 60)
    o = fm.fit_odr("Linear", xt + R.normal(0, 0.2, 60), 1 + 2 * xt + R.normal(0, 0.2, 60),
                   np.full(60, 0.2), np.full(60, 0.2))
    assert abs(o["values"][1] - 2) < 0.1 and o["errors"][1] > 0


def test_model_comparison_prefers_the_true_model():
    y = 1 + 2 * X + np.random.default_rng(3).normal(0, 0.3, X.size)
    c = fm.compare_models(fitting.fit("Linear", X, y), fitting.fit("Polynomial", X, y, order=4))
    assert c["preferred (AIC)"] == "Linear" and c["p"] > 0.01 and "not significantly" in c["F-test"]
    y2 = 1 + 2 * X + 0.3 * X ** 2 + np.random.default_rng(4).normal(0, 0.3, X.size)
    c2 = fm.compare_models(fitting.fit("Linear", X, y2), fitting.fit("Polynomial", X, y2, order=2))
    assert c2["p"] < 1e-6 and c2["preferred (AIC)"] == "Polynomial"


def test_surface_fit_gauss2d():
    gx, gy = np.meshgrid(np.linspace(-3, 3, 30), np.linspace(-3, 3, 30))
    z = 0.5 + 4 * np.exp(-0.5 * (((gx - 0.5) / 0.8) ** 2 + ((gy + 1) / 1.2) ** 2)) + R.normal(0, 0.01, gx.shape)
    s = fm.fit_surface("Gauss2D", gx.ravel(), gy.ravel(), z.ravel())
    assert np.allclose(s["values"][2:6], [0.5, -1, 0.8, 1.2], atol=0.02) and s["R2"] > 0.999
    p = fm.fit_surface("Plane", gx.ravel(), gy.ravel(), (1 + 2 * gx - gy).ravel())
    assert np.allclose(p["values"], [1, 2, -1], atol=1e-9)


def test_odr_removes_errors_in_x_bias():
    """With noisy x, ordinary least squares underestimates the slope; ODR does not."""
    rng = np.random.default_rng(5)
    xt = np.linspace(0, 10, 400)
    x, y = xt + rng.normal(0, 1.0, 400), 1 + 2 * xt + rng.normal(0, 0.3, 400)
    ols = fitting.fit("Linear", x, y)["values"][1]
    o = fm.fit_odr("Linear", x, y, np.full(400, 1.0), np.full(400, 0.3))
    assert ols < 1.85 and abs(o["values"][1] - 2) < 2 * o["errors"][1] + 0.01
