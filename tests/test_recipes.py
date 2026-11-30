import math

import numpy as np
import pytest

from graphitum.analysis import recipes as rc

R = np.random.default_rng(12)


def test_solar_cell_jv_matches_single_diode_model():
    """Ideal single-diode cell (no Rs, infinite Rsh): parameters checked against direct computation."""
    v = np.linspace(-0.1, 1.0, 600)  # Voc = n*Vt*ln(JL/J0 + 1) = 0.92 V
    jl, j0, n, vt = 22.0, 1e-9, 1.5, 0.025852
    j = jl - j0 * (np.exp(v / (n * vt)) - 1)
    out = rc.solar_cell_jv(v, j)
    voc_true = n * vt * math.log(jl / j0 + 1)
    vg = np.linspace(0, voc_true, 200000)
    pg = vg * (jl - j0 * (np.exp(vg / (n * vt)) - 1))
    assert out["Voc (V)"] == pytest.approx(voc_true, abs=2e-3)
    assert out["Jsc (mA/cm²)"] == pytest.approx(jl, rel=1e-3)
    assert out["PCE (%)"] == pytest.approx(pg.max(), rel=2e-3)
    assert out["FF (%)"] == pytest.approx(100 * pg.max() / (voc_true * jl), abs=0.3)
    flipped = rc.solar_cell_jv(v, -j)  # the other sign convention gives the same answer
    assert flipped["PCE (%)"] == pytest.approx(out["PCE (%)"])
    with pytest.raises(ValueError):
        rc.solar_cell_jv(v, -j0 * (np.exp(v / (n * vt)) - 1))  # dark curve: no photocurrent


def test_biology_chemistry_recipes():
    c = np.logspace(-9, -4, 25)
    resp = 5 + 90 / (1 + 10 ** ((-6.5 - np.log10(c)) * 1.2)) + R.normal(0, 0.5, c.size)
    d = rc.dose_response(c, resp)
    assert d["IC50/EC50"] == pytest.approx(10 ** -6.5, rel=0.05) and d["Hill slope"] == pytest.approx(1.2, abs=0.1)
    s = np.linspace(0.1, 20, 30)
    mm = rc.michaelis_menten(s, 10 * s / (2 + s) + R.normal(0, 0.05, s.size))
    assert mm["Vmax"] == pytest.approx(10, rel=0.03) and mm["Km"] == pytest.approx(2, rel=0.05)
    t = np.array([280, 300, 320, 340, 360.0])
    a = rc.arrhenius(t, 1e7 * np.exp(-0.5 / (rc.KB_EV * t)))
    assert a["Ea (eV)"] == pytest.approx(0.5, rel=1e-6) and a["Ea (kJ/mol)"] == pytest.approx(48.24, rel=1e-3)
    tt = np.linspace(0, 30, 60)
    k = rc.first_order_kinetics(tt, 2 + 8 * np.exp(-tt / 5))
    assert k["half-life"] == pytest.approx(5 * math.log(2), rel=1e-3)
    tg = np.arange(0, 24, 0.5)
    od = 1.5 / (1 + np.exp(-0.8 * (tg - 10)))  # logistic growth: max rate 0.8 early on
    dt = rc.doubling_time(tg, od)
    assert dt["doubling time"] == pytest.approx(math.log(2) / 0.8, rel=0.1)
    e = np.linspace(1.4, 1.6, 50)
    assert rc.urbach_energy(e, np.exp((e - 1.6) / 0.025), 1.45, 1.55)["Urbach energy (meV)"] == pytest.approx(25, rel=1e-6)


def test_plain_language_and_advisor():
    assert rc.interpret_p(0.003).startswith("Yes") and "p = 0.003" in rc.interpret_p(0.003)
    assert rc.interpret_p(0.2).startswith("No evidence") and "does not prove" in rc.interpret_p(0.2)
    assert rc.interpret_p(1e-9).endswith("(p < 0.001).")
    assert rc.interpret_r(-0.95).startswith("Very strong negative")
    cases = {("Compare groups", 2, False, True): "Welch two-sample t-test",
             ("Compare groups", 2, True, False): "Wilcoxon signed-rank",
             ("Compare groups", 3, False, True): "One-way ANOVA with Tukey post-hoc",
             ("Compare groups", 4, False, False): "Kruskal-Wallis",
             ("Compare groups", 3, True, True): "Repeated-measures ANOVA",
             ("Relationship between two variables", 2, False, False): "Spearman correlation"}
    for args, test in cases.items():
        assert rc.advise(*args)[0] == test, args
    for goal in rc.GOALS:
        name, path, why = rc.advise(goal)
        assert name and ">" in path and why


def test_shunt_resistance_is_honest():
    """Resolvable Rsh is accurate; an Rsh hidden by noise is reported as unresolved, not invented."""
    v = np.linspace(-0.1, 1.0, 600)
    noise = np.random.default_rng(0).normal(0, 0.01, v.size)
    for true in (300.0, 1000.0):
        j = 22 - 1e-9 * (np.exp(v / (1.5 * 0.025852)) - 1) - 1000 * v / true + noise
        assert rc.solar_cell_jv(v, j)["Rsh (Ω·cm²)"] == pytest.approx(true, rel=0.05)
    j = 22 - 1e-9 * (np.exp(v / (1.5 * 0.025852)) - 1) - v / 800 + np.random.default_rng(1).normal(0, 0.03, v.size)
    assert rc.solar_cell_jv(v, j)["Rsh (Ω·cm²)"] == math.inf
