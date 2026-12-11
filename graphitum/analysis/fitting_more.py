"""Global fitting with shared parameters, robust fitting, orthogonal distance regression,
model comparison and surface fitting."""
import math

import lmfit
import numpy as np
from scipy import stats

from .fitting import fit, model, param_stats


def _clean(d):
    x, y = np.asarray(d[0], float), np.asarray(d[1], float)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    e = np.asarray(d[2], float)[:n] if len(d) > 2 and d[2] is not None else None
    m = np.isfinite(x) & np.isfinite(y)
    if e is not None:
        m &= np.isfinite(e) & (e > 0)
    return x[m], y[m], (e[m] if e is not None else None)


def global_fit(name, datasets, shared, order=2, expr=None, params=None):
    """Fit one model to several datasets at once. Parameters named in `shared` take one value for
    all datasets; the rest are fitted per dataset. datasets: [(x, y) or (x, y, yerr)]."""
    f, names, guess, formula = model(name, order, expr, params)
    shared = [s for s in shared if s in names]
    data = [_clean(d) for d in datasets]
    if len(data) < 2:
        raise ValueError("global fitting needs at least two datasets")
    starts = []
    for x, y, _ in data:
        if len(x) <= len(names):
            raise ValueError(f"every dataset needs more than {len(names)} valid points")
        with np.errstate(all="ignore"):
            g0 = guess(x, y)
        starts.append(np.array(g0 if g0 is not None else np.ones(len(names)), float))
    pars = lmfit.Parameters()
    for j, nm in enumerate(names):
        if nm in shared:
            pars.add(nm, value=float(np.nanmean([s[j] for s in starts])))
        else:
            for i in range(len(data)):
                pars.add(f"{nm}_{i + 1}", value=float(starts[i][j]))

    def values(p, i):
        return [p[nm].value if nm in shared else p[f"{nm}_{i + 1}"].value for nm in names]

    def resid(p):
        out = []
        for i, (x, y, e) in enumerate(data):
            r = y - f(x, *values(p, i))
            out.append(r / e if e is not None else r)
        return np.concatenate(out)

    with np.errstate(all="ignore"):
        res = lmfit.minimize(resid, pars, max_nfev=50000)

    def err(k):
        e = res.params[k].stderr  # missing = unknown (NaN), never 0
        return math.nan if e is None else float(e)

    r2 = []
    for i, (x, y, _) in enumerate(data):
        ss = float(np.sum((y - y.mean()) ** 2))
        r2.append(1 - float(np.sum((y - f(x, *values(res.params, i))) ** 2)) / ss if ss else math.nan)
    best = res.params
    return {"name": name, "formula": formula, "params": names,
            "shared": {s: (best[s].value, err(s)) for s in shared},
            "per": [{nm: (best[f"{nm}_{i + 1}"].value, err(f"{nm}_{i + 1}")) for nm in names if nm not in shared}
                    for i in range(len(data))],
            "R2": r2, "RedChi2": float(res.redchi), "AIC": float(res.aic), "BIC": float(res.bic),
            "converged": bool(res.success), "ranges": [(float(x.min()), float(x.max())) for x, _, _ in data],
            "func": lambda xx, i: f(np.asarray(xx, float), *values(best, i))}


def fit_robust(name, x, y, order=2, loss="soft_l1", **kw):
    """A fit that down-weights outliers (soft_l1, huber or cauchy loss). Same result dict as fit()."""
    from scipy.optimize import least_squares
    first = fit(name, x, y, order=order, **kw)  # an ordinary fit gives the start and the noise scale
    f, names, _, _ = model(name, order, kw.get("expr"), kw.get("params"))
    xs, ys, _ = _clean((x, y))
    r0 = first["residuals"]
    scale = float(1.4826 * np.median(np.abs(r0 - np.median(r0)))) or 1.0
    with np.errstate(all="ignore"):
        sol = least_squares(lambda p: ys - f(xs, *p), first["values"], loss=loss, f_scale=scale, max_nfev=20000)
    p = sol.x
    resid = ys - f(xs, *p)
    dof = max(len(xs) - len(p), 1)
    try:
        cov = np.linalg.pinv(sol.jac.T @ sol.jac) * (np.sum(resid ** 2) / dof)
        errs = np.sqrt(np.abs(np.diag(cov)))
    except np.linalg.LinAlgError:
        errs = np.full(len(p), np.nan)
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    out = dict(first)
    out.update(param_stats(names, p, errs, first["fixed"], dof, bool(sol.success), str(sol.message)))
    out.update(name=f"{name} (robust, {loss})", values=[float(v) for v in p], errors=[float(v) for v in errs],
               R2=1 - float(np.sum(resid ** 2)) / ss_tot if ss_tot else math.nan, residuals=resid, x=xs,
               func=lambda xx: f(np.asarray(xx, float), *p), outliers=int(np.sum(np.abs(resid) > 3 * scale)))
    return out


def fit_odr(name, x, y, xerr=None, yerr=None, order=2, expr=None, params=None):
    """Orthogonal distance regression: takes errors in both x and y into account."""
    f, names, guess, formula = model(name, order, expr, params)
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    sx = None if xerr is None else np.asarray(xerr, float)[:n]
    sy = None if yerr is None else np.asarray(yerr, float)[:n]
    m = np.isfinite(x) & np.isfinite(y)
    for s in (sx, sy):
        if s is not None:
            m &= np.isfinite(s) & (s > 0)
    x, y = x[m], y[m]
    sx = None if sx is None else sx[m]
    sy = None if sy is None else sy[m]
    if len(x) <= len(names):
        raise ValueError(f"{name} needs more than {len(names)} valid points")
    # Orthogonal distance regression written directly (scipy.odr is deprecated): unknowns are the
    # parameters plus one x-shift per point; residuals are y-misfit/sy and x-shift/sx.
    from scipy.optimize import least_squares
    sx_ = np.ones_like(x) * (np.std(x) * 1e-3 or 1.0) if sx is None else sx
    sy_ = np.ones_like(y) * (np.std(y) * 1e-3 or 1.0) if sy is None else sy
    k = len(names)
    with np.errstate(all="ignore"):
        g0 = guess(x, y)
        beta0 = np.array(g0 if g0 is not None else np.ones(k), float)
        first = least_squares(lambda b: (y - f(x, *b)) / sy_, beta0, max_nfev=20000)  # start from ordinary fit

        def resid_fn(q):
            b, d = q[:k], q[k:]
            return np.concatenate([(y - f(x + d, *b)) / sy_, d / sx_])

        sol = least_squares(resid_fn, np.concatenate([first.x, np.zeros(len(x))]), max_nfev=20000)
    p = sol.x[:k]
    dof = max(len(x) - k, 1)
    chi2 = float(np.sum(sol.fun ** 2))
    try:
        cov = np.linalg.pinv(sol.jac.T @ sol.jac)[:k, :k] * (chi2 / dof)
        errs = np.sqrt(np.abs(np.diag(cov)))
    except np.linalg.LinAlgError:
        errs = np.full(k, np.nan)
    resid = y - f(x, *p)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {**param_stats(names, p, errs, [], dof, bool(sol.success), str(sol.message)),
            "name": f"{name} (ODR)", "formula": formula, "params": names, "fixed": [],
            "values": [float(v) for v in p], "errors": [float(v) for v in errs], "N": len(x),
            "dof": dof, "R2": 1 - float(np.sum(resid ** 2)) / ss_tot if ss_tot else math.nan,
            "AdjR2": math.nan, "RedChi2": chi2 / dof, "RSS": float(np.sum(resid ** 2)),
            "AIC": math.nan, "BIC": math.nan, "x": x, "residuals": resid,
            "func": lambda xx: f(np.asarray(xx, float), *p), "xmin": float(x.min()), "xmax": float(x.max()),
            "converged": bool(sol.success), "message": str(sol.message)}


def compare_models(r1, r2):
    """Compare two fits of the same data: AIC, BIC, Akaike weights, and an F-test when nested."""
    a = np.array([r1["AIC"], r2["AIC"]])
    w = np.exp(-(a - a.min()) / 2)
    w = w / w.sum()
    out = {"AIC": (r1["AIC"], r2["AIC"]), "BIC": (r1["BIC"], r2["BIC"]),
           "Akaike weight": (float(w[0]), float(w[1])),
           "preferred (AIC)": r1["name"] if a[0] <= a[1] else r2["name"]}
    simple, full = (r1, r2) if r1["dof"] > r2["dof"] else (r2, r1)
    if simple["dof"] != full["dof"] and full["RSS"] > 0:
        d1, d2 = simple["dof"] - full["dof"], full["dof"]
        F = ((simple["RSS"] - full["RSS"]) / d1) / (full["RSS"] / d2)
        p = float(stats.f.sf(F, d1, d2))
        out["F"], out["p"] = float(F), p
        verdict = "significantly better" if p < 0.05 else "not significantly better"
        out["F-test"] = f"{full['name']} is {verdict} than {simple['name']} (p = {p:.3g})"
    return out


SURFACES = {
    "Plane": (lambda x, y, z0, a, b: z0 + a * x + b * y, ["z0", "a", "b"]),
    "Paraboloid": (lambda x, y, z0, a, b, c, d, e: z0 + a * x + b * y + c * x ** 2 + d * y ** 2 + e * x * y,
                   ["z0", "a", "b", "c", "d", "e"]),
    "Gauss2D": (lambda x, y, z0, A, xc, yc, w1, w2:
                z0 + A * np.exp(-0.5 * (((x - xc) / w1) ** 2 + ((y - yc) / w2) ** 2)),
                ["z0", "A", "xc", "yc", "w1", "w2"]),
}


def fit_surface(name, x, y, z):
    """Fit z(x, y) to XYZ data with one of SURFACES."""
    from scipy.optimize import curve_fit
    f, names = SURFACES[name]
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    n = min(len(x), len(y), len(z))
    x, y, z = x[:n], y[:n], z[:n]
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[m], y[m], z[m]
    if len(z) <= len(names):
        raise ValueError(f"{name} needs more than {len(names)} XYZ points")
    if name == "Gauss2D":
        i = int(np.argmax(z))
        base = float(np.percentile(z, 5))
        p0 = [base, float(z[i]) - base, float(x[i]), float(y[i]), float(np.ptp(x)) / 6 or 1.0,
              float(np.ptp(y)) / 6 or 1.0]
    else:
        p0 = [float(np.mean(z))] + [0.0] * (len(names) - 1)
    with np.errstate(all="ignore"):
        p, cov = curve_fit(lambda xy, *q: f(xy[0], xy[1], *q), np.vstack([x, y]), z, p0=p0, maxfev=20000)
    resid = z - f(x, y, *p)
    ss_tot = float(np.sum((z - z.mean()) ** 2))
    return {"name": name, "params": names, "values": [float(v) for v in p],
            "errors": [float(v) for v in np.sqrt(np.abs(np.diag(cov)))], "N": len(z),
            "R2": 1 - float(np.sum(resid ** 2)) / ss_tot if ss_tot else math.nan,
            "func": lambda xx, yy: f(np.asarray(xx, float), np.asarray(yy, float), *p)}
