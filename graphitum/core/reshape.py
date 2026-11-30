"""Row statistics and stack/unstack, on plain numpy arrays."""
import numpy as np


def _matrix(columns):
    n = max((len(c) for c in columns), default=0)
    out = np.full((n, len(columns)), np.nan)
    for j, c in enumerate(columns):
        c = np.asarray(c, float)
        out[:len(c), j] = c
    return out


def row_stats(columns):
    """Per-row N, mean, SD, SE, min and max across the given columns (NaN-aware)."""
    m = _matrix(columns)
    n = np.sum(np.isfinite(m), axis=1).astype(float)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(m, axis=1)
            sd = np.where(n > 1, np.nanstd(m, axis=1, ddof=1), np.nan)
            lo, hi = np.nanmin(m, axis=1), np.nanmax(m, axis=1)
        se = sd / np.sqrt(n)
    return {"N": n, "Mean": mean, "SD": sd, "SE": se, "Min": lo, "Max": hi}


def stack(columns, names):
    """Wide to long: one value column plus a group column naming the source column."""
    values, groups = [], []
    for c, name in zip(columns, names):
        c = np.asarray(c, float)
        keep = np.isfinite(c)
        values.append(c[keep])
        groups += [name] * int(keep.sum())
    return np.concatenate(values) if values else np.empty(0), groups


def unstack(values, groups):
    """Long to wide: {group: values}, groups in order of first appearance."""
    values = np.asarray(values, float)
    out = {}
    for v, g in zip(values, groups):
        if g is None or g == "" or not np.isfinite(v):
            continue
        out.setdefault(str(g), []).append(float(v))
    return {g: np.asarray(v) for g, v in out.items()}
