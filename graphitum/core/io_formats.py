"""Readers for scientific container formats, written from the public format descriptions:
MATLAB .mat (v4-v7 via scipy; v7.3 is HDF5), NetCDF (classic via scipy; NetCDF-4 is HDF5),
HDF5 (needs the optional h5py package) and JCAMP-DX spectra (IUPAC text format).

Each reader returns {"name": 1-D float array}. `to_workbook` groups arrays of equal length into
sheets, so mixed-length files still import cleanly.
"""
import os
import re

import numpy as np

from .model import Workbook

EXTENSIONS = (".mat", ".nc", ".cdf", ".h5", ".hdf5", ".he5", ".jdx", ".dx", ".jcm")


def _flatten(name, arr, out):
    a = np.asarray(arr)
    if a.dtype.kind not in "fiub" or a.size == 0:
        return
    a = a.astype(float)
    if a.ndim == 0:
        return
    if a.ndim == 1 or 1 in a.shape[:2] and a.ndim == 2:
        out[name] = a.ravel()
    elif a.ndim == 2:
        if a.shape[0] < a.shape[1]:  # columns are the longer dimension's samples
            a = a.T
        for j in range(a.shape[1]):
            out[f"{name}[{j + 1}]"] = a[:, j]


def _h5(path):
    try:
        import h5py
    except ImportError as ex:
        raise ValueError("this is an HDF5 file; install the free h5py package to open it "
                         "(pip install h5py)") from ex
    out = {}
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and obj.size <= 50_000_000:
                _flatten(name.replace("/", "."), obj[()], out)
        f.visititems(visit)
    return out


def read_mat(path):
    from scipy import io as sio
    try:
        d = sio.loadmat(path, squeeze_me=False)
    except NotImplementedError:  # MATLAB v7.3 files are HDF5
        return _h5(path)
    out = {}
    for k, v in d.items():
        if not k.startswith("__"):
            _flatten(k, v, out)
    return out


def read_netcdf(path):
    with open(path, "rb") as fh:
        head = fh.read(4)
    if head[:3] != b"CDF":  # NetCDF-4 is HDF5 inside
        return _h5(path)
    from scipy.io import netcdf_file
    out = {}
    with netcdf_file(path, "r", mmap=False) as f:
        for k, var in f.variables.items():
            _flatten(k, np.array(var.data), out)
    return out


def read_jcamp(path):
    """JCAMP-DX: XYDATA=(X++(Y..Y)) in AFFN (plain numbers) and XYPOINTS/PEAK TABLE=(XY..XY).
    Compressed ASDF encodings (SQZ/DIF/DUP characters) are not supported."""
    with open(path, encoding="latin-1") as fh:
        text = fh.read()
    labels, data_lines, mode = {}, [], None
    for raw in text.splitlines():
        line = raw.split("$$")[0].strip()
        if not line:
            continue
        m = re.match(r"##\s*([^=]+)=\s*(.*)", line)
        if m:
            key = re.sub(r"[\s\-_/]", "", m.group(1)).upper()
            labels[key] = m.group(2).strip()
            if key == "XYDATA":
                mode = "xpp"
            elif key in ("XYPOINTS", "PEAKTABLE"):
                mode = "xy"
            elif key == "END":
                break
            else:
                mode = None  # any other label ends the data block
            continue
        if mode:
            if re.search(r"[@A-Za-z%]", line.replace("E", "").replace("e", "")):
                raise ValueError("this JCAMP-DX file uses compressed (ASDF) data, which is not supported yet")
            data_lines.append(line)
    if not data_lines:
        raise ValueError("no XYDATA, XYPOINTS or PEAK TABLE block found")

    def num(key, default):
        try:
            return float(labels.get(key, default))
        except ValueError:
            return float(default)

    xf, yf = num("XFACTOR", 1), num("YFACTOR", 1)
    xs, ys = [], []
    if "XYDATA" in labels:
        first, last, npts = num("FIRSTX", np.nan), num("LASTX", np.nan), int(num("NPOINTS", 0))
        for line in data_lines:
            vals = [float(v) for v in re.split(r"[\s,;]+", line) if v]
            if len(vals) < 2:
                continue
            x0 = vals[0] * xf
            for k, y in enumerate(vals[1:]):
                xs.append(x0 if k == 0 else np.nan)
                ys.append(y * yf)
        ys = np.asarray(ys)
        if npts and np.isfinite(first) and np.isfinite(last) and len(ys) >= npts:
            ys = ys[:npts]
            x = np.linspace(first, last, npts)
        else:  # rebuild x from the line starts by even spacing
            dx = (last - first) / (npts - 1) if npts > 1 and np.isfinite(first) and np.isfinite(last) else 1.0
            x = (xs[0] if xs else 0.0) + dx * np.arange(len(ys))
    else:
        for line in data_lines:  # pairs "x, y; x, y" or "x,y x,y": numbers alternate x, y
            vals = [float(v) for v in re.split(r"[\s,;]+", line) if v]
            xs += vals[0::2]
            ys += vals[1::2]
        x, ys = np.asarray(xs) * xf, np.asarray(ys[:len(xs)]) * yf
    xname = labels.get("XUNITS", "X").title() or "X"
    yname = labels.get("YUNITS", "Y").title() or "Y"
    return {xname: np.asarray(x, float), yname: np.asarray(ys, float)}


def read(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".mat":
        return read_mat(path)
    if ext in (".nc", ".cdf"):
        return read_netcdf(path)
    if ext in (".h5", ".hdf5", ".he5"):
        return _h5(path)
    if ext in (".jdx", ".dx", ".jcm"):
        return read_jcamp(path)
    raise ValueError(f"unsupported file type {ext}")


def to_workbook(arrays, name):
    """Arrays of the same length share a sheet; the first array on each sheet is the X column."""
    if not arrays:
        raise ValueError("the file contains no numeric data")
    groups = {}
    for k, a in arrays.items():
        groups.setdefault(len(a), []).append((k, a))
    wb = Workbook(name, 0)
    wb.sheets = []
    for n, items in sorted(groups.items(), key=lambda kv: -len(kv[1]) * kv[0]):
        sheet = wb.add_sheet(f"N={n}", 0)
        for j, (k, a) in enumerate(items):
            c = sheet.add_column("X" if j == 0 else "Y")
            c.values = a
            c.long_name = k
    wb.active = 0
    return wb
