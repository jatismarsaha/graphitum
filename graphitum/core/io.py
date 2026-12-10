"""Import and export: CSV, TSV, TXT/DAT, Excel and JSON, through pandas.

Leading text-only rows become Long Name / Units / Comments, the way instrument
software and spreadsheets usually write them.
"""
import csv
import os

import numpy as np
import pandas as pd

from .model import Workbook, is_num

DELIMITERS = {"auto": "auto", "comma": ",", "tab": "\t", "semicolon": ";", "space / whitespace": None, "pipe": "|"}
IMPORT_FILTER = ("Data (*.csv *.tsv *.txt *.dat *.xlsx *.xls *.json *.mat *.nc *.cdf *.h5 *.hdf5 *.jdx *.dx "
                 "*.opj);;All files (*)")  # .opju: not decoded yet, refused with a message
EXPORT_FILTER = "CSV (*.csv);;Tab separated (*.tsv);;Text (*.txt);;Excel (*.xlsx);;JSON (*.json)"


def _sniff(lines):
    try:
        return csv.Sniffer().sniff("\n".join(lines), delimiters=",\t;|").delimiter
    except csv.Error:
        return None  # whitespace-aligned instrument output


def _split(line, delim):
    return next(csv.reader([line], delimiter=delim, skipinitialspace=True)) if delim else line.split()


def _header_count(rows, limit=3):
    n = 0
    for r in rows[:limit]:
        cells = [v for v in r if str(v).strip() not in ("", "nan", "None")]
        if cells and not any(is_num(v) for v in cells):
            n += 1
        else:
            break
    return n


def _fill(wb, df, headers):
    ws = wb.sheet
    ws.columns = []
    for j in range(df.shape[1]):
        c = ws.add_column("X" if j == 0 else "Y")
        s = df.iloc[:, j]
        num = pd.to_numeric(s, errors="coerce")
        c.data = num.to_numpy(dtype=float, na_value=np.nan, copy=True)  # pandas 3 returns a read-only view
        if not pd.api.types.is_numeric_dtype(s):  # object or pandas' string dtype
            txt = s.astype(str).str.strip()
            mask = (num.isna() & s.notna() & (txt != "") & (txt != "nan")).to_numpy()
            c.text = {int(i): txt.iloc[i] for i in np.flatnonzero(mask)}
        for field, h in zip(("long_name", "units", "comments"), headers):
            if j < len(h) and str(h[j]).strip() not in ("", "nan", "None"):
                setattr(c, field, str(h[j]).strip())
    # trailing all-empty rows (ragged files) are dropped
    n = ws.nrows()
    while n and all((n - 1 >= len(c) or np.isnan(c.data[n - 1])) and (n - 1) not in c.text for c in ws.columns):
        n -= 1
    for c in ws.columns:
        c.data = c.data[:n]
    return wb


def import_file(path, name=None, delimiter="auto", skip=0, header_rows="auto"):
    """Read a data file into a new Workbook. header_rows: 'auto' or 0-3."""
    name = name or os.path.splitext(os.path.basename(path))[0] or "Data"
    ext = os.path.splitext(path)[1].lower()
    from . import io_formats
    if ext in io_formats.EXTENSIONS:
        return io_formats.to_workbook(io_formats.read(path), name)
    if ext in (".opj", ".opju"):
        from .opju import read_origin
        books = read_origin(path)
        wb = Workbook(name, 0)
        wb.sheets = []
        for book in books:  # every Origin book becomes sheets of one workbook
            for sh in book.sheets:
                base = sh.name = sh.name if len(books) == 1 else f"{book.name}/{sh.name}"
                k = 2
                while sh.name in {s.name for s in wb.sheets}:
                    sh.name, k = f"{base} ({k})", k + 1
                wb.sheets.append(sh)
        return wb
    wb = Workbook(name, 0)
    if ext == ".json":
        df = pd.read_json(path)
        return _fill(wb, df.reset_index(drop=True), [list(map(str, df.columns))])
    if ext in (".xlsx", ".xlsm", ".xls"):
        raw = pd.read_excel(path, header=None, skiprows=skip)
        raw = raw.dropna(how="all").reset_index(drop=True)
        rows = raw.head(4).astype(object).values.tolist()
        nh = _header_count(rows) if header_rows == "auto" else int(header_rows)
        return _fill(wb, raw.iloc[nh:].reset_index(drop=True), rows[:nh])
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        head = []
        for k, line in enumerate(fh):
            if k >= skip and line.strip():
                head.append(line.rstrip("\r\n"))
            if len(head) >= 60:
                break
    if not head:
        raise ValueError("the file has no data")
    delim = _sniff(head) if delimiter == "auto" else DELIMITERS.get(delimiter, delimiter)
    rows = [_split(h, delim) for h in head]
    nh = _header_count(rows) if header_rows == "auto" else int(header_rows)
    ncol = max(len(r) for r in rows)
    # physical lines to skip: the user's count, then the header rows plus any blank lines among them
    skip_lines = seen = 0
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        for k, ln in enumerate(fh):
            if k < skip:
                continue
            if seen == nh:
                break
            skip_lines += 1
            seen += bool(ln.strip())
    # pandas infers types: numeric columns load as float directly, mixed ones as text
    df = pd.read_csv(path, sep=delim if delim else r"\s+", header=None, names=range(ncol),
                     skiprows=skip + skip_lines, skip_blank_lines=True, encoding="utf-8-sig",
                     encoding_errors="replace", skipinitialspace=bool(delim), on_bad_lines="skip",
                     engine="c")
    return _fill(wb, df, rows[:nh])


def sheet_frame(sheet):
    """A sheet as a DataFrame with 'Long Name (Units)' column titles."""
    n = sheet.nrows()
    cols = {}
    for c in sheet.columns:
        a = np.full(n, np.nan)
        a[:len(c)] = c.data
        if c.text:
            a = a.astype(object)
            for i, t in c.text.items():
                a[i] = t
        title, k = c.label(), 2
        while title in cols:
            title, k = f"{c.label()} ({k})", k + 1
        cols[title] = a
    return pd.DataFrame(cols)


def export_sheet(sheet, path):
    df = sheet_frame(sheet)
    root, ext = os.path.splitext(path)
    ext = ext.lower()
    tmp = f"{root}.tmp{ext}"  # same extension, so pandas picks the right writer
    try:
        if ext in (".xlsx", ".xlsm"):
            df.to_excel(tmp, index=False, engine="openpyxl")
        elif ext == ".json":
            df.to_json(tmp, orient="columns", indent=1)
        else:
            df.to_csv(tmp, index=False, sep="," if ext == ".csv" else "\t")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
