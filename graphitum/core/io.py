"""Import and export: CSV, TSV, TXT/DAT, Excel and JSON, through pandas.

Leading text-only rows become Long Name / Units / Comments, the way instrument
software and spreadsheets usually write them.
"""
import csv
import io
import os
import re

import numpy as np
import pandas as pd

from .model import Workbook, is_num

DELIMITERS = {"auto": "auto", "comma": ",", "tab": "\t", "semicolon": ";", "space / whitespace": None, "pipe": "|"}
IMPORT_FILTER = ("Data (*.csv *.tsv *.txt *.dat *.xlsx *.xls *.json *.mat *.nc *.cdf *.h5 *.hdf5 *.jdx *.dx "
                 "*.opj);;All files (*)")  # .opju: not decoded yet, refused with a message
EXPORT_FILTER = "CSV (*.csv);;Tab separated (*.tsv);;Text (*.txt);;Excel (*.xlsx);;JSON (*.json)"


ENCODINGS = ("auto", "utf-8", "utf-8-sig", "cp1252", "latin-1", "utf-16", "shift_jis", "gbk")
_COMMENT = ("#", "%", "!", "//")
_NUMISH = re.compile(r"[-+]?\.?\d[\d.:/eE+-]*$")  # numbers, dates and times
_FULLDATE = re.compile(r"(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})([ T]\S+)?$")
_DOTNUM = re.compile(r"[-+]?\d*\.\d+([eE][-+]?\d+)?$")


def read_text(path, encoding="auto"):
    """File text. 'auto' tries UTF-8, then Windows-1252, then Latin-1 (which never fails),
    so instrument files with a degree sign or umlaut keep their characters."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if encoding != "auto":
        try:
            return raw.decode(encoding)
        except (UnicodeDecodeError, LookupError) as ex:
            raise ValueError(f"the file cannot be read as {encoding}: {ex}") from ex
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1")


def preview(path, lines=30, encoding="auto"):
    """The first lines of a text file, as the import options dialog shows them."""
    try:
        return "\n".join(read_text(path, encoding).splitlines()[:lines])
    except (OSError, ValueError) as ex:
        return f"(no preview: {ex})"


def _tokens(line):
    """Cell-like pieces of a line, or None for a comment line."""
    if line.lstrip().startswith(_COMMENT):
        return None
    return [t.strip("\"'") for t in re.split(r"[\s;,|]+", line.strip()) if t.strip("\"'")]


def _is_data(tokens):
    """A data row: at least half of its cells look like numbers, dates or times."""
    return bool(tokens) and 2 * sum(bool(_NUMISH.match(t)) or is_num(t) for t in tokens) >= len(tokens)


def _data_start(lines, first):
    """Index of the first row of the numeric block: a data row followed by more data rows,
    preferably all with the same number of cells (so a sentence with numbers in it is not data)."""
    rows = [k for k in range(first, len(lines)) if lines[k].strip()]
    toks = {k: _tokens(lines[k]) for k in rows}
    for strict in (True, False):
        for j, k in enumerate(rows):
            block = [toks[m] for m in rows[j:j + 4]]
            if all(map(_is_data, block)) and (not strict or len(block) > 1 and len({len(t) for t in block}) == 1):
                return k
    return rows[0] if rows else None


def _delimiter(lines):
    """The separator every data row uses the same number of times; None means whitespace.
    Semicolon wins over comma, so decimal-comma files split correctly."""
    for d in ("\t", ";", "|", ","):
        counts = {ln.count(d) for ln in lines}
        if len(counts) == 1 and counts != {0}:
            return d
    try:
        return csv.Sniffer().sniff("\n".join(lines), delimiters=",\t;|").delimiter
    except csv.Error:
        return None  # whitespace-aligned instrument output


def _split(line, delim):
    return next(csv.reader([line], delimiter=delim, skipinitialspace=True)) if delim else line.split()


def _header_cells(line, delim, ncol):
    if delim:
        return _split(line, delim)
    cells = re.split(r"\t|\s{2,}", line.strip())  # "Two-theta (deg)  Intensity (cps)"
    return cells if len(cells) == ncol else line.split()


def _header_count(rows, limit=3):
    n = 0
    for r in rows[:limit]:
        cells = [v for v in r if str(v).strip() not in ("", "nan", "None")]
        if cells and not any(is_num(v) for v in cells):
            n += 1
        else:
            break
    return n


def _dates(s):
    """Days since 1970-01-01 (the usual plotting date number) if every cell is a date-time."""
    v = s.dropna().astype(str).str.strip()
    v = v[v != ""]
    if v.empty or not v.map(lambda t: bool(_FULLDATE.match(t))).all():  # never guess a year or a day
        return None
    dayfirst = bool(re.match(r"\d{1,2}\.\d{1,2}\.\d{2,4}", v.iloc[0]))  # 25.01.2004
    try:
        t = pd.to_datetime(s, errors="coerce", dayfirst=dayfirst, format="mixed")
    except (ValueError, TypeError, OverflowError):
        return None
    if t[v.index].isna().any():
        return None
    return ((t - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1)).to_numpy(dtype=float, na_value=np.nan)


def _fill(wb, df, headers, decimal="."):
    ws = wb.sheet
    ws.columns = []
    for j in range(df.shape[1]):
        c = ws.add_column("X" if j == 0 else "Y")
        s = df.iloc[:, j]
        num = pd.to_numeric(s, errors="coerce")
        if decimal == "," and not pd.api.types.is_numeric_dtype(s):  # mixed columns stay text in pandas
            num = num.fillna(pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False), errors="coerce"))
        when = _dates(s) if num.isna().all() and not pd.api.types.is_numeric_dtype(s) else None
        if when is not None:
            c.data, num = when, pd.Series(when)
            c.comments = "date-time as days since 1970-01-01"
        else:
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


def import_file(path, name=None, delimiter="auto", skip=0, header_rows="auto", decimal="auto",
                encoding="auto", widths=None):
    """Read a data file into a new Workbook.

    Text files: comment and metadata lines above the numeric block are skipped, and up to three
    lines right above it become Long Name / Units / Comments. header_rows: 'auto' or 0-3 lines
    after `skip`. decimal: 'auto', '.' or ','. encoding: 'auto' or a codec name. widths: column
    widths in characters ("3,5,5" or a list) for fixed-width files without separators.
    Columns of dates or times become numbers: days since 1970-01-01, noted in Comments."""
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
    text = read_text(path, encoding)
    pieces = text.split("\n", 2000)  # the layout is worked out from the top of the file
    lines = [ln.rstrip("\r") for ln in pieces[:2000]]
    if widths:
        try:
            widths = [int(w) for w in re.split(r"[,;\s]+", str(widths).strip(" []")) if w]
        except ValueError:
            raise ValueError(f"column widths must be whole numbers such as 3,5,5 (got {widths!r})") from None
    widths = widths or None
    if header_rows == "auto":
        start = _data_start(lines, skip)
        hdr_at = []
    else:
        rows = [k for k in range(skip, len(lines)) if lines[k].strip()]
        nh = int(header_rows)
        start, hdr_at = (rows[nh] if len(rows) > nh else None), rows[:nh]
    if start is None:
        raise ValueError("the file has no data")
    data = [ln for ln in lines[start:start + 50] if ln.strip() and not ln.lstrip().startswith(_COMMENT)]
    if not data:
        raise ValueError("the file has no data, only comment lines")
    if widths:
        edges = np.cumsum([0] + widths)
        ncol, delim = len(widths), None

        def cells(ln):
            return [ln[a:b].strip() for a, b in zip(edges[:-1], edges[1:])]
    else:
        delim = _delimiter(data) if delimiter == "auto" else DELIMITERS.get(delimiter, delimiter)
        ncol = max(len(_split(ln, delim)) for ln in data)

        def cells(ln):
            return _header_cells(ln, delim, ncol)
    def used(row):  # cell count without trailing empty cells ("1,2," has 2)
        while row and not str(row[-1]).strip():
            row = row[:-1]
        return len(row)

    if header_rows == "auto":  # up to 3 text lines right above the data with one cell per column
        k, width = start - 1, max(used(cells(ln)) for ln in data)
        while k >= skip and len(hdr_at) < 3 and lines[k].strip() and not lines[k].lstrip().startswith(_COMMENT):
            row = cells(lines[k])
            if len(row) != ncol and used(row) != width or any(is_num(v) for v in row):
                break
            hdr_at.insert(0, k)
            k -= 1
    if decimal == "auto":  # dots inside dates (25.01.2004) do not count as decimal points
        sample = "\n".join(data)
        dots = any(_DOTNUM.match(t) for ln in data for t in re.split(r"[\s;|]+", ln))
        decimal = "," if delim != "," and re.search(r"\d,\d", sample) and not dots else "."
    if decimal == delim:
        raise ValueError("the decimal separator and the column delimiter are both commas")
    body = io.StringIO(text[sum(len(p) + 1 for p in pieces[:start]):])
    # pandas infers types: numeric columns load as float directly, mixed ones as text
    if widths:
        df = pd.read_fwf(body, widths=widths, header=None, names=range(ncol), decimal=decimal)
    else:
        df = pd.read_csv(body, sep=delim if delim else r"\s+", header=None, names=range(ncol),
                         skip_blank_lines=True, skipinitialspace=bool(delim), on_bad_lines="skip",
                         engine="c", decimal=decimal)
    return _fill(wb, df, [cells(lines[k]) for k in hdr_at], decimal)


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
