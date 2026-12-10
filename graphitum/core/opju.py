"""Read worksheet data from Origin project files (.opj).

Clean-room reader: the layout below was worked out only by looking at the
bytes of project files. Only worksheet columns are read; graphs, notes,
matrices and styles are skipped.

Layout of an uncompressed project, as far as this reader needs it:
  a text header line ending in a newline, then a run of blocks, each written as
  uint32 length, newline, payload, newline. An empty block (length 0) ends a list.
  The first list holds one header block per dataset (name at 0x58, value size
  at 0x3d, used rows at 0x21) followed by its data block. After it come the
  windows: a worksheet window starts with its name, then one layer block per
  sheet (sheet name at 210), then column records (0x10 marker, designation at
  0x11, short name at 0x12), each followed by its "Long\\r\\nUnits\\r\\nComments"
  label block.
"""

import struct

import numpy as np

from .model import Sheet, Workbook

MISSING = -1.23456789e-300  # the value Origin writes in empty numeric cells
ROLE = {0: "Y", 1: "Disregard", 2: "yErr", 3: "X", 4: "Label", 5: "Z", 6: "xErr"}
MAX_BLOCKS = 2_000_000


def read_origin(path):
    """Workbooks (with their sheets and columns) found in an Origin project."""
    with open(path, "rb") as f:
        data = f.read()
    head = data[:16]
    if head.startswith(b"CPYUA"):
        # shortcut: .opju stores its blocks with a packing scheme not decoded yet; save as .opj in Origin
        raise ValueError("This .opju project uses Origin's compressed format, which is not supported "
                         "yet. Save it from Origin as a .opj project and import that.")
    if not head.startswith(b"CPYA"):
        raise ValueError("Not an Origin project file (missing the CPYA header).")
    try:
        books = _parse(data)
    except (struct.error, IndexError, UnicodeDecodeError, ValueError) as e:
        raise ValueError(f"Could not read this Origin project; it may be damaged ({e}).") from None
    if not books:
        raise ValueError("This Origin project has no worksheets to import.")
    return books


def _blocks(data):
    """Payloads of the framed blocks, up to the unframed section that closes every project."""
    p = data.find(b"\n", 0, 256) + 1
    if p <= 0:
        raise ValueError("no header line")
    out = []
    while len(out) < MAX_BLOCKS:
        if p + 5 > len(data):
            raise ValueError("the file ends early")
        n = struct.unpack_from("<I", data, p)[0]
        if data[p + 4] != 0x0A:
            break
        if n == 0:
            out.append(b"")
            p += 5
            continue
        end = p + 5 + n
        if end >= len(data):
            raise ValueError("the file ends early")
        if data[end] != 0x0A:
            break
        out.append(data[p + 5:end])
        p = end + 1
    return out


def _cstr(b, start=0):
    end = b.find(b"\0", start)
    return b[start:end if end >= 0 else len(b)].decode("latin-1")


def _text(cell):
    """A text cell. Text longer than the cell is kept elsewhere; we keep the part that is here."""
    s = _cstr(cell)
    if "\x7f" in s:
        # shortcut: overflow text (marked by 0x7f bytes) keeps only its visible start; find where the rest lives to upgrade
        s = s.lstrip("\x00\x01\x02\x03\x7f") + "\u2026"
    return s


def _values(head, body, sheet_rows):
    """Cells of one dataset as a float array plus {row: text}."""
    size = head[0x3D]
    rows = struct.unpack_from("<I", head, 0x21)[0]
    if size == 0 or not body:
        return np.empty(0), {}
    rows = min(rows, sheet_rows, len(body) // size)
    if size >= 10 and not head[0x17] & 1:  # text-only column: plain fixed-width strings
        return np.full(rows, np.nan), {r: t for r in range(rows) if (t := _text(body[r * size:(r + 1) * size]))}
    text = {}
    if size == 8:
        vals = np.frombuffer(body, "<f8", rows).copy()
    elif size >= 10:
        vals = np.full(rows, np.nan)
        for r in range(rows):
            cell = body[r * size:(r + 1) * size]
            if cell[0] == 0:
                vals[r] = struct.unpack_from("<d", cell, 2)[0]
            elif t := _text(cell[2:]):
                text[r] = t
    else:
        return None, {}  # shortcut: other value sizes (ints, floats) are matrices or rare columns, skipped
    vals[vals == MISSING] = np.nan
    return vals, text


def _is_report(sheet):
    return any(t.startswith("cell://") for c in sheet.columns for t in c.text.values())


def _parse(data):
    bl = _blocks(data)
    if len(bl) < 4:
        raise ValueError("file is too short")
    datasets, k = [], 2
    while k < len(bl) and bl[k]:
        head, body = bl[k], bl[k + 1] if k + 1 < len(bl) else b""
        k += 3  # header, data (empty when the column is empty), closing empty block
        datasets.append((_cstr(head, 0x58), head, body) if len(head) > 0x60 else ("", b"", b""))
    books, book, sheet = [], None, None
    for i in range(k, len(bl) - 1):
        b = bl[i]
        if len(b) > 40 and b[:2] == b"\0\0" and b[2:3].isalpha() and bl[i + 1][:3] == b"\0\0\x5e":
            name = _cstr(b, 2)
            if any(n.startswith(name + "_") for n, _, _ in datasets):
                book, sheet = Workbook(name), None
                book.sheets = []
                books.append(book)
            else:
                book = None
        elif book is not None and len(b) > 215 and b[:3] == b"\0\0\x5e":
            sheet = Sheet(_cstr(b, 210) or f"Sheet{len(book.sheets) + 1}")
            book.sheets.append(sheet)
        elif sheet is not None and len(b) > 0x30 and b[0] == 0x10:
            index = struct.unpack_from("<H", b, 4)[0] - 1  # 1-based position in the dataset list
            prefix = f"{book.name}_{_cstr(b, 0x12)}"  # the name here is cut at 11 characters
            if not 0 <= index < len(datasets) or not datasets[index][0].startswith(prefix):
                continue
            short = datasets[index][0].split("@")[0][len(book.name) + 1:]
            vals, text = _values(*datasets[index][1:], struct.unpack_from("<I", b, 0x0B)[0])
            if vals is None:
                continue
            col = sheet.add_column(ROLE.get(b[0x11], "Y"))
            col.name = short
            col.data, col.text = vals, text
            label = bl[i + 1]
            if label and label[0] != 0x10:
                cut = label.find(b"@${")
                label = label[:cut] if cut >= 0 else label
                parts = _cstr(label).split("\r\n")
                col.long_name, col.units = parts[0], parts[1] if len(parts) > 1 else ""
                col.comments = "\n".join(parts[2:])
    for book in books:
        # shortcut: analysis report sheets point at Origin's result trees ("cell://..."), which we cannot resolve; skipped
        book.sheets = [s for s in book.sheets if s.columns and not _is_report(s)]
    return [b for b in books if b.sheets]
