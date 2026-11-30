"""Project files: a zip with project.json (structure, metadata, graphs, notes) and
arrays.npz (compressed column and matrix data). Saves are atomic. Version-1 projects
(a single JSON file) still open."""
import io
import json
import os
import zipfile

import numpy as np

from .model import Column, Matrix, Note, Sheet, Workbook

FORMAT = "graphitum-project"
VERSION = 2


def save_project(path, books, graphs, matrices=(), notes=(), layouts=()):
    arrays = {}
    man = {"format": FORMAT, "version": VERSION, "workbooks": [], "graphs": graphs,
           "matrices": [], "notes": [{"name": n.name, "text": n.text} for n in notes],
           "layouts": list(layouts)}
    for bi, b in enumerate(books):
        bm = {"name": b.name, "active": b.active, "sheets": []}
        for si, s in enumerate(b.sheets):
            cols = []
            for ci, c in enumerate(s.columns):
                key = f"b{bi}s{si}c{ci}"
                arrays[key] = c.data
                cols.append(dict(c.meta(), key=key))
            bm["sheets"].append({"name": s.name, "columns": cols})
        man["workbooks"].append(bm)
    for mi, m in enumerate(matrices):
        key = f"m{mi}"
        arrays[key] = m.z
        man["matrices"].append(dict(m.meta(), key=key))
    text = json.dumps(man, indent=1, allow_nan=False)  # graph specs must be plain JSON
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    tmp = path + ".tmp"
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("project.json", text)
            z.writestr("arrays.npz", buf.getvalue())
        os.replace(tmp, path)  # never leave a half-written project behind
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def load_project(path):
    """Returns {"books", "graphs", "matrices", "notes", "layouts"}."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            man = json.loads(z.read("project.json"))
            arrays = np.load(io.BytesIO(z.read("arrays.npz")), allow_pickle=False)
            arrays = {k: arrays[k] for k in arrays.files}
    else:
        with open(path, encoding="utf-8") as fh:
            man = json.load(fh)
        arrays = None
    if man.get("format") not in (FORMAT, "plotwise-project"):  # the app's earlier name
        raise ValueError(f"{os.path.basename(path)} is not a Graphitum project")
    books = []
    for bm in man["workbooks"]:
        wb = Workbook(bm["name"], 0)
        if arrays is None:  # version 1: one sheet, values inline
            wb.columns = [Column(**c) for c in bm["columns"]]
        else:
            wb.sheets = []
            for sm in bm["sheets"]:
                s = Sheet(sm["name"])
                s.columns = [Column.from_meta(m, arrays[m["key"]]) for m in sm["columns"]]
                wb.sheets.append(s)
            wb.active = min(bm.get("active", 0), len(wb.sheets) - 1)
        books.append(wb)
    mats = [Matrix(m["name"], arrays[m["key"]], m["xmin"], m["xmax"], m["ymin"], m["ymax"],
                   m.get("long_name", ""), m.get("units", "")) for m in man.get("matrices", [])] if arrays else []
    notes = [Note(n["name"], n.get("text", "")) for n in man.get("notes", [])]
    return {"books": books, "graphs": man.get("graphs", []), "matrices": mats, "notes": notes,
            "layouts": man.get("layouts", [])}
