"""One-click project report: every graph, workbook and note, as a self-contained HTML or a PDF file."""
import base64
import datetime
import html
import io
import os

from PySide6.QtCore import QUrl
from PySide6.QtGui import QImage, QPageSize, QPdfWriter, QTextDocument

from .. import __version__, core
from .composer import LayoutView
from .graph_window import GraphView
from .windows import NoteView
from .worksheet import BookView

MAX_ROWS = 200  # shortcut: long sheets are cut to the first 200 rows; add a setting if people ask


def _png(view):
    buf = io.BytesIO()
    view.fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    return buf.getvalue()


def _table(sheet):
    df = core.sheet_frame(sheet)
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for r in df.head(MAX_ROWS).itertuples(index=False):
        cells = "".join("<td></td>" if v != v else f"<td>{html.escape(f'{v:.6g}' if isinstance(v, float) else str(v))}</td>"
                        for v in r)
        rows.append(f"<tr>{cells}</tr>")
    more = f"<p><i>First {MAX_ROWS} of {len(df)} rows.</i></p>" if len(df) > MAX_ROWS else ""
    return f"<table border='1' cellspacing='0' cellpadding='3'><tr>{head}</tr>{''.join(rows)}</table>{more}"


def build(views, title):
    """Return (html, images): html refers to images by name 'img0', 'img1', ..."""
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    parts = [f"<h1>{html.escape(title)}</h1><p>Made with Graphitum {__version__} on {stamp}.</p>"]
    images = {}
    for v in views:
        if isinstance(v, (GraphView, LayoutView)):
            name = f"img{len(images)}"
            images[name] = _png(v)
            parts.append(f"<h2>{html.escape(v.name)}</h2><img src='{name}' width='600'>")
        elif isinstance(v, BookView):
            for s in v.wb.sheets:
                if s.columns:
                    parts.append(f"<h2>{html.escape(v.name)} / {html.escape(s.name)}</h2>{_table(s)}")
        elif isinstance(v, NoteView) and v.note.text.strip():
            parts.append(f"<h2>{html.escape(v.name)}</h2><pre>{html.escape(v.note.text)}</pre>")
    return "<html><body style='font-family:sans-serif'>" + "".join(parts) + "</body></html>", images


def write(views, title, path):
    doc, images = build(views, title)
    tmp = path + ".tmp"  # atomic: write aside, then replace
    if path.lower().endswith(".pdf"):
        text = QTextDocument()
        for name, data in images.items():
            text.addResource(QTextDocument.ImageResource, QUrl(name), QImage.fromData(data))
        text.setHtml(doc)
        pdf = QPdfWriter(tmp)
        pdf.setPageSize(QPageSize(QPageSize.A4))
        pdf.setResolution(150)
        text.setPageSize(pdf.pageLayout().paintRectPixels(150).size().toSizeF())
        text.print_(pdf)
        del pdf  # closes the file
    else:
        for name, data in images.items():
            doc = doc.replace(f"src='{name}'", f"src='data:image/png;base64,{base64.b64encode(data).decode()}'")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(doc)
    os.replace(tmp, path)
