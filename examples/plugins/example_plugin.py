"""Example Graphitum plugin. Copy this file into your plugins folder (Tools > Plugins > Open Plugins Folder)
and restart Graphitum. Each entry in COMMANDS becomes an item in Tools > Plugins."""
import numpy as np


def sine_table(app):
    """Make a new workbook with x and sin(x)."""
    x = np.linspace(0, 2 * np.pi, 100)
    app.results_book("Sine", [("x", "X", x), ("sin(x)", "Y", np.sin(x))])
    app.say("Made a sine table.")


def log10_column(app):
    """Add log10 of the selected column to the active workbook (undo works)."""
    from graphitum.ui.worksheet import BookView
    view = app.need(BookView)  # shows "Open or activate a workbook first." if there is none
    src = view.wb.columns[(view.selected_columns() or [1])[0]]
    app.snapshot(view)  # lets Edit > Undo reverse this
    col = view.wb.add_column("Y")
    col.long_name = f"log10({src.label()})"
    with np.errstate(all="ignore"):
        col.values = np.log10(src.numeric()).tolist()
    view.model_.refresh()
    app.book_changed(view.wb)


COMMANDS = {"Example: Sine Table": sine_table, "Example: log10 of Selected Column": log10_column}
