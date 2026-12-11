# Graphitum architecture

Graphitum is a desktop app for scientific graphing and data analysis: workbooks, graphs,
curve fitting, peak analysis and statistics. It is written in Python with Qt (PySide6) and
Matplotlib, and it is built for macOS first. It also runs on Windows and Linux.

It is an independent, clean-room project. It reuses no code, names, icons or file formats
from any commercial product.

## Layers

```
graphitum/
  core/        data model and files: no Qt, no Matplotlib
    model.py     Column, Sheet, Workbook, Matrix, Note; column roles
    formula.py   safe column formulas (F(x) row, Set Column Values)
    io.py        import/export: CSV, TSV, TXT, Excel, JSON (pandas)
    opju.py      read-only import of worksheet data from Origin .opj projects
    project.py   .graphitum project files: JSON manifest + compressed numpy arrays, atomic save
    undo.py      undo/redo stack of state snapshots
  analysis/    numerics: numpy, scipy, lmfit, statsmodels only
    fitting.py   built-in models, polynomial, custom formulas, fixed/limits, bands, AIC/BIC
    signal.py    smoothing, derivative, integral, interpolation, FFT, baselines
    peaks.py     peak finding, multi-peak fitting (Gauss, Lorentz, Voigt)
    stats.py     descriptive, normality, t-tests, ANOVA (one- and two-way), correlation
    optics.py    Tauc plot and band gap
  plotting/    graph specs and drawing: Matplotlib only, no Qt
    graph.py     graph spec (a plain dict, saved in projects), templates, plot types
    render.py    spec -> Matplotlib figure; layers, double-Y, panels, insets
    layout.py    multi-graph page composer for publication figures
  ui/          everything that imports Qt
    theme.py, main_window.py, worksheet.py, graph_window.py, inspector.py,
    nlfit_dialog.py, dialogs.py, console.py, composer.py
tests/         pytest: core and analysis headless, ui with QT_QPA_PLATFORM=offscreen
```

Dependencies point down only: `ui` uses everything; `plotting` and `analysis` use `core`;
`core` uses nothing in the project. Anything a test can check without a window belongs
below `ui`.

## Data model

- A **Workbook** holds one or more **Sheets**. A sheet is an ordered list of **Columns**.
- A **Column** has a short name (A, B, ...), a role (X, Y, Z, yErr, xErr, Label, Disregard),
  Long Name, Units, Comments, an optional **F(x)** formula, and its cells.
- Cells are stored as a float64 numpy array, plus a sparse `{row: text}` map for text cells.
  Plotting and analysis read the array directly, so millions of rows stay fast.
- A Y column uses the nearest X column to its left, and the error column directly to its
  right. These are the conventions scientists already know.

## Graphs

A graph is a JSON-serialisable dict: plots that refer to columns by `(book, sheet, column)`,
axes settings and styles. `plotting.render` redraws a figure from the spec, so a graph follows
its data live, and a saved project needs nothing besides the spec. Curves computed by analysis
(fits, baselines, peak markers) are stored inside the spec as `xdata`/`ydata`.
A fit also stores its recipe in `spec["live"]` (source columns, model, options); its curves carry
the recipe's id. When a workbook changes, `MainWindow.rerun_live` fits again and replaces those
curves and the Fit results sheet in place, with no undo entry. Batch plotting copies a graph and
its recipes onto each imported file.

## Project files

A `.graphitum` file is a zip holding `project.json` (sheets, metadata, graph specs, notes) and
`arrays.npz` (compressed column data). Saves go to a temporary file first and are then
renamed into place, so a failed save never damages the previous file. Older single-JSON
projects still open.

### Origin project import

`core/opju.py` reads worksheet data out of Origin `.opj` projects so people can bring old work
across. It is import only: Graphitum never writes these files, and its own project format is
unchanged. The reader was written from scratch by studying the bytes of sample projects (no
Origin code or third-party readers were used). Each project is a header line followed by
length-prefixed blocks: first one block pair per stored column, then one group per window
holding the sheet names, column records and label text. The reader matches column records to
their data, turns Origin's "missing" marker into NaN and keeps text cells as text.
`import_file` puts every book of a project into one workbook, naming sheets `Book/Sheet`.
Graphs, notes, matrices and analysis report sheets are skipped. Text longer than its cell is
cut short. Compressed `.opju` projects raise a plain `ValueError` that asks for a `.opj` copy.
All lengths are checked against the file size, so damaged files fail fast with `ValueError`.

## Error handling

- Menu actions run through `MainWindow.guard`. A `UserError` becomes a plain message; any
  other exception is shown, not fatal.
- One bad plot in a graph is reported on the canvas, and the other plots still draw.

## Testing

`pytest` runs headless. The stress tests cover 200k-row files, garbage input, corrupt
projects, and 100-round plot/fit/save/reopen loops. GitHub Actions runs the suite on macOS
(Apple Silicon and Intel) and builds the `.dmg` files.
