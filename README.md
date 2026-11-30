# Plotwise

Free, open-source scientific graphing and data analysis, made for the Mac.

Many labs depend on expensive, Windows-only plotting software. Plotwise gives Mac users the same
everyday workflow for free: put data in a workbook, plot it, fit it, analyse it, and export a figure
ready for a paper.

![Plotwise: Gauss fit with confidence and prediction bands and a residuals panel](docs/screenshots/fit.png)

## Screenshots

| | |
|---|---|
| ![Multiple peak fit](docs/screenshots/peaks.png) **Multiple-peak fit** with Voigt peaks: centre, height, FWHM and area of every peak | ![Workbook](docs/screenshots/workbook.png) **Workbooks** with Long Name, Units, a live F(x) formula row and column roles |
| ![Contour](docs/screenshots/contour.png) **Contour and heatmap** from a matrix or from XYZ columns | ![3D surface](docs/screenshots/surface.png) **3D surface** and 3D scatter |
| ![Statistics](docs/screenshots/stats.png) **Statistics**: box plots, ANOVA with Tukey, t-tests and more | ![Layout](docs/screenshots/layout.png) **Layout Composer**: several graphs on one page, labelled (a), (b), (c) |

The screenshots use synthetic sample data.

## What it does

**Workbooks**
- Multi-sheet workbooks with **Long Name**, **Units**, **Comments** and a live **F(x)=** formula row
  above the data.
- Column roles: X, Y, Z, Y error, X error, Label and Disregard, shown in the headers as `A(X)`, `B(Y)`, `C(yEr±)`.
- The grid only draws visible cells, so it handles millions of rows (a 1,000,000-row CSV imports in seconds).
- Paste straight from Excel. Header lines become names and units.
- Import CSV, TSV, TXT/DAT, Excel and JSON, with options for delimiter, skipped lines and header rows.
  Export to the same formats.
- Formulas: `A*2`, `col(B)^2`, `np.sin(col("A"))`, `(B-mean(B))/std(B)`.

**Graphs**: 16 plot types
- Line, scatter, line + symbol, column, bar, area, histogram, box, violin, pie, bubble and colour-map scatter.
- Contour and heatmap, from XYZ columns or a matrix. 3D scatter and 3D surface.
- Layouts: double-Y axes, stacked panels, waterfall (offset) lines, polar plots, insets and a residuals panel.
- **Properties inspector**: title, font family and size, tick direction, minor ticks, grid, legend, colour maps.
  Axis titles, ranges and scales (linear, log10, ln, reciprocal). Per-plot colour, symbol, size, line style and width.
- Data reader (click to read a point's exact values), live x/y readout, pan and zoom.
- Text labels (LaTeX in `$...$`), reference lines and reusable graph templates.
- **Layout Composer**: put several graphs on one page labelled (a), (b), (c).
- Export to PNG or TIFF at 300 or 600 dpi, or to SVG, PDF or EPS. Copy a graph to the clipboard.

**Analysis**
- **Curve fitting** with lmfit. 14 built-in models: Linear, Gauss, GaussAmp, Lorentz, Voigt, ExpDecay1/2,
  ExpGrow1, Boltzmann, Logistic, Hill, Sine, LogNormal and Power. Also polynomials and your own formula.
- For each fitted parameter you can set the start value, hold it fixed, or set limits. Fits are weighted by
  error bars and can cover only the visible x-range.
- Fit results: 95% confidence and prediction bands, a residuals panel, and a report with R², adjusted R²,
  reduced χ², AIC and BIC.
- **Peaks**: baseline removal (asymmetric least squares, polynomial or anchor points), peak finding,
  and multiple-peak fitting (Gauss, Lorentz, Voigt) with centre, height, FWHM and area.
- **Signal**: smoothing (Savitzky-Golay, adjacent average, FFT filter), derivative, integral (area under curve),
  normalisation, interpolation, FFT amplitude and power spectrum.
- **Statistics**: descriptive statistics, Shapiro-Wilk normality test, frequency counts, one-sample,
  two-sample (Welch) and paired t-tests, one-way ANOVA with Tukey, two-way ANOVA, and Pearson/Spearman
  correlation and correlation matrices.
- **Matrices**: create one from a formula `z(x, y)`, or grid XYZ data into a matrix.
- **Optics**: Tauc plot and band gap for UV-Vis spectra.

**Project**
- One `.plotwise` file holds every workbook, graph, matrix, layout page and note. It is a zip of JSON plus
  compressed arrays, and saves are atomic.
- Undo and redo for every edit. Old steps are dropped when memory runs short.
- A Python console with your data loaded, drag-and-drop import, and light and dark themes that follow macOS.

## Install on a Mac: step by step

You do not need Python or any other software. Plotwise works on macOS 12 (Monterey) and later.

**1. Download the right file.** Go to the [Releases](../../releases/latest) page and download one of these:
- `Plotwise-apple-silicon.dmg` if your Mac has an M1, M2, M3 or M4 chip
- `Plotwise-intel.dmg` if your Mac has an Intel processor

Not sure which you have? Click the Apple menu  → **About This Mac**. The line called **Chip** or
**Processor** tells you.

**2. Install it.** Double-click the downloaded `.dmg` file. In the window that opens, drag the
**Plotwise** icon onto the **Applications** folder. Then eject the disk image (the ⏏ button in Finder's sidebar).

**3. Open it the first time.** Plotwise is free and is not yet signed with a paid Apple developer certificate,
so macOS will warn you the first time you open it. This happens only once.
- **macOS 15 Sequoia and later:** double-click Plotwise in Applications. When the warning appears, click
  **Done**. Open **System Settings → Privacy & Security**, scroll down to the message about Plotwise,
  click **Open Anyway**, and confirm with your password.
- **macOS 14 Sonoma and earlier:** right-click (or Control-click) Plotwise in Applications, choose **Open**,
  then click **Open** in the dialog.
- **Or use Terminal (any macOS version):** run `xattr -cr /Applications/Plotwise.app`, then open
  Plotwise normally.

**4. Start working.**
1. Paste data from Excel into the workbook, or use **File → Import Data** (CSV, TXT, DAT, Excel or JSON).
   You can also drag a file onto the window.
2. Click a column header and use the **Column** menu to mark columns as X, Y or Y error.
3. Select the Y columns and pick a plot type from the **Plot** menu or the toolbar.
4. Fit with **Analysis → Fitting → Nonlinear Curve Fit** (⌘Y). Results appear in the Results Log and in a
   new workbook.
5. Change the graph's look in the **Properties** panel on the right, or double-click the graph.
6. Save the figure with **File → Export Graph** (⌘E): PNG or TIFF at 300 or 600 dpi, or SVG, PDF or EPS.
7. Save everything (data, graphs, fits, notes) with **File → Save Project** (⌘S).

**Updating:** download the newest `.dmg` and drag it into Applications again, choosing **Replace**.
Your projects and templates are kept.

**Uninstalling:** drag Plotwise from Applications to the Bin. Templates live in `~/.plotwise`.

**Build it yourself on a Mac:** clone this repository and run `./build_macos.sh`. It runs the tests and
creates `Plotwise.app` and a `.dmg`.

## Run from source (macOS, Windows, Linux)

Needs Python 3.10 or later.

```bash
pip install .
python -m plotwise
```

To run the tests: `pip install ".[test]"`, then `QT_QPA_PLATFORM=offscreen pytest`. See
[ARCHITECTURE.md](ARCHITECTURE.md) for how the code is organised.

## Roadmap

Global fitting with shared parameters, implicit and surface fitting, more statistical plots (Q-Q, CDF,
ridgeline), batch processing, a graph digitiser, import from other open data formats (HDF5, NetCDF), and
code signing for macOS. Contributions are welcome.

## Licence

MIT. Plotwise is an independent project, written from scratch. It is not affiliated with or endorsed by any
commercial software vendor.
