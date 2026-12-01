# Graphitum

[![Build and test](https://github.com/jatismarsaha/graphitum/actions/workflows/build.yml/badge.svg)](https://github.com/jatismarsaha/graphitum/actions/workflows/build.yml)
[![MIT licence](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![Contributions welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg)](CONTRIBUTING.md)

**Website:** https://jatismarsaha.github.io/graphitum/

Free, open-source scientific graphing and data analysis, made for the Mac.

Many labs depend on expensive, Windows-only plotting software. Graphitum gives Mac users the same
everyday workflow for free: put data in a workbook, plot it, fit it, analyse it, and export a figure
ready for a paper.

![Graphitum: Gauss fit with confidence and prediction bands and a residuals panel](docs/screenshots/fit.png)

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

**Graphs**: 28 plot types
- Line, scatter, line + symbol, column, grouped and stacked columns, bar, area, stacked area, error band,
  lollipop, histogram, box, violin, ridgeline, pie, bubble and colour-map scatter.
- Contour, heatmap, vector, radar, wind rose and ternary plots; 3D scatter, surface, bars and waterfall.
- Statistical plots: Q-Q, empirical CDF, scatter matrix, correlation heatmap and Bland-Altman.
- Layouts: double-Y and double-X axes, stacked panels, waterfall lines, polar plots, insets, axis breaks and a
  residuals panel. Merge graphs onto one page or extract plots into separate graphs.
- **Properties inspector**: title, font, tick direction, minor ticks, grid, legend, colour maps, a
  colour-blind-safe palette, axis scales (linear, log10, ln, reciprocal) and journal export sizes.
  Click a curve to edit it; drag legends and labels on the graph.
- Data reader, pan and zoom, text labels (LaTeX in `$...$`), reference lines and reusable templates.
- **Layout Composer**: several graphs on one page labelled (a), (b), (c).
- Export to PNG or TIFF at 300 or 600 dpi, or to SVG, PDF or EPS.

**Analysis**
- **Curve fitting** with 50 functions in 11 categories (peaks, exponentials, sigmoids, power and saturation,
  waveforms, physics and materials...), polynomials and your own formula. Fixed parameters, limits, weights,
  fit ranges, confidence and prediction bands, residuals, AIC and BIC.
- **Advanced fitting**: global fits with shared parameters, robust fits that ignore outliers, orthogonal
  distance regression (errors in x and y), model comparison (AIC, BIC, F-test) and surface fits.
- **Peaks**: a guided Peak Analyzer (baseline, then find, then fit, then report) with Gauss, Lorentz and Voigt
  peaks; baselines by asymmetric least squares, polynomial or anchor points.
- **Signal**: smoothing, derivative, integral, normalisation, interpolation, FFT and power spectrum.
- **Statistics**: descriptive statistics, normality, t-tests, one-, two-way and repeated-measures ANOVA with
  post-hoc tests, nonparametric tests, outlier tests, chi-square, PCA and clustering. A **Stats Advisor**
  picks the right test, and every result comes with a plain-language sentence.
- **Analyses by field**: solar-cell J-V (Voc, Jsc, FF, PCE, Rs, Rsh), dose-response IC50, Michaelis-Menten,
  Arrhenius activation energy, first-order kinetics, growth doubling time, Urbach energy and TRPL lifetimes.
- **Learn fast**: a start page and 10 sample datasets from different fields.

**Project**
- One `.graphitum` file holds every workbook, graph, matrix, layout page and note. It is a zip of JSON plus
  compressed arrays, and saves are atomic.
- Undo and redo for every edit. Old steps are dropped when memory runs short.
- A Python console with your data loaded, drag-and-drop import, and light and dark themes that follow macOS.

## Install on a Mac: step by step

You do not need Python or any other software. Graphitum works on macOS 12 (Monterey) and later.

**1. Download the right file.** Go to the [Releases](../../releases/latest) page and download one of these:
- `Graphitum-apple-silicon.dmg` if your Mac has an M1, M2, M3 or M4 chip
- `Graphitum-intel.dmg` if your Mac has an Intel processor

Not sure which you have? Click the Apple menu  → **About This Mac**. The line called **Chip** or
**Processor** tells you.

**2. Install it.** Double-click the downloaded `.dmg` file. In the window that opens, drag the
**Graphitum** icon onto the **Applications** folder. Then eject the disk image (the ⏏ button in Finder's sidebar).

**3. Open it the first time.** Graphitum is free and is not yet signed with a paid Apple developer certificate,
so macOS will warn you the first time you open it. This happens only once.
- **macOS 15 Sequoia and later:** double-click Graphitum in Applications. When the warning appears, click
  **Done**. Open **System Settings → Privacy & Security**, scroll down to the message about Graphitum,
  click **Open Anyway**, and confirm with your password.
- **macOS 14 Sonoma and earlier:** right-click (or Control-click) Graphitum in Applications, choose **Open**,
  then click **Open** in the dialog.
- **Or use Terminal (any macOS version):** run `xattr -cr /Applications/Graphitum.app`, then open
  Graphitum normally.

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

**Uninstalling:** drag Graphitum from Applications to the Bin. Templates live in `~/.graphitum`.

**Build it yourself on a Mac:** clone this repository and run `./build_macos.sh`. It runs the tests and
creates `Graphitum.app` and a `.dmg`.

## Run from source (macOS, Windows, Linux)

Needs Python 3.10 or later.

```bash
pip install .
python -m graphitum
```

To run the tests: `pip install ".[test]"`, then `QT_QPA_PLATFORM=offscreen pytest`. See
[ARCHITECTURE.md](ARCHITECTURE.md) for how the code is organised.

## Guides

- [User guide and tutorials](USER_GUIDE.md)
- [Python console and plugins](SCRIPTING.md)

## Roadmap

Global fitting with shared parameters, implicit and surface fitting, more statistical plots (Q-Q, CDF,
ridgeline), batch processing, a graph digitiser, import from other open data formats (HDF5, NetCDF), and
code signing for macOS. Contributions are welcome.

## Contributing: developers and researchers welcome

Graphitum grows with the people who use it. You can help without writing code: report a bug, ask for a
feature your field needs, check results against another tool, or share a sample dataset. If you write
code, issues labelled [`good first issue`](https://github.com/jatismarsaha/graphitum/labels/good%20first%20issue)
are a good place to start, and adding a fitting function takes one entry in a table. See
[CONTRIBUTING.md](CONTRIBUTING.md) and the [ROADMAP](ROADMAP.md).

## Licence

MIT. Graphitum is an independent project, written from scratch. It is not affiliated with or endorsed by any
commercial software vendor.
