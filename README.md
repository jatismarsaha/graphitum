# Plotwise

Free, open-source scientific graphing and data analysis, made for the Mac.

Many labs depend on expensive, Windows-only plotting software. Plotwise gives Mac users the same
everyday workflow for free: put data in a workbook, plot it, fit it, analyse it, and export a figure
ready for a paper.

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

## Install on a Mac

1. Download `Plotwise-apple-silicon.dmg` (M1-M4) or `Plotwise-intel.dmg` from the [Releases](../../releases) page.
2. Open it and drag **Plotwise** into **Applications**.
3. The app is not yet signed by Apple. The first time, **right-click it and choose Open**, then click Open
   again. Or run `xattr -cr /Applications/Plotwise.app` in Terminal.

To build it yourself on a Mac, run `./build_macos.sh`.

## Run from source (macOS, Windows, Linux)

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
