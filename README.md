# Plotwise

Free, open-source data plotting and curve fitting for scientists, made for the Mac.

Many labs depend on expensive Windows-only plotting software. Plotwise gives Mac
users the same everyday workflow for free: type or paste data into a workbook,
plot it, fit it, and export a figure ready for a paper.

## Features (v0.1)

- **Workbooks** with column roles (X, Y, Z, yErr, xErr, Label) and Long Name,
  Units and Comments rows. Paste straight from Excel, or import CSV, TXT, DAT
  and XLSX files (header rows are read as names and units).
- **Set Column Values** with formulas: `A*2`, `col(B)^2`, `sin(i/10)`,
  `(B-mean(B))/std(B)`.
- **Graphs**: line, scatter, line + symbol, column, and double-Y. Each Y column
  uses the nearest X column to its left and the yErr column to its right.
  Graphs update when the data changes. Double-click a graph to set axis titles,
  ranges and log scales.
- **Curve fitting**: Linear, Polynomial, Gauss, Lorentz, ExpDecay1, ExpDecay2,
  Boltzmann and Power, weighted by error bars when present. Parameters with
  standard errors, R², adjusted R² and reduced χ² go to the Results Log and to a
  new workbook.
- **Statistics on Columns**: N, mean, SD, SE, min, max, sum.
- **Export** to PNG, SVG, PDF or TIFF at 300 dpi.
- **Projects** saved as one `.plotwise` file (plain JSON).

## Install on a Mac

1. Download `Plotwise-apple-silicon.dmg` (M1-M4 Macs) or `Plotwise-intel.dmg`
   from the [Releases](../../releases) page.
2. Open the disk image and drag **Plotwise** into **Applications**.
3. The app is not yet signed by Apple, so the first time, **right-click it and
   choose Open**, then click Open again. (Or run
   `xattr -cr /Applications/Plotwise.app` in Terminal.)

## Run from source (any OS)

```bash
pip install .
python -m plotwise          # or: plotwise
```

Run the tests with `pip install ".[test]" && pytest`.

## Roadmap

Multi-panel layers, graph templates, peak finding, baseline subtraction,
integration and differentiation, 3D and contour plots, batch processing, and a
scripting console. Contributions are welcome.

## Licence

MIT. Plotwise is an independent project, written from scratch. It is not
affiliated with or endorsed by any commercial software vendor.
