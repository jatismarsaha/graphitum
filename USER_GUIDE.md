# Graphitum user guide

Three short tutorials, then where everything is. To install the app, see the [README](README.md).

## Tutorial 1: your first graph (2 minutes)

1. Open Graphitum. The **Start Page** lists sample datasets. Pick one, or use **File > Open Sample Data**.
2. A workbook opens with the data and a graph of it. Columns are labelled `A(X)`, `B(Y)`: X is plotted
   against each Y.
3. Click the graph. The **Properties** panel on the right changes the title, fonts, axis scales, grid and
   legend. Click a curve to change its colour, line or symbol.
4. **File > Export Graph** (Ctrl+E) saves a PNG/TIFF at 300 or 600 dpi, or SVG, PDF or EPS for journals.

Your own data: **File > Import Data** (Ctrl+I) for CSV, TXT, Excel, JSON, MATLAB, NetCDF, HDF5 or
JCAMP-DX, or paste straight from Excel into a workbook. Select the columns, then choose a plot type
from the **Plot** menu.

## Tutorial 2: fit a curve

1. Make a graph of the data you want to fit.
2. **Analysis > Fitting > Nonlinear Curve Fit** (Ctrl+Y) opens the fit dialog. Pick a function (50 built in, grouped by
   category) or type your own formula.
3. Fix parameters or set limits if you need to, then fit. The fitted curve, confidence band and a
   residuals panel are added to the graph, and the parameter table goes to a results workbook.
4. Not sure which model is better? **Analysis > Fitting > Compare Two Models** reports AIC, BIC and an F-test.

For a common analysis in your field (solar-cell J-V, IC50, Michaelis-Menten, Arrhenius, doubling time,
Urbach energy, TRPL lifetimes), use **Tools > Analyses by Field**: one click from data to result.

## Tutorial 3: statistics and a report

1. Put each group in its own column, select the columns.
2. **Tools > Stats Advisor** asks a few questions and suggests the right test, or choose one directly from
   the **Statistics** menu. Each result ends with a sentence in plain words.
3. **File > Export Report (HTML/PDF)** writes every graph, workbook and note into one file you can send to
   your supervisor or attach to a lab notebook. HTML opens in any browser; PDF is A4.
4. **File > Save Project** keeps everything (data, graphs, notes, undo-safe) in one `.graphitum` file.

## Where things are

| Menu | What is in it |
|---|---|
| File | New workbook, matrix, notes or layout page; open/save projects; import; export graph, worksheet or report; batch processing; sample data |
| Edit | Undo, redo |
| Column | Add, delete, clear columns; Set Column Values and F(x) formulas; sort; sheets |
| Plot | 28 plot types, double axes, stacked panels, waterfall, polar, statistical plots |
| Graph | Add data, insets, text, reference lines; merge and extract; templates |
| Analysis | Integrate, differentiate, normalise, interpolate, smooth, FFT; fitting; baselines and peaks |
| Statistics | Descriptive statistics, tests, ANOVA, nonparametric tests, outliers, PCA, clustering |
| Tools | Stats Advisor, Analyses by Field, Graph Digitizer, Tauc plot, Python Console, Plugins |
| Worksheet | Mask bad points (Ctrl+M), row statistics, stack and unstack columns |

## Tips

- **Mask a bad point** instead of deleting it: select the cell and press Ctrl+M. It stays in the sheet,
  is drawn as a red ×, and is left out of fits and statistics.
- **Right-click** a column header or a graph for the most common commands.
- Every change can be undone with Ctrl+Z.
- Automate repeated work with the Python Console or a plugin: see [SCRIPTING.md](SCRIPTING.md).

Something missing or wrong? [Open an issue](https://github.com/jatismarsaha/graphitum/issues/new/choose).
