# Graphitum roadmap

Goal: a complete, free scientific graphing and analysis app for macOS, covering the full workflow that
commercial desktop packages offer. Each milestone ships only after its tests pass on real Apple Silicon
and Intel Macs in CI.

Status: ✅ done · 🔨 in progress · ⏳ planned

## Done (v0.1 – v0.3)
- ✅ Workbooks: sheets, Long Name/Units/Comments/F(x) rows, column roles, million-row grid, import/export
- ✅ 16 plot types, double-Y, stacked panels, waterfall, polar, insets, residuals panel, templates
- ✅ Properties inspector, data reader, Layout Composer, 600 dpi and vector export
- ✅ Fitting (14 models, polynomial, custom, fixed/limits, bands, AIC/BIC), peaks, baselines, smoothing, FFT
- ✅ Descriptive stats, normality, t-tests, one- and two-way ANOVA, correlation
- ✅ Project files, undo/redo, Python console, dark/light theme, macOS builds

## Milestone 6: Statistics and statistical graphs 🔨
- Nonparametric tests: Mann-Whitney, Wilcoxon signed-rank, Kruskal-Wallis, Friedman, Kolmogorov-Smirnov
- Outlier tests (Grubbs, Dixon Q), variance tests (Levene, F-test), chi-square, proportion tests
- Repeated-measures ANOVA, post-hoc comparisons (Bonferroni, Holm, Games-Howell)
- Multivariate: PCA (scores, loadings, biplot), K-means, hierarchical clustering with dendrogram
- Statistical plots: Q-Q / probability plot, CDF, scatter matrix, grouped and stacked columns,
  stacked area, ridgeline, correlation heatmap, Bland-Altman

## Milestone 7: More graph types and on-canvas editing ✅
- Ternary, polar heatmap, wind rose, radar/spider, vector/quiver, streamline, Sankey, waterfall 3D,
  3D bars, error-band line, lollipop, bubble map, broken axes, double-X
- Drag legends and text on the canvas, click a curve to select and edit it, axis breaks
- Multi-layer graphs with linked axes; merge and extract graphs

## Milestone 8: Fitting depth ✅ (50 functions so far; the library keeps growing)
- Function library to ~100 models (peak, growth, sigmoid, rational, exponential, waveform, pharmacology)
- Global fitting with shared parameters across datasets; concatenated fits
- Weighting methods, robust regression, orthogonal distance regression, implicit and surface (XYZ) fitting
- Model comparison (F-test, AIC/BIC ranking), fit with X and Y errors, fitting-function builder
- Peak Analyzer: guided baseline → find → fit → report, 25+ peak shapes

## Researcher-friendly ✅
- Start page with plain first steps; sample datasets for 10 fields
- Analyses by field: solar-cell J-V (Voc, Jsc, FF, PCE, Rs, Rsh), dose-response IC50, Michaelis-Menten,
  Arrhenius activation energy, first-order kinetics, growth doubling time, Urbach energy, TRPL lifetimes
- Stats Advisor (which test should I use?) and a plain-language sentence under every test result
- Journal figure sizes on export and a colour-blind-safe palette

## Milestone 9: Data handling and batch work ✅ (SPC import, pivot tables and image processing still open)
- Import: HDF5, NetCDF, MATLAB .mat, SPC, JCAMP-DX, instrument ASCII themes; drag-and-drop folders
- Batch processing: apply an analysis template to many files and collect results in a summary sheet
- Data masking, filtering, row statistics, pivot/stack/unstack, conditional formatting
- Graph digitiser (from images), image import and basic image processing

## Milestone 10: Professional polish ⏳
- ✅ App and window icon
- ✅ One-click project report (HTML or PDF) with every graph, workbook and note
- ✅ Plugins (Tools > Plugins) and a documented scripting API: [SCRIPTING.md](SCRIPTING.md)
- ✅ User guide with tutorials: [USER_GUIDE.md](USER_GUIDE.md)
- Signed and notarised macOS app: needs a paid Apple account, so the app stays unsigned for now
- Localisation (needs volunteer translators), accessibility review

## Milestone 11: Live analysis, accuracy evidence, project import 🔨 (1–4 ✅, 5 partly)
1. Accuracy: certified NIST StRD tests (Longley linear; Misra1a, Thurber nonlinear from both start values).
2. Sparklines row in the worksheet header, under Comments.
3. Live analysis ✅ for curve fits (⏳ smoothing and peak curves): fit curves remember how they were made and recalculate when
   their source data changes (fit results sheet updated too; no undo entry per automatic re-run).
4. Batch plotting: one graph as the template, applied to many files, one graph per file.
5. Origin project import: ✅ .opj (27 of 30 sample projects load; analysis report sheets and long
   overflow text are not recovered). ⏳ .opju: its compressed number encoding is not decoded yet.
   Our own clean-room reader, written from the file bytes. Graphs and styles are not imported.
6. Full test suite on macOS Apple Silicon and Intel in CI before merging.
