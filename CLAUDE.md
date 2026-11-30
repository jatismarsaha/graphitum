# Working on Graphitum

Read `ARCHITECTURE.md` first. These rules keep every session consistent.

## Boundaries
- `core/` imports no Qt and no Matplotlib. `analysis/` imports no Qt. `plotting/` imports no Qt.
  Only `ui/` touches Qt.
- Never copy code, names, icons, wording or file formats from commercial software. Features
  are re-implemented from public documentation and first principles.

## Conventions
- Python 3.10+, PySide6, numpy, scipy, pandas, lmfit, statsmodels, matplotlib. Add a new
  dependency only when it replaces a lot of code.
- Analysis functions take and return numpy arrays and plain dicts. They raise `ValueError`
  with a message a scientist understands.
- Every UI action that changes data calls `MainWindow.snapshot(view)` first, so undo works.
- Menu actions go through `MainWindow.guard`. Raise `UserError` for problems the user can fix.
- Graph specs stay JSON-serialisable: no numpy types, NaN or inf in them.
- Saves are atomic: write to a temporary file, then `os.replace`.

## Tests
- `QT_QPA_PLATFORM=offscreen python -m pytest -q` must pass before every commit.
- New analysis code needs a test that recovers known parameters from synthetic data.
- New UI flows get a smoke test in `tests/test_gui.py` or `tests/test_stress.py`. Monkeypatch
  `QMessageBox` so tests never block on a dialog.
- `GRAPHITUM_STRESS_ROUNDS` sets the length of the soak loop (default 30).

## Release
- Pushing a tag `vX.Y.Z` makes CI build `Graphitum-apple-silicon.dmg` and
  `Graphitum-intel.dmg` and attach them to a GitHub release.
