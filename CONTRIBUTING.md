# Contributing to Graphitum

Thank you for wanting to help. Graphitum aims to give every researcher, in every field and on every
budget, a complete tool for graphing, fitting and statistics. Contributions of every size are welcome:
a typo fix, a new fitting function, a sample dataset from your field, a translation or a whole feature.

## Ways to help without writing code

- **Report a bug:** open an issue with the "Bug report" template. A small data file that shows
  the problem helps a lot.
- **Ask for a feature:** use the "Feature request" template. Tell us what your field needs and how
  you do it today.
- **Check the numbers:** compare a Graphitum result (a fit, a test, a J-V parameter) with another tool
  or a textbook value. Report agreements as well as disagreements; both are useful.
- **Share a sample dataset** from your field (synthetic or public-domain data only).
- **Improve the docs** or translate the interface.

## Your first code contribution

1. Look for issues labelled
   [`good first issue`](https://github.com/jatismarsaha/graphitum/labels/good%20first%20issue).
2. Fork the repository and create a branch: `git checkout -b my-change`.
3. Set up and run the tests:

   ```bash
   pip install -e ".[test]"
   QT_QPA_PLATFORM=offscreen pytest -q
   ```

4. Make your change and add a test (see below).
5. Open a pull request. CI runs the full test suite on macOS (Apple Silicon and Intel) and Windows,
   and builds the apps.

Read [ARCHITECTURE.md](ARCHITECTURE.md) first. It takes five minutes and explains where everything lives.

## The rules that keep Graphitum trustworthy

- **Numbers must be right.** New analysis code needs a test that recovers known values from
  synthetic data, the way `tests/test_analysis.py` and `tests/test_recipes.py` do. If a quantity
  cannot be determined from the data, say so instead of printing a number.
- **Layers stay separate.** `core/`, `analysis/` and `plotting/` never import Qt, so they can be
  tested without a screen. Only `ui/` uses Qt.
- **Every edit is undoable.** UI code that changes data calls `MainWindow.snapshot(view)` first.
- **No borrowed code or branding.** Graphitum is an independent, clean-room project. Do not copy
  code, icons, names or file formats from commercial software. Implement features from public
  documentation, papers and first principles.
- Keep pull requests focused: one feature or fix per PR.

## Adding a fitting function (a great first contribution)

Add one entry to `LIB` in `graphitum/analysis/fitlib.py`: category, function, parameter names,
starting-value guesser, formula text, example parameters and an example x-range. The test
`test_library_model_recovers_its_example` then checks your function automatically.

## Code of conduct

Be kind and assume good intent. See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

By contributing, you agree that your contribution is released under the project's MIT licence.
