# Scripting and plugins

## Python Console

**Tools > Python Console** (Ctrl+`) runs Python with your project in scope:

| Name | What it is |
|---|---|
| `books` | Open workbooks by name: `books["Book1"]` |
| `matrices` | Open matrices by name |
| `app` | The main window (see "Useful app methods" below) |
| `np`, `core`, `plotting` | numpy, Graphitum's data model, graph specs |
| `fitting`, `signal`, `peaks`, `stats`, `optics` | Graphitum's analysis functions |

```python
b = books["Book1"]
y = b.col("B").numeric()          # column B as a numpy array (masked points are NaN)
y.mean(), np.nanstd(y)
fitting.fit("Linear", b.col("A").numeric(), y)["values"]
```

## Plugins

A plugin is a `.py` file in the plugins folder: `~/Graphitum/plugins` (on Windows,
`C:\Users\<you>\Graphitum\plugins`). Open it with **Tools > Plugins > Open Plugins Folder**. Set the
environment variable `GRAPHITUM_PLUGINS` to use another folder.

The file defines `COMMANDS`, a dictionary from menu text to a function that takes `app`:

```python
import numpy as np

def sine_table(app):
    x = np.linspace(0, 2 * np.pi, 100)
    app.results_book("Sine", [("x", "X", x), ("sin(x)", "Y", np.sin(x))])

COMMANDS = {"Sine Table": sine_table}
```

Restart Graphitum and the command appears under **Tools > Plugins**. A plugin that fails to load is shown
there, greyed out, with the error. A full example, including one that edits the active workbook with undo,
is [examples/plugins/example_plugin.py](examples/plugins/example_plugin.py).

**Plugins are ordinary Python and can do anything your user account can.** Only install plugins you have
read or trust, like any other program.

### Useful app methods

| Call | Does |
|---|---|
| `app.results_book(name, [(long name, role, values), ...])` | New workbook from columns; role is `"X"`, `"Y"`, `"yErr"`... |
| `app.need(BookView)` | The active workbook window, or a friendly error if there is none (`from graphitum.ui.worksheet import BookView`) |
| `app.snapshot(view)` | Call before changing a window's data so Edit > Undo works |
| `view.model_.refresh()`, `app.book_changed(view.wb)` | Call after changing a workbook so the grid and graphs update |
| `app.say(text)` | Write a line in the Results Log |

These are the methods the example plugin uses and the test suite checks. Others may change between
versions.

Share a useful plugin by opening a pull request that adds it to `examples/plugins/`.
