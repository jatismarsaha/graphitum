"""Drive the real app window through the main features and save screenshots.

Used for the README images and as the real-window check on macOS in CI:
    python tools/screenshots.py OUTPUT_DIR
Exits non-zero if any step raises. Uses synthetic sample data only."""
import os, sys
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from graphitum.ui import main_window as mw

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
app = QApplication([])
w = mw.MainWindow()
w.resize(1500, 900)
w.show()
rng = np.random.default_rng(7)
shots = []

def snap(name):
    app.processEvents()
    for v in w.views:
        if hasattr(v, "canvas"):
            v.canvas.draw()
    app.processEvents()
    w.grab().save(os.path.join(out, name))

def book(cols, names, units, prefix="Book"):
    v = w.new_book()
    v.paste("\n".join("\t".join(f"{c[i]:.6g}" for c in cols) for i in range(len(cols[0]))))
    for c, n, u in zip(v.wb.columns, names, units):
        c.long_name, c.units = n, u
    v.model_.refresh()
    return v

w.quiet = True
w.mdi.subWindowList()[0].close()
w.quiet = False

# 1. Gauss fit with confidence band and residuals
x = np.linspace(400, 800, 160)
y = 0.3 + 5 * np.exp(-2 * ((x - 620) / 40) ** 2) + rng.normal(0, 0.07, x.size)
v = book([x, y], ["Wavelength", "PL intensity"], ["nm", "a.u."])
v.selectColumn(1)
g = w.plot("scatter")
w.do_fit(g, 0, "Gauss", band=True, prediction=True, residuals=True)
w.activate(g.name); w.props.show_for(g)
snap("fit.png")

# 2. Multiple-peak fit
x = np.linspace(10, 60, 600)
y = (8 * np.exp(-((x - 25) / 0.6) ** 2) + 5 * np.exp(-((x - 31.5) / 0.8) ** 2)
     + 6.5 * np.exp(-((x - 43) / 0.7) ** 2) + 0.4 + rng.normal(0, 0.08, x.size))
v = book([x, y], ["2θ", "Intensity"], ["deg", "counts"])
v.selectColumn(1)
g = w.plot("line")
mw.ask = lambda *a, **k: {"shape": "Voigt", "prom": "", "centers": "", "plot": f"{v.name}  B"}
w.multipeak_dialog()
w.activate(g.name); w.props.show_for(g)
snap("peaks.png")

# 3. Workbook with units and a live F(x) column
t = np.arange(0, 20.0)
v = book([t, 3.2 * np.exp(-t / 6) + rng.normal(0, 0.03, t.size), np.full(t.size, 0.05)],
         ["Time", "Voltage", "Error"], ["s", "V", "V"])
v.wb.columns[2].role = "yErr"
c = v.wb.add_column("Y"); c.long_name, c.units, c.formula = "Power", "mW", "B^2 / 0.05"
v.model_.recalc(); v.model_.refresh()
w.activate(v.name); w.props.show_for(v)
snap("workbook.png")

# 4. Contour from a matrix
mw.ask = lambda *a, **k: {"rows": 120, "cols": 120, "xmin": "-3", "xmax": "3", "ymin": "-3", "ymax": "3",
                          "formula": "exp(-(x^2+y^2)) * cos(2*x) + 0.4*exp(-((x-1.5)^2+(y+1)^2))"}
mv = w.new_matrix_dialog()
w.activate(mv.name)
gc = w.plot_matrix("contour")
gc.spec["cmap"] = "turbo"; gc.render()
w.activate(gc.name); w.props.show_for(gc)
snap("contour.png")

# 5. 3D surface
w.activate(mv.name)
g3 = w.plot_matrix("3D surface")
g3.spec["cmap"] = "viridis"; g3.render()
w.activate(g3.name); w.props.show_for(g3)
snap("surface.png")

# 6. Layout page with four panels
lay = w.new_layout()
lay.page["cells"] = [n for n in lay.page["cells"] if n != g3.name][:4]
lay._settings()
w.activate(lay.name)
snap("layout.png")

# 7. Statistics: descriptive stats + ANOVA in the Results Log
groups = [rng.normal(m, 0.4, 25) for m in (5.1, 5.6, 6.3)]
v = book(groups, ["Control", "Additive 2%", "Additive 4%"], ["%", "%", "%"])
v.selectAll()
w.stats_descriptive()
w.activate(v.name); v.selectAll()
w.stats_anova()
v.selectAll()
gb = w.plot("box")
w.activate(gb.name); w.props.show_for(gb)
snap("stats.png")

assert not w.history.redo, "unexpected redo state"
w.dirty = False
print("all steps passed;", len(os.listdir(out)), "screenshots in", out)
