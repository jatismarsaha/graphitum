"""Generate the synthetic sample datasets shipped in graphitum/samples (run once; output is committed).
Every file is made-up data with a known answer, labelled in its header row."""
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "..", "graphitum", "samples")
R = np.random.default_rng(2026)


def save(name, header, units, cols):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(header) + "\n" + ",".join(units) + "\n")
        for row in zip(*cols):
            fh.write(",".join(f"{v:.6g}" if isinstance(v, (float, np.floating)) else str(v) for v in row) + "\n")


x = np.linspace(400, 850, 451)
save("Spectroscopy - PL spectrum.csv", ["Wavelength", "PL intensity"], ["nm", "a.u."],
     [x, 0.2 + 5 * np.exp(-2 * ((x - 620) / 40) ** 2) + 1.8 * np.exp(-2 * ((x - 700) / 30) ** 2)
      + R.normal(0, 0.05, x.size)])

t2 = np.linspace(10, 60, 2001)
save("Materials - XRD pattern.csv", ["2θ", "Intensity"], ["deg", "counts"],
     [t2, 120 + 2 * t2 + 3000 / (1 + ((t2 - 14.1) / 0.12) ** 2) + 1800 / (1 + ((t2 - 28.4) / 0.15) ** 2)
      + 900 / (1 + ((t2 - 43.2) / 0.18) ** 2) + R.normal(0, 15, t2.size)])

v = np.linspace(-0.1, 1.0, 221)
j = 22 - 1e-9 * (np.exp(v / (1.5 * 0.025852)) - 1) - v / 800
save("Solar cells - J-V curve.csv", ["Voltage", "Current density"], ["V", "mA/cm²"], [v, j + R.normal(0, 0.03, v.size)])

wl = np.linspace(500, 1000, 251)
hv = 1239.84193 / wl
a = np.sqrt(np.clip(hv - 1.55, 0, None)) / hv + 0.02 * np.exp((hv - 1.55) / 0.03) * (hv < 1.55)
save("Materials - UV-Vis absorbance.csv", ["Wavelength", "Absorbance"], ["nm", ""], [wl, a + R.normal(0, 0.002, wl.size)])

c = np.repeat(np.logspace(-9, -4, 11), 3)
save("Pharmacology - dose response.csv", ["Concentration", "Inhibition"], ["M", "%"],
     [c, 4 + 92 / (1 + 10 ** ((-6.3 - np.log10(c)) * 1.1)) + R.normal(0, 3, c.size)])

tt = np.linspace(0, 24, 49)
save("Microbiology - growth curve.csv", ["Time", "OD600"], ["h", ""],
     [tt, 0.02 + 1.4 / (1 + np.exp(-0.9 * (tt - 9))) + R.normal(0, 0.01, tt.size)])

s = np.array([0.25, 0.5, 1, 2, 4, 8, 16, 32.0])
save("Biochemistry - enzyme kinetics.csv", ["Substrate", "Rate"], ["mM", "µM/min"],
     [s, 12 * s / (2.5 + s) * (1 + R.normal(0, 0.03, s.size))])

T = np.array([290, 300, 310, 320, 330, 340.0])
save("Chemistry - Arrhenius.csv", ["Temperature", "Rate constant"], ["K", "1/s"],
     [T, 2e9 * np.exp(-0.62 / (8.617333262e-5 * T)) * (1 + R.normal(0, 0.02, T.size))])

g = [R.normal(m, 0.45, 12) for m in (14.2, 15.1, 15.9)]
save("Statistics - three groups.csv", ["Control", "Treatment A", "Treatment B"], ["%", "%", "%"], g)

tr = np.linspace(0, 200, 401)
save("Photophysics - TRPL decay.csv", ["Time", "PL counts"], ["ns", "counts"],
     [tr, np.round(20 + 6000 * np.exp(-tr / 4) + 2500 * np.exp(-tr / 38) + R.normal(0, 20, tr.size))])
print("samples written to", os.path.abspath(OUT))
