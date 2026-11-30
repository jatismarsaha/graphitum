"""Graph digitiser maths: map image pixels to data values from two reference points per axis.
Linear and logarithmic axes; images may be slightly rotated because each axis is calibrated
along its own direction."""
import math

import numpy as np


class Axis:
    def __init__(self, p1, v1, p2, v2, log=False):
        """p1, p2: pixel (x, y) of two marks on this axis; v1, v2: their data values."""
        self.p1, self.p2 = np.asarray(p1, float), np.asarray(p2, float)
        if np.allclose(self.p1, self.p2):
            raise ValueError("the two reference points are at the same place")
        if v1 == v2:
            raise ValueError("the two reference values must differ")
        if log and (v1 <= 0 or v2 <= 0):
            raise ValueError("a logarithmic axis needs positive reference values")
        self.log = log
        self.v1, self.v2 = (math.log10(v1), math.log10(v2)) if log else (float(v1), float(v2))
        self.d = self.p2 - self.p1

    def fraction(self, pixels):
        """Position of each pixel along this axis: 0 at p1, 1 at p2 (projection, so rotation is fine)."""
        pts = np.atleast_2d(np.asarray(pixels, float))
        return (pts - self.p1) @ self.d / (self.d @ self.d)

    def value(self, pixels, other=None):
        t = self.fraction(pixels) if other is None else self._oblique(pixels, other)
        v = self.v1 + t * (self.v2 - self.v1)
        return 10 ** v if self.log else v

    def _oblique(self, pixels, other):
        """Coordinate along this axis measured parallel to the other axis (exact for skewed axes)."""
        pts = np.atleast_2d(np.asarray(pixels, float))
        a, b = self.d, other.d
        m = np.array([[a[0], b[0]], [a[1], b[1]]])
        if abs(np.linalg.det(m)) < 1e-9:
            raise ValueError("the X and Y reference points are parallel; pick them on different axes")
        sol = np.linalg.solve(m, (pts - self.p1).T)
        return sol[0]


def to_data(pixels, xaxis, yaxis):
    """Pixels (N x 2) -> (x values, y values)."""
    return xaxis.value(pixels, yaxis), yaxis.value(pixels, xaxis)
