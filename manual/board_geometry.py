"""Board geometry shared by the camera and Cartesian drawing. Needs only NumPy.

Board units: u runs from column 1 (0) to column 3 (1); v runs from row 1 (0)
to row 3 (1). Corners are always ordered top-left, top-right, bottom-right,
bottom-left in those units.
"""
import math

import numpy as np

CELLS = tuple(f"{r}{c}" for r in range(1, 4) for c in range(1, 4))
UNIT = np.float64([[0, 0], [1, 0], [1, 1], [0, 1]])


def _normalizer(points):
    centre = points.mean(axis=0)
    spread = np.sqrt(((points - centre) ** 2).sum(axis=1)).mean()
    if spread < 1e-12:
        raise ValueError("Points are coincident")
    s = math.sqrt(2) / spread
    return np.array([[s, 0, -s * centre[0]], [0, s, -s * centre[1]], [0, 0, 1]])


def apply_homography(h, points):
    p = np.asarray(points, float).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ np.asarray(h, float).T
    if np.any(np.abs(q[:, 2]) < 1e-12):
        raise ValueError("Point maps to infinity")
    return q[:, :2] / q[:, 2:]


def fit_homography(src, dst):
    """Least-squares plane-to-plane mapping (normalised DLT) from src to dst."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if src.ndim != 2 or src.shape != dst.shape or src.shape[1] != 2 or len(src) < 4:
        raise ValueError("Need at least four matching 2-D points")
    ts, td = _normalizer(src), _normalizer(dst)
    a, b = apply_homography(ts, src), apply_homography(td, dst)
    rows = []
    for (x, y), (u, v) in zip(a, b):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, s, vt = np.linalg.svd(np.asarray(rows))
    if s[-2] < 1e-9 * s[0]:
        raise ValueError("Degenerate point layout (points are collinear)")
    h = np.linalg.inv(td) @ vt[-1].reshape(3, 3) @ ts
    if abs(h[2, 2]) < 1e-12:
        raise ValueError("Degenerate point layout")
    return h / h[2, 2]


def square_corners(centre, size, yaw_deg=0.0):
    """Corners of a square board in robot XY.

    With yaw 0, row 1 is the side farthest from the robot base (+x) and
    column 1 is on the left looking out from the base (+y).
    """
    cx, cy = centre
    half = size / 2
    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    local = [(half, half), (half, -half), (-half, -half), (-half, half)]
    return np.array([(cx + c * x - s * y, cy + s * x + c * y) for x, y in local])


def _cross(o, a, b):
    """z of (a - o) x (b - o)."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def convex_hull(points):
    pts = sorted(map(tuple, np.asarray(points, float)))
    if len(pts) < 3:
        return np.array(pts)

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and _cross(out[-2], out[-1], p) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]
    return np.array(half(pts) + half(reversed(pts)))


def inside_convex(point, hull, margin=1e-9):
    """True if point is inside the hull or within `margin` (same units) outside it."""
    n = len(hull)
    if n < 3:
        return False
    for i in range(n):
        a, b = hull[i], hull[(i + 1) % n]
        if _cross(a, b, point) / math.hypot(b[0] - a[0], b[1] - a[1]) < -margin:
            return False
    return True


class BoardLayout:
    """Maps board units onto a plane, such as robot XY in metres or image pixels."""

    def __init__(self, corners):
        self.corners = np.asarray(corners, float)
        if self.corners.shape != (4, 2):
            raise ValueError("Board needs four corners")
        self.h = fit_homography(UNIT, self.corners)

    def point(self, u, v):
        return apply_homography(self.h, [(u, v)])[0]

    @staticmethod
    def _cell(cell):
        if cell not in CELLS:
            raise ValueError(f"Unknown cell {cell!r}")
        return int(cell[0]) - 1, int(cell[1]) - 1

    def cell_centre(self, cell):
        r, c = self._cell(cell)
        return self.point((c + .5) / 3, (r + .5) / 3)

    def grid_strokes(self):
        thirds = (1 / 3, 2 / 3)
        return ([[self.point(t, 0), self.point(t, 1)] for t in thirds] +
                [[self.point(0, t), self.point(1, t)] for t in thirds])

    def x_strokes(self, cell, size=.6):
        """Two diagonals filling `size` of the cell, centred in it."""
        r, c = self._cell(cell)
        cu, cv, d = (c + .5) / 3, (r + .5) / 3, size / 6
        return [[self.point(cu - d, cv - d), self.point(cu + d, cv + d)],
                [self.point(cu + d, cv - d), self.point(cu - d, cv + d)]]
