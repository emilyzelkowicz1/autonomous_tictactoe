import importlib.util
from pathlib import Path
import sys
import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    raise unittest.SkipTest('Install manual/requirements-camera.txt to run Cartesian tests')

MANUAL = Path(__file__).resolve().parents[1] / 'manual'
sys.path.insert(0, str(MANUAL))
import board_geometry as geo  # noqa: E402
import cartesian_arm as cart  # noqa: E402
import robot_camera_calibration as calib  # noqa: E402

spec = importlib.util.spec_from_file_location('game', MANUAL / 'tic_tac_toe.py')
game = importlib.util.module_from_spec(spec)
spec.loader.exec_module(game)

# A plausible camera: 1 pixel = 0.5 mm with some perspective, robot x pointing "up" the image.
TRUE_H = np.array([[0, -0.0005, 0.70], [-0.0005, 0, 0.16], [0, 0.00002, 1]])


def calibration():
    targets = [(0.5 + dx, dy) for dx in (.11, 0, -.11) for dy in (.11, 0, -.11)]
    return {**cart.DEFAULTS, 'image_to_robot': TRUE_H.tolist(), 'resolution': [640, 480],
            'touch': [0.5, 0.0, 0.02, 180, 0, 90], 'park': [0.3, 0.3, 0.3, 180, 0, 90],
            'reach_area': targets, 'board': {'centre': [0.5, 0.0], 'size': 0.15, 'yaw': 0}}


class Pen:
    def __init__(self, log):
        self.log = log

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def move(self, pose, speed):
        self.log.append(pose)


class Tools:
    def __init__(self):
        self.calls = []

    def validate(self):
        self.calls.append('validate')

    def run(self, name):
        self.calls.append(name)


class GeometryTests(unittest.TestCase):
    def test_homography_round_trip(self):
        pixels = np.array([[50, 40], [600, 30], [620, 450], [30, 470], [300, 250]], float)
        robot = geo.apply_homography(TRUE_H, pixels)
        fitted = geo.fit_homography(pixels, robot)
        np.testing.assert_allclose(geo.apply_homography(fitted, [[123, 321]]),
                                   geo.apply_homography(TRUE_H, [[123, 321]]), atol=1e-9)

    def test_collinear_points_rejected(self):
        with self.assertRaises(ValueError):
            geo.fit_homography([[0, 0], [1, 1], [2, 2], [3, 3]], [[0, 0], [1, 1], [2, 2], [3, 3]])

    def test_cells_and_strokes(self):
        layout = geo.BoardLayout(geo.square_corners((0.5, 0.0), 0.15))
        np.testing.assert_allclose(layout.cell_centre('22'), [0.5, 0.0], atol=1e-12)
        # Row 1 is farthest from the base (+x), column 1 on the +y side.
        np.testing.assert_allclose(layout.cell_centre('11'), [0.55, 0.05], atol=1e-12)
        self.assertEqual(len(layout.grid_strokes()), 4)
        for p in (p for s in layout.x_strokes('33') for p in s):
            self.assertTrue(0.425 < p[0] < 0.475 and -0.075 < p[1] < -0.025)


class PlannerTests(unittest.TestCase):
    def test_x_plan_lifts_draws_and_parks(self):
        cal = calibration()
        plan = cart.DrawingPlanner(cal).plan('drawx22')
        zs = [pose[2] for pose, _ in plan]
        self.assertAlmostEqual(min(zs), 0.02 - cal['press'])
        self.assertEqual(plan[-1][0], cal['park'])
        self.assertEqual(sum(1 for z in zs if z < 0.02), 4)  # two strokes, two points each

    def test_board_outside_calibrated_area_rejected(self):
        cal = calibration()
        cal['board']['centre'] = [0.6, 0.0]
        with self.assertRaises(ValueError):
            cart.DrawingPlanner(cal).plan('drawBoard')

    def test_image_corners_match_robot_board(self):
        cal = calibration()
        corners = cart.image_corners(cal)
        np.testing.assert_allclose(geo.apply_homography(TRUE_H, corners), cart.board_corners(cal), atol=1e-9)

    def test_game_uses_computed_moves_and_saved_tools(self):
        log, tools = [], Tools()
        arm = cart.CartesianArm(calibration(), tools, lambda: Pen(log))
        answers = iter(['yes', 'yes', 'done', 'yes', 'no'])
        game.play(arm, lambda _: next(answers), lambda _: None)
        self.assertEqual(tools.calls, ['validate', 'getMarker', 'markerDown', 'eraserUp', 'eraseBoard', 'eraserDown'])
        drawn = [p[:2] for p in log if p[2] < 0.02]
        self.assertTrue(any(np.allclose(p, [0.5 + 0.025 * 0.6, 0.025 * 0.6]) for p in drawn))  # X in 22


class MarkTests(unittest.TestCase):
    def test_find_new_cross(self):
        before = np.full((480, 640, 3), 240, np.uint8)
        after = before.copy()
        cv2.line(after, (300, 200), (320, 200), (20, 20, 20), 3)
        cv2.line(after, (310, 190), (310, 210), (20, 20, 20), 3)
        np.testing.assert_allclose(calib.find_new_mark(before, after), [310, 200], atol=1)

    def test_two_marks_rejected(self):
        before = np.full((480, 640, 3), 240, np.uint8)
        after = before.copy()
        cv2.circle(after, (100, 100), 6, (0, 0, 0), -1)
        cv2.circle(after, (400, 300), 6, (0, 0, 0), -1)
        with self.assertRaises(calib.UncertainMove):
            calib.find_new_mark(before, after)


if __name__ == '__main__':
    unittest.main()
