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


class ClickedBoardTests(unittest.TestCase):
    def clicked(self, size):
        cal = calibration()
        robot = geo.square_corners((0.5, 0.0), size, 10)  # a real board, slightly rotated
        cal['board'] = {'corners': robot.tolist(),
                        'image_corners': geo.apply_homography(np.linalg.inv(TRUE_H), robot).tolist()}
        return cal, robot

    def test_grid_follows_clicked_corners(self):
        cal, robot = self.clicked(0.18)
        planner = cart.DrawingPlanner(cal)
        lines = planner.layout.grid_strokes()
        np.testing.assert_allclose(lines[0][0], robot[0] + (robot[1] - robot[0]) / 3, atol=1e-9)
        np.testing.assert_allclose(cart.image_corners(cal), cal['board']['image_corners'])
        np.testing.assert_allclose(planner.layout.cell_centre('22'), [0.5, 0.0], atol=1e-9)

    def test_board_a_little_beyond_crosses_is_allowed_far_beyond_is_not(self):
        cal, _ = self.clicked(0.26)  # crosses span 0.22 m; corners poke ~3 cm past them
        cart.DrawingPlanner(cal).plan('drawBoard')
        cal, _ = self.clicked(0.40)
        with self.assertRaises(ValueError):
            cart.DrawingPlanner(cal).plan('drawBoard')


class LayoutTests(unittest.TestCase):
    touch = [0.45, 0.0, 0.02, 180, 0, 90]

    def test_good_touch_point_is_unchanged(self):
        centre, area, board, notes = calib.plan_layout(self.touch, .22, .15, .25, .85)
        np.testing.assert_allclose(centre, [.45, 0])
        self.assertEqual((area, board, notes), (.22, .15, []))

    def test_close_touch_point_slides_out_and_fits(self):
        centre, area, board, notes = calib.plan_layout([0.3, 0.0, .02, 180, 0, 90], .22, .15, .25, .85)
        self.assertGreater(centre[0], 0.3)
        self.assertTrue(all(.25 <= np.hypot(*p) <= .85 for p in calib.pattern(centre, area)))
        self.assertEqual(board, .15)
        self.assertTrue(notes)

    def test_hopeless_touch_point_says_where_to_put_paper(self):
        with self.assertRaisesRegex(RuntimeError, '0.45 m'):
            calib.plan_layout([0.16, 0.0, .02, 180, 0, 90], .22, .15, .25, .85)

    def test_auto_park_is_beside_board_at_same_reach_and_passes_preflight(self):
        centre = np.array([.45, 0])
        park = calib.auto_park(centre, self.touch)
        self.assertAlmostEqual(np.hypot(*park[:2]), .45)
        self.assertGreater(park[1], .2)  # left of the board, clear of the paper
        self.assertAlmostEqual(park[2], .22)
        cal = {**cart.DEFAULTS, 'park': park}
        self.assertEqual(calib.preflight(cal, calib.pattern(centre, .22)), [])

    def test_preflight_lists_every_problem(self):
        cal = {**cart.DEFAULTS, 'park': [0.13, -0.07, .12, 0, 180, 90]}
        problems = calib.preflight(cal, calib.pattern(np.array([.3, 0]), .22))
        self.assertEqual(len(problems), 4)  # park plus three crosses on the near row


class MarkTests(unittest.TestCase):
    def test_find_new_cross(self):
        before = np.full((480, 640, 3), 240, np.uint8)
        after = before.copy()
        cv2.line(after, (300, 200), (320, 200), (20, 20, 20), 3)
        cv2.line(after, (310, 190), (310, 210), (20, 20, 20), 3)
        np.testing.assert_allclose(calib.find_new_mark(before, after), [310, 200], atol=1)

    def test_find_thin_faint_cross(self):
        # A fine pen seen from far away: 1-pixel lines, only moderately darker than paper.
        before = np.full((480, 640, 3), 220, np.uint8)
        after = before.copy()
        cv2.line(after, (288, 120), (312, 120), (150, 150, 150), 1)
        cv2.line(after, (300, 108), (300, 132), (150, 150, 150), 1)
        np.testing.assert_allclose(calib.find_new_mark(before, after), [300, 120], atol=1)

    def test_dashed_cross_with_speck_is_one_mark(self):
        # A lightly drawn cross broken into dashes, plus a small speck of noise elsewhere.
        before = np.full((480, 640, 3), 230, np.uint8)
        after = before.copy()
        for x0 in (285, 299, 313):
            cv2.line(after, (x0, 200), (x0 + 4, 200), (40, 40, 40), 2)
        for y0 in (185, 199, 213):
            cv2.line(after, (300, y0), (300, y0 + 4), (40, 40, 40), 2)
        cv2.circle(after, (550, 60), 2, (40, 40, 40), -1)
        np.testing.assert_allclose(calib.find_new_mark(before, after), [300, 200], atol=2)

    def test_two_marks_rejected(self):
        before = np.full((480, 640, 3), 240, np.uint8)
        after = before.copy()
        cv2.circle(after, (100, 100), 6, (0, 0, 0), -1)
        cv2.circle(after, (400, 300), 6, (0, 0, 0), -1)
        with self.assertRaises(calib.UncertainMove):
            calib.find_new_mark(before, after)


if __name__ == '__main__':
    unittest.main()
