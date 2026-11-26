import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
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
        self.assertTrue(all(.25 <= np.hypot(*p) <= .85 for p in calib.reach_points(centre, area)))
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
        self.assertEqual(calib.preflight(cal, calib.reach_points(centre, .22)), [])

    def test_preflight_lists_every_problem(self):
        cal = {**cart.DEFAULTS, 'park': [0.13, -0.07, .12, 0, 180, 90]}
        problems = calib.preflight(cal, calib.reach_points(np.array([.3, 0]), .22))
        self.assertTrue(problems[0].startswith('park'))
        self.assertEqual(len(problems), 6)  # park plus the five line ends nearest the base


class LineTests(unittest.TestCase):
    def blank(self):
        return np.full((480, 640, 3), 230, np.uint8)

    def test_fit_slanted_line(self):
        before, after = self.blank(), self.blank()
        cv2.line(after, (100, 100), (500, 180), (40, 40, 40), 2)
        x0, y0, dx, dy = calib.fit_new_line(before, after)
        self.assertAlmostEqual(dy / dx, 80 / 400, places=2)
        self.assertAlmostEqual(y0 + (300 - x0) * dy / dx, 140, delta=1)

    def test_dashed_faint_line_crossing_old_ink(self):
        before = self.blank()
        cv2.line(before, (300, 50), (300, 430), (40, 40, 40), 2)  # an earlier line
        after = before.copy()
        for x in range(100, 520, 24):  # dashes, only moderately darker than the paper
            cv2.line(after, (x, 240), (x + 12, 240), (150, 150, 150), 1)
        a = calib.fit_new_line(before, after)
        b = np.array([300, 0, 0, 1.0])
        np.testing.assert_allclose(calib.intersect(a, b), [300, 240], atol=1)

    def test_blob_is_not_a_line(self):
        before, after = self.blank(), self.blank()
        cv2.circle(after, (320, 240), 30, (40, 40, 40), -1)
        with self.assertRaises(calib.UncertainMove):
            calib.fit_new_line(before, after)

    def test_nothing_drawn(self):
        with self.assertRaises(calib.UncertainMove):
            calib.fit_new_line(self.blank(), self.blank())


class World:
    """Fake arm and camera: whatever the pen draws appears in the camera image via TRUE_H."""

    def __init__(self, cal, skip_line=None):
        self.canvas = np.full((480, 640, 3), 235, np.uint8)
        self.paper = cal['touch'][2]
        self.inverse = np.linalg.inv(TRUE_H)
        self.last = None
        self.strokes = 0
        self.skip_line = skip_line

    def pen(self):
        world = self

        class P:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                pass

            def move(self, pose, speed):
                world.move(pose)
        return P()

    def move(self, pose):
        if self.last is not None and self.last[2] < self.paper and pose[2] < self.paper:
            self.strokes += 1
            if self.strokes != self.skip_line:
                a, b = (np.round(p * 16).astype(int) for p in geo.apply_homography(self.inverse, [self.last[:2], pose[:2]]))
                cv2.line(self.canvas, tuple(a), tuple(b), (40, 40, 40), 2, cv2.LINE_AA, 4)
        self.last = pose

    def capture(self, warp=True):
        return self.canvas.copy()


class SimulatedCalibrationTests(unittest.TestCase):
    def setup(self, skip_line=None):
        # The simulated camera sees roughly x 0.46-0.70 m, y -0.16-0.16 m.
        cal = {**cart.DEFAULTS, 'touch': [0.58, 0.0, 0.02, 180, 0, 90], 'park': [0.5, 0.3, 0.22, 180, 0, 90]}
        return cal, World(cal, skip_line)

    def calibrate(self, cal, world):
        with tempfile.TemporaryDirectory() as tmp:
            calib.run(SimpleNamespace(max_error_mm=3), cal, world, world.pen, np.array([0.58, 0.0]), 0.12, tmp)

    def test_grid_calibration_recovers_camera_mapping(self):
        cal, world = self.setup()
        self.calibrate(cal, world)
        self.assertEqual(world.strokes, 6)
        self.assertEqual(len(cal['reach_area']), 9)
        self.assertLess(cal['rms_error_mm'], 1)
        probe = [[0.56, 0.03], [0.61, -0.04]]
        pixels = geo.apply_homography(np.linalg.inv(TRUE_H), probe)
        np.testing.assert_allclose(geo.apply_homography(cal['image_to_robot'], pixels), probe, atol=1e-3)

    def test_one_missing_line_still_calibrates(self):
        cal, world = self.setup(skip_line=2)
        self.calibrate(cal, world)
        self.assertEqual(len(cal['reach_area']), 6)


if __name__ == '__main__':
    unittest.main()
