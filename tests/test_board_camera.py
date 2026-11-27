import importlib.util
from pathlib import Path
import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    raise unittest.SkipTest('Install manual/requirements-camera.txt to run vision tests')

spec = importlib.util.spec_from_file_location('camera', Path(__file__).resolve().parents[1] / 'manual/board_camera.py')
camera = importlib.util.module_from_spec(spec)
spec.loader.exec_module(camera)


class VisionTests(unittest.TestCase):
    def blank(self):
        image = np.full((600, 600, 3), 255, np.uint8)
        for n in (200, 400):
            cv2.line(image, (n, 0), (n, 599), (0, 0, 0), 4)
            cv2.line(image, (0, n), (599, n), (0, 0, 0), 4)
        return image

    def mark(self, image, i):
        row, col = divmod(i, 3)
        cv2.circle(image, (col * 200 + 100, row * 200 + 100), 45, (0, 0, 0), 7)

    def test_each_box(self):
        for i, cell in enumerate(camera.CELLS):
            before = self.blank()
            after = before.copy()
            self.mark(after, i)
            self.assertEqual(camera.detect_move(before, after, [''] * 9), cell)

    def test_reject_no_move_multiple_moves_and_occupied(self):
        before = self.blank()
        after = before.copy()
        with self.assertRaises(camera.UncertainMove):
            camera.detect_move(before, after, [''] * 9)
        self.mark(after, 0)
        with self.assertRaises(camera.UncertainMove):
            camera.detect_move(before, after, ['X'] + [''] * 8)
        self.mark(after, 8)
        with self.assertRaises(camera.UncertainMove):
            camera.detect_move(before, after, [''] * 9)

    def test_reject_hand_shadow_and_exposure(self):
        before = self.blank()
        after = before.copy()
        cv2.rectangle(after, (30, 30), (170, 170), (20, 20, 20), -1)
        with self.assertRaises(camera.UncertainMove):
            camera.detect_move(before, after, [''] * 9)
        with self.assertRaises(camera.UncertainMove):
            camera.detect_move(before, np.maximum(before.astype(int) - 50, 0).astype('uint8'), [''] * 9)

    def test_reject_shifted_existing_ink(self):
        before = self.blank()
        self.mark(before, 4)
        after = cv2.warpAffine(before, np.float32([[1, 0, 12], [0, 1, 0]]), (600, 600))
        with self.assertRaises(camera.UncertainMove):
            camera.detect_move(before, after, ['', '', '', '', 'X', '', '', '', ''])

    def test_confirmation_required_and_reference_retained(self):
        reference = self.blank()
        after = reference.copy()
        self.mark(after, 0)
        obj = camera.BoardCamera.__new__(camera.BoardCamera)
        obj.capture = lambda: after
        answers = iter(['', 'no', '', 'yes'])
        self.assertEqual(obj.human_move(reference, [''] * 9, lambda _: next(answers), lambda _: None), '11')

    def test_mild_focus_change_with_new_o(self):
        before = self.blank()
        self.mark(before, 4)
        after = before.copy()
        self.mark(after, 0)
        after = cv2.GaussianBlur(after, (9, 9), 1.8)
        board = ['', '', '', '', 'X', '', '', '', '']
        self.assertEqual(camera.detect_move(before, after, board), '11')

    def whiteboard_view(self, o_cell=None, seed=0):
        """A whiteboard grid seen small (200 px) and stretched to 600 px, like a real warp."""
        small = np.full((200, 200, 3), 215, np.uint8)
        for n in (67, 133):
            cv2.line(small, (n, 0), (n, 199), (150, 150, 150), 1)
            cv2.line(small, (0, n), (199, n), (150, 150, 150), 1)
        if o_cell is not None:
            row, col = divmod(o_cell, 3)
            cv2.circle(small, (col * 67 + 33, row * 67 + 33), 15, (165, 165, 165), 1, cv2.LINE_AA)
        rng = np.random.default_rng(seed)
        small = np.clip(small.astype(int) + rng.integers(-1, 2, small.shape), 0, 255).astype(np.uint8)
        return cv2.resize(small, (600, 600), interpolation=cv2.INTER_LINEAR)

    def test_grey_marker_on_small_whiteboard_is_detected(self):
        # The marker never gets darker than about 165: the old fixed "< 160" cut-off saw nothing.
        for i, cell in enumerate(camera.CELLS):
            before, after = self.whiteboard_view(seed=1), self.whiteboard_view(i, seed=2)
            self.assertEqual(camera.detect_move(before, after, [''] * 9), cell)

    def test_soft_shadow_over_one_square_is_not_a_move(self):
        before = self.whiteboard_view(seed=1)
        after = before.astype(np.float32)
        yy, xx = np.mgrid[0:600, 0:600]
        after -= 18 * np.exp(-((xx - 100) ** 2 + (yy - 100) ** 2) / (2 * 60 ** 2))[..., None]
        after = np.clip(after, 0, 255).astype(np.uint8)
        with self.assertRaises(camera.UncertainMove):
            camera.detect_move(before, after, [''] * 9)

    def test_failed_detection_reports_each_square(self):
        before, after = self.whiteboard_view(seed=1), self.whiteboard_view(4, seed=2)
        rows, threshold = camera.change_report(before, after)
        self.assertEqual(len(rows), 3)
        self.assertIn('22:', rows[1])
        self.assertGreaterEqual(threshold, 15)

    def test_stable_burst_combines_noise(self):
        image = self.blank()
        rng = np.random.default_rng(42)
        frames = [np.clip(image.astype(int) + rng.integers(-2, 3, image.shape), 0, 255).astype('uint8')
                  for _ in range(7)]
        combined = camera.combine_stable_frames(frames)
        self.assertEqual(combined.shape, image.shape)
        self.assertLess(np.abs(combined.astype(int) - image).mean(), 1)

    def test_plain_in_focus_board_is_not_called_blurry(self):
        # A light board with faint lines has little detail even when perfectly focused.
        image = np.full((600, 600, 3), 235, np.uint8)
        for n in (200, 400):
            cv2.line(image, (n, 0), (n, 599), (225, 225, 225), 2)
            cv2.line(image, (0, n), (599, n), (225, 225, 225), 2)
        rng = np.random.default_rng(1)
        frames = [np.clip(image.astype(int) + rng.integers(0, 2, image.shape), 0, 255).astype('uint8')
                  for _ in range(7)]
        self.assertLess(cv2.Laplacian(cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var(), 15)
        camera.combine_stable_frames(frames)  # must not raise

    def test_unsettled_or_blurry_burst_rejected(self):
        image = self.blank()
        blurred = cv2.GaussianBlur(image, (31, 31), 8)
        for frames in ([image] * 6 + [blurred], [blurred] * 7,
                       [image] * 6 + [np.full_like(image, 180)]):
            with self.assertRaises(camera.UncertainMove):
                camera.combine_stable_frames(frames)

    def test_failed_baseline_retries_before_drawing(self):
        obj = camera.BoardCamera.__new__(camera.BoardCamera)
        attempts = iter([camera.UncertainMove('Still focusing'), self.blank()])
        def capture():
            value = next(attempts)
            if isinstance(value, Exception):
                raise value
            return value
        obj.capture = capture
        messages = []
        reference = obj.baseline(lambda _: '', messages.append)
        self.assertEqual(reference.shape, (600, 600, 3))
        self.assertTrue(any('Do not draw O yet' in m for m in messages))

    def calibrated(self, resolution):
        obj = camera.BoardCamera.__new__(camera.BoardCamera)
        obj.data = {'corners': [[100, 50], [500, 60], [520, 340], [90, 350]], 'resolution': resolution}
        obj.points = camera.validate_calibration(obj.data)
        obj.scaled = {}
        return obj

    def test_same_shape_other_size_scales_corners(self):
        obj = self.calibrated([640, 360])
        corners = obj.corners_for(np.zeros((720, 1280, 3), np.uint8))
        np.testing.assert_allclose(corners, np.float32(obj.data['corners']) * 2)
        np.testing.assert_allclose(obj.corners_for(np.zeros((360, 640, 3), np.uint8)), obj.data['corners'])

    def test_different_shape_asks_to_recalibrate(self):
        obj = self.calibrated([640, 480])
        with self.assertRaisesRegex(RuntimeError, '1280x720.*640x480'):
            obj.corners_for(np.zeros((720, 1280, 3), np.uint8))

    def test_invalid_calibration(self):
        with self.assertRaises(ValueError):
            camera.validate_calibration({'corners': [[0, 0]] * 4, 'resolution': [640, 480]})
