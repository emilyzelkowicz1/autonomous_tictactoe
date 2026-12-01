import importlib.util
from pathlib import Path
import re
import tempfile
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

    def test_unclear_photos_still_get_a_suggestion_with_a_note(self):
        before = self.blank()
        after = before.copy()
        cell, notes = camera.suggest_move(before, after, [''] * 9)  # nothing drawn
        self.assertIn(cell, camera.CELLS)
        self.assertTrue(any('only a guess' in n for n in notes))
        self.mark(after, 0)  # change only in an occupied box
        cell, notes = camera.suggest_move(before, after, ['X'] + [''] * 8)
        self.assertNotEqual(cell, '11')
        self.assertTrue(notes)
        self.mark(after, 8)  # two equal marks
        cell, notes = camera.suggest_move(before, after, [''] * 9)
        self.assertIn(cell, ('11', '33'))
        self.assertTrue(any('almost as much' in n for n in notes))

    def test_thick_dark_o_is_suggested_not_called_a_dark_spot(self):
        # A heavy marker O that darkens far more than a quarter of its box.
        before = self.blank()
        after = before.copy()
        cv2.circle(after, (500, 100), 55, (25, 25, 25), 40)
        self.assertEqual(camera.suggest_move(before, after, [''] * 9), ('13', []))

    def test_hand_or_lighting_change_still_suggests_with_a_note(self):
        before = self.blank()
        after = before.copy()
        cv2.rectangle(after, (30, 30), (170, 170), (20, 20, 20), -1)
        self.assertEqual(camera.detect_move(before, after, [''] * 9), '11')
        darker = np.maximum(before.astype(int) - 50, 0).astype('uint8')
        _, notes = camera.suggest_move(before, darker, [''] * 9)
        self.assertTrue(any('lighting' in n for n in notes))

    def test_shifted_existing_ink_does_not_crash(self):
        before = self.blank()
        self.mark(before, 4)
        after = cv2.warpAffine(before, np.float32([[1, 0, 12], [0, 1, 0]]), (600, 600))
        self.assertIn(camera.detect_move(before, after, ['', '', '', '', 'X', '', '', '', '']), camera.CELLS)

    def player(self, after, answers):
        reference = self.blank()
        obj = camera.BoardCamera.__new__(camera.BoardCamera)
        obj.capture = lambda: after
        answers = iter(answers)
        with tempfile.TemporaryDirectory() as folder:
            obj.debug_dir = folder
            return obj.human_move(reference, [''] * 9, lambda _: next(answers), lambda _: None)

    def test_player_confirms_first_guess(self):
        after = self.blank()
        self.mark(after, 0)
        self.assertEqual(self.player(after, ['', 'yes']), '11')

    def test_no_moves_on_to_the_next_most_changed_box(self):
        after = self.blank()
        self.mark(after, 0)                                   # strongest change: 11
        cv2.circle(after, (300, 300), 25, (0, 0, 0), 3)       # weaker change: 22
        cv2.circle(after, (500, 500), 15, (0, 0, 0), 2)       # weakest change: 33
        ranked, _ = camera.ranked_moves(self.blank(), after, [''] * 9)
        self.assertEqual(ranked[:3], ['11', '22', '33'])
        self.assertEqual(self.player(after, ['', 'no', 'yes']), '22')
        self.assertEqual(self.player(after, ['', 'no', 'no', 'yes']), '33')

    def test_first_guess_is_always_the_highest_printed_percentage(self):
        # A small new mark in 33, plus a large dark shadow edge over 11 that is not ink.
        before = self.whiteboard_view(seed=1)
        after = self.whiteboard_view(8, seed=2).astype(np.float32)
        after[20:180, 20:180] -= 60
        after = np.clip(after, 0, 255).astype(np.uint8)
        pct, _, _, _ = camera.box_scores(before, after)
        ranked, _ = camera.ranked_moves(before, after, [''] * 9)
        self.assertEqual(ranked, sorted(camera.CELLS, key=lambda c: pct[camera.CELLS.index(c)], reverse=True))
        rows, _ = camera.change_report(before, after)
        shown = {cell: float(v) for row in rows[:3] for cell, v in re.findall(r'(\d\d):\s*([\d.]+)%', row)}
        self.assertEqual(len(shown), 9)
        self.assertEqual(max(shown, key=shown.get), ranked[0])

    def test_identical_photos_explain_the_likely_cause(self):
        board_image = self.whiteboard_view(2, seed=1)  # O already in the reference photo
        _, notes = camera.ranked_moves(board_image, board_image.copy(), [''] * 9)
        self.assertTrue(any('frozen' in n for n in notes))

    def test_zero_change_reasons(self):
        board = self.whiteboard_view(seed=1)
        self.assertIn('frozen', camera.why_no_change(board, board.copy()))
        black = board.copy()
        black[:, :400] = 0
        self.assertIn('outside the camera view', camera.why_no_change(board, black))
        flat = np.full_like(board, 250)
        self.assertIn('no contrast', camera.why_no_change(board, flat))
        self.assertIn('Reference captured', camera.why_no_change(board, self.whiteboard_view(seed=2)))

    def draw_x(self, image, centre, size=45, width=7):
        x, y = centre
        cv2.line(image, (x - size, y - size), (x + size, y + size), (0, 0, 0), width)
        cv2.line(image, (x + size, y - size), (x - size, y + size), (0, 0, 0), width)

    def test_x_is_detected_like_an_o(self):
        for i, cell in enumerate(camera.CELLS):
            before = self.blank()
            after = before.copy()
            row, col = divmod(i, 3)
            self.draw_x(after, (col * 200 + 100, row * 200 + 100))
            self.assertEqual(camera.detect_move(before, after, [''] * 9), cell)

    def test_mark_shape_tells_x_from_o(self):
        before = self.blank()
        x_mark, o_mark = before.copy(), before.copy()
        self.draw_x(x_mark, (520, 90), size=35)          # off-centre X in 13
        self.mark(o_mark, 2)
        self.assertEqual(camera.mark_shape(before, x_mark, '13'), 'X')
        self.assertEqual(camera.mark_shape(before, o_mark, '13'), 'O')
        grey_o = self.whiteboard_view(2, seed=2)          # thin grey O on a small whiteboard
        self.assertEqual(camera.mark_shape(self.whiteboard_view(seed=1), grey_o, '13'), 'O')

    def test_wrong_symbol_gets_a_note_but_is_still_accepted(self):
        after = self.blank()
        self.mark(after, 0)                                # an O drawn by the X player
        messages = []
        obj = camera.BoardCamera.__new__(camera.BoardCamera)
        obj.capture = lambda: after
        answers = iter(['', 'yes'])
        with tempfile.TemporaryDirectory() as folder:
            obj.debug_dir = folder
            cell = obj.human_move(self.blank(), [''] * 9, lambda _: next(answers), messages.append, 'X')
        self.assertEqual(cell, '11')
        self.assertTrue(any('looks like an O, but you are X' in m for m in messages))

    def test_every_photo_saves_the_latest_images(self):
        after = self.blank()
        self.mark(after, 0)
        reference = self.blank()
        obj = camera.BoardCamera.__new__(camera.BoardCamera)
        obj.capture = lambda: after
        answers = iter(['', 'yes'])
        with tempfile.TemporaryDirectory() as folder:
            obj.debug_dir = folder
            obj.human_move(reference, [''] * 9, lambda _: next(answers), lambda _: None)
            self.assertTrue((Path(folder) / 'latest-after.png').exists())
            self.assertTrue((Path(folder) / 'latest-changes.png').exists())

    def test_after_three_wrong_guesses_the_player_types_the_box(self):
        after = self.blank()
        self.mark(after, 0)
        self.assertEqual(self.player(after, ['', 'no', 'no', 'no', '44', '32']), '32')  # 44 is not a box
        # Enter instead takes a new photo, which starts the guesses again.
        self.assertEqual(self.player(after, ['', 'no', 'no', 'no', '', '', 'yes']), '11')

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

    def test_soft_shadow_does_not_beat_the_real_mark(self):
        before = self.whiteboard_view(seed=1)
        after = self.whiteboard_view(8, seed=2).astype(np.float32)
        yy, xx = np.mgrid[0:600, 0:600]
        after -= 18 * np.exp(-((xx - 100) ** 2 + (yy - 100) ** 2) / (2 * 60 ** 2))[..., None]
        after = np.clip(after, 0, 255).astype(np.uint8)
        self.assertEqual(camera.detect_move(before, after, [''] * 9), '33')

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

    def baseline(self, pictures, answers=('',)):
        obj = camera.BoardCamera.__new__(camera.BoardCamera)
        pictures, answers = iter(pictures), iter(answers)

        def capture():
            value = next(pictures)
            if isinstance(value, Exception):
                raise value
            return value
        obj.capture = capture
        messages = []
        with tempfile.TemporaryDirectory() as folder:
            obj.debug_dir = folder
            reference = obj.baseline(lambda _: next(answers, ''), messages.append)
        return reference, messages

    def test_failed_baseline_retries_before_drawing(self):
        reference, messages = self.baseline([camera.UncertainMove('Still focusing'), self.whiteboard_view()])
        self.assertEqual(reference.shape, (600, 600, 3))
        self.assertTrue(any('Do not draw O yet' in m for m in messages))

    def test_dark_reference_is_flagged_before_drawing(self):
        dark = (self.whiteboard_view() * .2).astype(np.uint8)
        # Enter retakes the reference; the second, normal picture is accepted.
        reference, messages = self.baseline([dark, self.whiteboard_view()])
        self.assertTrue(any('too dark' in m for m in messages))
        self.assertGreater(float(np.mean(reference)), 150)
        # 'go' keeps the dark picture anyway.
        reference, _ = self.baseline([dark], answers=('', 'go'))
        self.assertLess(float(np.mean(reference)), 60)

    def test_picture_problem(self):
        self.assertIsNone(camera.picture_problem(self.whiteboard_view()))
        self.assertIn('too dark', camera.picture_problem(np.full((600, 600, 3), 30, np.uint8)))
        self.assertIn('washed out', camera.picture_problem(np.full((600, 600, 3), 252, np.uint8)))
        self.assertIn('almost no detail', camera.picture_problem(np.full((600, 600, 3), 150, np.uint8)))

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
