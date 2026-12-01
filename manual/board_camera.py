"""Fixed USB-camera board calibration and conservative changed-cell detection.

Detects new dark ink, not the semantic shape of an O. Operator confirmation is
required before accepting a move. Keep camera, board, lighting and arm pose fixed.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

SIZE = 600
CELLS = tuple(f'{r}{c}' for r in range(1, 4) for c in range(1, 4))


class UncertainMove(ValueError):
    pass


def ink_darkness(image):
    """How much darker each pixel is than its surroundings (0 on plain board).

    Comparing with a wide local median cancels shadows, glare gradients and
    exposure shifts, which change whole areas smoothly, but keeps pen strokes,
    which are thin and sharp.
    """
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    background = cv2.medianBlur(gray, 41)
    return np.clip(background.astype(np.float32) - gray.astype(np.float32), 0, None)


def cell_changes(before, after):
    """Per-pixel new and removed ink between two board images, judged against the board itself.

    Thresholds are relative: ink is anything clearly darker than the board around it,
    and "clearly" is set from the measured camera noise. A greyish marker line on a
    whiteboard therefore counts even though it is far from black.
    Returns (added, removed, exposure shift, threshold used).
    """
    a_gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b_gray = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY).astype(np.float32)
    exposure = float(np.median(a_gray - b_gray))
    a, b = ink_darkness(before), ink_darkness(after)
    delta = b - a
    noise = 1.4826 * float(np.median(np.abs(delta - np.median(delta))))
    threshold = max(15.0, 5 * noise)
    # Existing strokes: clearly darker than their surroundings. Focus changes move their
    # edges slightly, so only ink beyond a small neighbourhood of an old stroke is new.
    old_ink = (a > max(25.0, 2 * threshold)).astype(np.uint8)
    new_ink = (b > threshold).astype(np.uint8)
    kernel = np.ones((7, 7), np.uint8)
    added = (new_ink > 0) & (cv2.dilate(old_ink, kernel) == 0) & (delta > threshold)
    removed = (old_ink > 0) & (cv2.dilate(new_ink, kernel) == 0) & (delta < -threshold)
    return added, removed, exposure, threshold


def covered(before, after, exposure):
    """Pixels much darker than before in absolute terms: a hand, arm or object, not ink or shadow."""
    a = cv2.GaussianBlur(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), (9, 9), 0).astype(np.float32)
    b = cv2.GaussianBlur(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), (9, 9), 0).astype(np.float32)
    return (a - b - exposure) > 40


def cell_region(i):
    """Inside of a square, skipping the grid lines and a narrow border."""
    row, col = divmod(i, 3)
    return np.s_[row * 200 + 20:(row + 1) * 200 - 20, col * 200 + 20:(col + 1) * 200 - 20]


def box_scores(before, after):
    """Percent of each box (all nine) that changed: the one number shown AND used to rank.

    It is the share of the box with new or vanished ink, judged against the board
    around it, which ignores shadows. Only when no box shows any ink change at all
    does it fall back to solid darkening (for example a very heavy mark).
    Returns (percent per box, what was measured, exposure shift, ink threshold).
    """
    added, removed, exposure, threshold = cell_changes(before, after)
    ink = [100 * float(np.mean((added | removed)[cell_region(i)])) for i in range(9)]
    if max(ink) > 0:
        return ink, 'ink', exposure, threshold
    dark = covered(before, after, exposure)
    return [100 * float(np.mean(dark[cell_region(i)])) for i in range(9)], 'darkening', exposure, threshold


def change_report(before, after):
    """The box scores as three printable rows (the same numbers the guesses are ranked by)."""
    pct, measure, _, threshold = box_scores(before, after)
    rows = ['   '.join(f'{CELLS[r * 3 + c]}: {pct[r * 3 + c]:5.1f}%' for c in range(3)) for r in range(3)]
    if measure != 'ink':
        rows.append(f'(no ink change seen; showing {measure} instead)')
    return rows, threshold


def ranked_moves(before, after, board):
    """Empty boxes from highest to lowest score (see box_scores), plus notes. Never refuses.

    Guess 1 is always the empty box with the highest printed percentage, guess 2 the
    next, and so on. Returns (cells, notes).
    """
    if before.shape != after.shape or before.shape[:2] != (SIZE, SIZE):
        raise UncertainMove('Camera image dimensions changed; recalibrate.')
    if len(board) != 9:
        raise ValueError('Expected nine board cells')
    empty = [i for i in range(9) if not board[i]]
    if not empty:
        raise ValueError('There are no empty boxes left')
    pct, _, exposure, _ = box_scores(before, after)
    score = {CELLS[i]: pct[i] for i in empty}
    ranked = sorted(score, key=score.get, reverse=True)
    best, notes = ranked[0], []
    if score[best] == 0:
        notes.append('No change found in any box, so this is only a guess. ' + why_no_change(before, after))
    elif len(ranked) > 1 and score[ranked[1]] >= .8 * score[best]:
        notes.append(f'Box {ranked[1]} changed almost as much as {best}.')
    if abs(exposure) > 20:
        notes.append('The lighting changed a lot between the two photos.')
    return ranked, notes


def picture_problem(image):
    """A description of why a board photo is unusable for detection, or None if it looks fine."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    level, spread = float(np.mean(gray)), float(np.std(gray))
    if level < 60:
        return (f'the board picture is too dark (brightness {level:.0f} of 255). Add light, or try '
                '--exposure with a higher value, or --plain-camera')
    if level > 245:
        return f'the board picture is washed out (brightness {level:.0f} of 255). Reduce glare or try --exposure'
    if spread < 6:
        return (f'the board picture has almost no detail (spread {spread:.1f}): it may be out of focus, '
                'or the calibrated corners may not be on the board')
    return None


def why_no_change(before, after):
    """Most likely reason two board photos show no change, from what the photos look like."""
    a = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
    if np.array_equal(a, b):
        return ('The two photos are exactly identical: the camera is probably sending a frozen picture. '
                'Close other programs using the camera, unplug and replug it, then restart.')
    if np.mean(b < 20) > .3:
        return ('Much of the board picture is black: the calibrated corners are partly outside the camera view. '
                'Recalibrate with board_camera.py --calibrate.')
    if float(np.std(b)) < 6:
        return (f'The board picture has almost no contrast (brightness {np.mean(b):.0f}, spread {np.std(b):.1f}): '
                'it is washed out, too dark or far out of focus. Check lighting and --focus.')
    if float(np.mean(cv2.absdiff(a, b))) < 1.5:
        return ("The photos barely differ: either the mark was drawn before 'Reference captured' appeared, "
                'or it is outside the calibrated board. Compare camera-debug/latest-before.png and latest-after.png.')
    return ('The photos differ, but not inside the boxes: the mark may be on a grid line or outside the board. '
            'See camera-debug/latest-changes.png (checked areas outlined in green).')


def mark_shape(before, after, cell):
    """'X', 'O' or None (unclear) for the new ink in one box.

    An X's strokes cross at its middle, so its centre is inked; an O is a ring with an
    empty centre. The centre is taken at the middle of the new ink, so a mark drawn
    off-centre in its box is still judged correctly.
    """
    added, _, _, _ = cell_changes(before, after)
    ink = added[cell_region(CELLS.index(cell))]
    ys, xs = np.nonzero(ink)
    if len(xs) < 40:
        return None
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    half = max(4, int(.15 * max(xs.max() - xs.min(), ys.max() - ys.min())))
    y0, x0 = int(cy) - half, int(cx) - half
    centre = ink[max(0, y0):y0 + 2 * half, max(0, x0):x0 + 2 * half]
    box = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    ratio = float(np.mean(centre)) / max(float(np.mean(box)), 1e-9)
    if ratio > .8:
        return 'X'
    if ratio < .25:
        return 'O'
    return None


def suggest_move(before, after, board):
    """Best guess for the new mark and any notes: (cell, notes)."""
    ranked, notes = ranked_moves(before, after, board)
    return ranked[0], notes


def detect_move(before, after, board):
    """The suggested cell only (see suggest_move)."""
    return suggest_move(before, after, board)[0]


def save_debug(before, after, folder='camera-debug', name=None):
    """Write the two board images and a picture of what changed; returns the file prefix.
    `name` overwrites a fixed set of files (e.g. 'latest') instead of time-stamped ones."""
    Path(folder).mkdir(exist_ok=True)
    prefix = str(Path(folder) / (name or time.strftime('move-%H%M%S')))
    added, removed, _, _ = cell_changes(before, after)
    diff = after.copy()
    diff[added] = (0, 0, 255)      # new ink in red
    diff[removed] = (255, 0, 0)    # vanished ink in blue
    for i in range(9):
        r = cell_region(i)
        cv2.rectangle(diff, (r[1].start, r[0].start), (r[1].stop, r[0].stop), (0, 200, 0), 1)
    for name, image in (('before', before), ('after', after), ('changes', diff)):
        cv2.imwrite(f'{prefix}-{name}.png', image)
    return prefix


def combine_stable_frames(frames):
    """Combine a settled burst; reject blur, motion and changing exposure."""
    if len(frames) < 7 or any(f.shape != frames[0].shape for f in frames):
        raise UncertainMove('Need at least seven matching camera frames.')
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    focus = [cv2.Laplacian(g, cv2.CV_64F).var() for g in grays]
    # A blank, in-focus board has very little detail, so sharpness is judged by
    # whether it is steady across the burst (autofocus has stopped), not by a fixed level.
    if min(focus) < 1:
        raise UncertainMove('Image has no detail at all. Check the lens cap, lighting and camera index.')
    if max(focus) / min(focus) > 1.5:
        raise UncertainMove('Camera is still focusing. Keep the view clear and retry.')
    for gray in grays[1:]:
        diff = np.abs(gray.astype(np.int16) - grays[0].astype(np.int16))
        if np.mean(diff) > 3 or np.mean(diff > 20) > .015:
            raise UncertainMove('Camera image is not stable yet. Keep hands clear and retry.')
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def validate_calibration(data):
    points = np.asarray(data['corners'], dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError('Calibration needs four finite corner coordinates')
    width, height = data['resolution']
    if width <= 0 or height <= 0 or np.any(points < 0) or np.any(points[:, 0] >= width) or np.any(points[:, 1] >= height):
        raise ValueError('Calibration corners must be inside the image')
    if not cv2.isContourConvex(points) or cv2.contourArea(points) < 1000:
        raise ValueError('Corners must form a large convex board in perimeter order')
    return points


FOCUS_HELP = ('On Linux, install the camera tool (sudo apt install v4l-utils), then list the focus '
              'controls with: v4l2-ctl -d /dev/video{index} --list-ctrls')


class BoardCamera:
    """Only the calibrated board area is used: anything moving outside it is ignored."""

    def __init__(self, index=0, calibration=None, settle=6.0, warmup=None, lock_focus=False,
                 burst=15, resolution=(1280, 720), focus=None, exposure=None, plain=False):
        """`settle`: seconds autofocus gets before every photo; also the warm-up unless `warmup` is given.
        `focus`: a fixed manual focus value (turns autofocus off).
        `exposure`: a fixed manual exposure value; otherwise automatic exposure is switched on.
        `plain`: open the camera with OpenCV defaults only (no V4L2, MJPG or resolution request)."""
        self.index = index
        # On Linux, the V4L2 backend is the one that can change focus and resolution.
        use_v4l2 = sys.platform.startswith('linux') and not plain
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2) if use_v4l2 else cv2.VideoCapture(index)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(f'Cannot open camera {index}. Check USB connection and camera permissions.')
        self.settle = settle
        self.burst = max(7, burst)
        self.scaled = {}
        try:
            self.data = json.loads(Path(calibration).read_text()) if calibration else None
            if self.data:
                self.points = validate_calibration(self.data)
            # Ask for the calibrated resolution (or a high one when calibrating): more
            # pixels on the board make thin pen lines darker and easier to detect.
            width, height = self.data['resolution'] if self.data else resolution
            if not plain:
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))  # needed for HD on many webcams
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.set_exposure(exposure)
            if focus is not None:
                self.set_manual_focus(focus)
            else:
                # Focus settings stay on the camera after a program ends, so a lock from an
                # earlier run would otherwise still be in force. Start every run with autofocus
                # on; --lock-focus locks it again after the warm-up below.
                self.autofocus_on()
            self.warm_up(settle if warmup is None else warmup, lock_focus and focus is None)
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError('Camera capture failed after warm-up.')
            size = f'{frame.shape[1]}x{frame.shape[0]}'
            if self.data:
                print(f'Camera delivers {size}; calibrated at {self.data["resolution"][0]}x{self.data["resolution"][1]}.')
                self.corners_for(frame)  # fails now, not mid-game, if the shapes cannot match
            else:
                print(f'Camera delivers {size}.')
        except BaseException:
            self.close()
            raise

    def corners_for(self, frame):
        """Calibrated corners in this frame's pixels, scaled if the camera picked another size
        with the same shape (same field of view)."""
        height, width = frame.shape[:2]
        if (width, height) not in self.scaled:
            cw, ch = self.data['resolution']
            if abs(width / height - cw / ch) > .01:
                raise RuntimeError(f'Camera now delivers {width}x{height} but was calibrated at {cw}x{ch}, '
                                   'a different shape. Recalibrate with board_camera.py --calibrate.')
            if (width, height) != (cw, ch):
                print(f'  Note: camera delivers {width}x{height}; scaling the {cw}x{ch} calibration to match.')
            corners = (self.points * np.float32([width / cw, height / ch])).astype(np.float32)
            if np.any(corners < 0) or np.any(corners[:, 0] >= width) or np.any(corners[:, 1] >= height):
                raise RuntimeError('The calibrated board corners are outside the camera picture. '
                                   'Recalibrate with board_camera.py --calibrate.')
            self.scaled[(width, height)] = corners
        return self.scaled[(width, height)]

    def v4l2(self, *controls):
        """Set camera controls with v4l2-ctl; returns True if it succeeded."""
        if not shutil.which('v4l2-ctl'):
            return False
        result = subprocess.run(['v4l2-ctl', '-d', f'/dev/video{self.index}', *[f'--set-ctrl={c}' for c in controls]],
                                capture_output=True, text=True)
        return result.returncode == 0

    def set_exposure(self, value):
        """Automatic exposure (value None) or a fixed manual exposure. V4L2 uses 3 = auto, 1 = manual."""
        if value is None:
            ok = (self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3) or self.v4l2('auto_exposure=3')
                  or self.v4l2('exposure_auto=3'))
            if not ok:
                print('Note: could not confirm automatic exposure is on.')
            return
        ok = (self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1) or self.v4l2('auto_exposure=1')
              or self.v4l2('exposure_auto=1'))
        ok = ok and (self.cap.set(cv2.CAP_PROP_EXPOSURE, value) or self.v4l2(f'exposure_time_absolute={value}')
                     or self.v4l2(f'exposure_absolute={value}'))
        print(f'Manual exposure set to {value}.' if ok else
              f'Could not set manual exposure {value}. ' + FOCUS_HELP.format(index=self.index))

    def autofocus_on(self):
        """Turn autofocus back on (undoing any lock left by an earlier run)."""
        if self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1):
            return True
        return any(self.v4l2(control) for control in ('focus_automatic_continuous=1', 'focus_auto=1'))

    def autofocus_off(self):
        """Turn autofocus off, keeping the current focus position. Returns how, or None."""
        if self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0) and self.cap.get(cv2.CAP_PROP_AUTOFOCUS) == 0:
            return 'OpenCV'
        # Linux camera controls: the name differs between kernel versions.
        for control in ('focus_automatic_continuous=0', 'focus_auto=0'):
            if self.v4l2(control):
                return 'v4l2-ctl'
        return None

    def set_manual_focus(self, value):
        how = self.autofocus_off()
        self.focus_changed = bool(how)
        if how and (self.cap.set(cv2.CAP_PROP_FOCUS, value) or self.v4l2(f'focus_absolute={value}')):
            print(f'Manual focus set to {value} (autofocus off via {how}).')
        else:
            print(f'Could not set manual focus {value}. ' + FOCUS_HELP.format(index=self.index))

    def warm_up(self, seconds, lock_focus):
        """Give autofocus and exposure time to settle on the board after opening."""
        if seconds > 0:
            print(f'Camera warming up for {seconds:g} s; keep the board clear...')
        start = time.monotonic()
        while time.monotonic() - start < seconds:
            if not self.cap.read()[0]:
                raise RuntimeError('Camera capture failed during warm-up.')
        if lock_focus:
            # Keep the focus autofocus just found, so hands near the board cannot make it hunt.
            how = self.autofocus_off()
            self.focus_changed = bool(how)
            if how:
                print(f'Autofocus locked at the current focus (via {how}).')
            else:
                print('Could not lock focus; autofocus stays on. ' + FOCUS_HELP.format(index=self.index))

    def close(self):
        # Leave the camera with autofocus on, so other programs and later runs are not
        # stuck at a focus locked by this one.
        try:
            if getattr(self, 'focus_changed', False):
                self.autofocus_on()
        finally:
            self.cap.release()

    def frame(self):
        # Drain buffered frames after the operator returns to the terminal.
        for _ in range(8):
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError('Camera capture failed. No robot move will be selected.')
        return frame

    def capture(self):
        # Keep consuming frames during warmup so stale USB buffers are drained.
        start = time.monotonic()
        burst = deque(maxlen=self.burst)
        reason = 'Camera did not settle.'
        print(f'  Waiting {self.settle:g} s for the camera to focus; keep the board clear...')
        while time.monotonic() - start < self.settle + 10:
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError('Camera capture failed. No robot move will be selected.')
            if time.monotonic() - start < self.settle:
                continue
            corners = self.corners_for(frame)
            matrix = cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [599, 0], [599, 599], [0, 599]]))
            burst.append(cv2.warpPerspective(frame, matrix, (SIZE, SIZE)))
            if len(burst) == self.burst:
                try:
                    return combine_stable_frames(list(burst))
                except UncertainMove as error:
                    reason = str(error)
        raise UncertainMove(reason)

    def baseline(self, read=input, write=print, symbol='O'):
        while True:
            answer = read(f'Before drawing {symbol}, clear the view and press Enter for the reference (or quit): ')
            if answer.strip().lower() == 'quit':
                raise KeyboardInterrupt
            try:
                reference = self.capture()
            except UncertainMove as error:
                write(f'Reference not accepted: {error} Do not draw {symbol} yet; retry or enter quit.')
                continue
            save_debug(reference, reference, getattr(self, 'debug_dir', 'camera-debug'), 'reference')
            problem = picture_problem(reference)
            if problem:
                write(f'  Warning: {problem} (see camera-debug/reference-after.png).')
                answer = read("Press Enter to retake the reference, or type 'go' to use it anyway: ")
                if answer.strip().lower() != 'go':
                    continue
            write(f'Reference captured. Draw one {symbol} now, then move your hand clear.')
            return reference

    def human_move(self, reference, board, read=input, write=print, symbol='O', guesses=3):
        """Photograph the board and suggest boxes from most to least changed until the player
        says yes. Only after `guesses` wrong suggestions does the player type the box."""
        while True:
            if read(f"After drawing {symbol} and moving clear, press Enter to photograph it (or 'done'): ").strip().lower() == 'done':
                return 'done'
            try:
                after = self.capture()
            except UncertainMove as error:
                write(f'Could not get a steady photo: {error} Press Enter to try again.')
                continue
            ranked, notes = ranked_moves(reference, after, board)
            # Always keep the latest pair, so what the camera saw can be checked at any time.
            save_debug(reference, after, getattr(self, 'debug_dir', 'camera-debug'), 'latest')
            rows, _ = change_report(reference, after)
            write('  Changed area per square:')
            for row in rows:
                write('    ' + row)
            for note in notes:
                write(f'  Note: {note}')
            for attempt, cell in enumerate(ranked[:guesses], 1):
                shape = mark_shape(reference, after, cell)
                if shape and shape != symbol:
                    write(f'  Note: the new mark in {cell} looks like an {shape}, but you are {symbol}.')
                answer = read(f'Guess {attempt}: did you draw {symbol} in {cell}? (yes/no): ').strip().lower()
                if answer in ('yes', 'y'):
                    return cell
                if answer in CELLS and not board[CELLS.index(answer)]:
                    return answer  # a typed box is accepted at any point
            write(f"  Saved {save_debug(reference, after, getattr(self, 'debug_dir', 'camera-debug'))}"
                  '-before/after/changes.png to compare.')
            while True:
                answer = read(f'Type the box where you drew {symbol} (e.g. 23), or press Enter to take a new photo: ').strip().lower()
                if not answer:
                    break
                if answer in CELLS and not board[CELLS.index(answer)]:
                    return answer
                write('That is not an empty box. Use 11 to 33 for an empty box.')


def calibrate(camera, path):
    frame = camera.frame()
    print(f'Calibrating at {frame.shape[1]}x{frame.shape[0]}. Click the outer corners of the playing grid.')
    points = []
    title = 'Click: top-left, top-right, bottom-right, bottom-left. Enter=save R=reset Esc=cancel'
    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([x, y])
    cv2.namedWindow(title)
    cv2.setMouseCallback(title, click)
    try:
        while True:
            display = frame.copy()
            for i, point in enumerate(points):
                cv2.circle(display, tuple(point), 6, (0, 0, 255), -1)
                cv2.putText(display, str(i + 1), tuple(point), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow(title, display)
            key = cv2.waitKey(30) & 0xff
            if key == 27:
                return
            if key in (ord('r'), ord('R')):
                points.clear()
            if key in (10, 13) and len(points) == 4:
                data = {'corners': points, 'resolution': [frame.shape[1], frame.shape[0]]}
                validate_calibration(data)
                Path(path).write_text(json.dumps(data, indent=2) + '\n')
                print(f'Saved calibration to {path}')
                return
    finally:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera-index', type=int, default=0)
    parser.add_argument('--calibration', default='board-camera.json')
    parser.add_argument('--calibrate', action='store_true')
    parser.add_argument('--settle', type=float, default=6.0,
                        help='seconds autofocus gets when the camera opens and before every photo (default 6)')
    parser.add_argument('--lock-focus', action='store_true', help='lock focus after warm-up, if the camera allows it')
    parser.add_argument('--burst', type=int, default=15, help='frames averaged into each photo (default 15)')
    parser.add_argument('--focus', type=int, help='fixed manual focus value; turns autofocus off')
    parser.add_argument('--exposure', type=int, help='fixed manual exposure value (default: automatic exposure)')
    parser.add_argument('--plain-camera', action='store_true',
                        help='open the camera with OpenCV defaults only (the older behaviour)')
    parser.add_argument('--resolution', default='1280x720',
                        help='camera resolution to request when calibrating (default 1280x720)')
    args = parser.parse_args()
    resolution = tuple(int(v) for v in args.resolution.lower().split('x'))
    camera = BoardCamera(args.camera_index, None if args.calibrate else args.calibration,
                         settle=args.settle, lock_focus=args.lock_focus, burst=args.burst, resolution=resolution,
                         focus=args.focus, exposure=args.exposure, plain=args.plain_camera)
    try:
        if args.calibrate:
            calibrate(camera, args.calibration)
        else:
            print('Camera-only test. Start with an empty board. No robot connection is used.')
            symbol = ''
            while symbol not in ('X', 'O'):
                symbol = input('Which symbol will you draw? (x/o): ').strip().upper()
            board = [''] * 9
            while not all(board):
                reference = camera.baseline(symbol=symbol)
                cell = camera.human_move(reference, board, symbol=symbol)
                if cell == 'done':
                    break
                board[CELLS.index(cell)] = symbol
                print(f'Accepted {symbol}: {cell}')
    finally:
        camera.close()


if __name__ == '__main__':
    main()
