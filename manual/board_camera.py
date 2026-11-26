"""Fixed USB-camera board calibration and conservative changed-cell detection.

Detects new dark ink, not the semantic shape of an O. Operator confirmation is
required before accepting a move. Keep camera, board, lighting and arm pose fixed.
"""
import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

SIZE = 600
CELLS = tuple(f'{r}{c}' for r in range(1, 4) for c in range(1, 4))


class UncertainMove(ValueError):
    pass


def detect_move(before, after, board):
    """Return one newly marked empty cell or reject an ambiguous image pair."""
    if before.shape != after.shape or before.shape[:2] != (SIZE, SIZE):
        raise UncertainMove('Camera image dimensions changed; recalibrate.')
    if len(board) != 9:
        raise ValueError('Expected nine board cells')
    a = cv2.GaussianBlur(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    b = cv2.GaussianBlur(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    delta = a.astype(np.float32) - b.astype(np.float32)
    # Compensate for a small uniform exposure change, but reject large ones.
    exposure = float(np.median(delta))
    if abs(exposure) > 20:
        raise UncertainMove('Lighting changed too much. Restore the lighting and retry.')
    delta -= exposure
    # Focus changes alter stroke edges without changing which box is occupied.
    # Only count ink beyond a small neighborhood of the previous stroke.
    old_ink = (a < 160).astype(np.uint8)
    new_ink = (b.astype(np.float32) + exposure < 160).astype(np.uint8)
    kernel = np.ones((7, 7), np.uint8)
    added = (new_ink > 0) & (cv2.dilate(old_ink, kernel) == 0) & (delta > 35)
    removed = (old_ink > 0) & (cv2.dilate(new_ink, kernel) == 0) & (delta < -35)
    changed = added | removed
    candidates = []
    for i, cell in enumerate(CELLS):
        row, col = divmod(i, 3)
        # Ignore grid lines and a narrow border within each square.
        region = np.s_[row * 200 + 20:(row + 1) * 200 - 20,
                       col * 200 + 20:(col + 1) * 200 - 20]
        fraction = float(np.mean(changed[region]))
        ink = float(np.mean(added[region]))
        erased = float(np.mean(removed[region]))
        if erased > .008:
            raise UncertainMove('Existing ink moved or disappeared. Check alignment and occlusion.')
        if fraction > .008:
            if board[i]:
                raise UncertainMove(f'Occupied box {cell} changed. Check the board and camera.')
            if ink < .008 or ink > .22:
                raise UncertainMove('Change is too faint or too large. Clear hands and shadows.')
            candidates.append(cell)
    if len(candidates) != 1:
        raise UncertainMove(f'Expected one changed empty box; detected {len(candidates)}.')
    return candidates[0]


def combine_stable_frames(frames):
    """Combine a settled burst; reject blur, motion and changing exposure."""
    if len(frames) < 7 or any(f.shape != frames[0].shape for f in frames):
        raise UncertainMove('Need seven matching camera frames.')
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    focus = [cv2.Laplacian(g, cv2.CV_64F).var() for g in grays]
    if min(focus) < 15:
        raise UncertainMove('Image is too blurry. Check focus and distance from the board.')
    if max(focus) / min(focus) > 1.35:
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


class BoardCamera:
    def __init__(self, index=0, calibration=None, data=None):
        """`data` ({'corners', 'resolution'}) overrides the calibration file."""
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(f'Cannot open camera {index}. Check USB connection and camera permissions.')
        try:
            if data is None and calibration:
                data = json.loads(Path(calibration).read_text())
            self.data = data
            if self.data:
                self.points = validate_calibration(self.data)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.cap.release()

    def frame(self):
        # Drain buffered frames after the operator returns to the terminal.
        for _ in range(8):
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError('Camera capture failed. No robot move will be selected.')
        return frame

    def capture(self, warp=True):
        """Stable median of a frame burst; warped to the board unless warp=False."""
        if warp and not self.data:
            raise RuntimeError('Board corners are not calibrated.')
        # Keep consuming frames during warmup so stale USB buffers are drained.
        start = time.monotonic()
        burst = deque(maxlen=7)
        reason = 'Camera did not settle.'
        while time.monotonic() - start < 6:
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError('Camera capture failed. No robot move will be selected.')
            height, width = frame.shape[:2]
            if self.data and [width, height] != list(self.data['resolution']):
                raise RuntimeError('Camera resolution changed. Recalibrate before playing.')
            if time.monotonic() - start < 1:
                continue
            if warp:
                matrix = cv2.getPerspectiveTransform(self.points, np.float32([[0, 0], [599, 0], [599, 599], [0, 599]]))
                frame = cv2.warpPerspective(frame, matrix, (SIZE, SIZE))
            burst.append(frame)
            if len(burst) == 7:
                try:
                    return combine_stable_frames(list(burst))
                except UncertainMove as error:
                    reason = str(error)
        raise UncertainMove(reason)

    def baseline(self, read=input, write=print):
        while True:
            answer = read('Before drawing O, clear the view and press Enter for the reference (or quit): ')
            if answer.strip().lower() == 'quit':
                raise KeyboardInterrupt
            write('Capturing several frames; keep the board clear while the camera settles...')
            try:
                reference = self.capture()
            except UncertainMove as error:
                write(f'Reference not accepted: {error} Do not draw O yet; retry or enter quit.')
                continue
            write('Reference captured. Draw one O now, then move your hand clear.')
            return reference

    def human_move(self, reference, board, read=input, write=print):
        while True:
            if read("After drawing O and moving clear, press Enter to photograph it (or 'done'): ").strip().lower() == 'done':
                return 'done'
            try:
                cell = detect_move(reference, self.capture(), board)
            except UncertainMove as error:
                write(f'No move accepted: {error} Retry the picture, or enter done to end the round.')
                continue
            answer = read(f'Detected O in {cell}. Is that correct? (yes/no): ').strip().lower()
            if answer in ('yes', 'y'):
                return cell
            write('Detection rejected. The reference stays unchanged; clear the view and retry.')


def pick_corners(frame, title='Click: top-left, top-right, bottom-right, bottom-left. Enter=save R=reset Esc=cancel'):
    """Let the operator click four corners on a frame. Returns them, or None if cancelled."""
    points = []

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
            if len(points) == 4:
                cv2.polylines(display, [np.int32(points)], True, (0, 200, 0), 2)
            cv2.imshow(title, display)
            key = cv2.waitKey(30) & 0xff
            if key == 27:
                return None
            if key in (ord('r'), ord('R')):
                points.clear()
            if key in (10, 13) and len(points) == 4:
                return points
    finally:
        cv2.destroyAllWindows()


def calibrate(camera, path):
    frame = camera.frame()
    points = pick_corners(frame)
    if points is None:
        return
    data = {'corners': points, 'resolution': [frame.shape[1], frame.shape[0]]}
    validate_calibration(data)
    Path(path).write_text(json.dumps(data, indent=2) + '\n')
    print(f'Saved calibration to {path}')


def list_cameras(limit=6):
    """Print every camera index OpenCV can open, with its resolution."""
    found = 0
    for index in range(limit):
        cap = cv2.VideoCapture(index)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        cap.release()
        if ok:
            found += 1
            print(f'Camera {index}: {frame.shape[1]}x{frame.shape[0]}')
    if not found:
        print('No cameras found. Check the USB connection and camera permissions.')


def preview(index, robot_calibration=None, calibration=None):
    """Live view of one camera; overlays the board the game will use, if calibrated."""
    corners = None
    if robot_calibration and Path(robot_calibration).exists():
        from cartesian_arm import image_corners, load_calibration
        corners, source = image_corners(load_calibration(robot_calibration)), robot_calibration
    elif calibration and Path(calibration).exists():
        corners, source = np.asarray(json.loads(Path(calibration).read_text())['corners'], float), calibration
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open camera {index}.')
    title = f'Camera {index} - Esc to close'
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('Camera capture failed.')
            if corners is not None:
                # Outline plus interior grid lines, mapped from board units into the image.
                h = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), np.float32(corners))
                lines = [[(t, 0), (t, 1)] for t in (0, 1 / 3, 2 / 3, 1)] + [[(0, t), (1, t)] for t in (0, 1 / 3, 2 / 3, 1)]
                for line in lines:
                    a, b = cv2.perspectiveTransform(np.float32([line]), h)[0]
                    cv2.line(frame, tuple(map(int, a)), tuple(map(int, b)), (0, 200, 0), 2)
                cv2.putText(frame, f'board from {source}', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 200, 0), 2)
            cv2.putText(frame, f'camera {index}', (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
            cv2.imshow(title, frame)
            if cv2.waitKey(30) & 0xff == 27:
                return
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera-index', type=int, default=0)
    parser.add_argument('--calibration', default='board-camera.json')
    parser.add_argument('--calibrate', action='store_true')
    parser.add_argument('--list', action='store_true', help='list available camera indexes')
    parser.add_argument('--preview', action='store_true', help='live view with the calibrated board overlaid')
    parser.add_argument('--robot-calibration', default='robot-camera.json')
    args = parser.parse_args()
    if args.list:
        return list_cameras()
    if args.preview:
        return preview(args.camera_index, args.robot_calibration, args.calibration)
    camera = BoardCamera(args.camera_index, None if args.calibrate else args.calibration)
    try:
        if args.calibrate:
            calibrate(camera, args.calibration)
        else:
            print('Camera-only test. Start with an empty board. No robot connection is used.')
            board = [''] * 9
            while not all(board):
                reference = camera.baseline()
                cell = camera.human_move(reference, board)
                if cell == 'done':
                    break
                board[CELLS.index(cell)] = 'O'
                print(f'Accepted O: {cell}')
    finally:
        camera.close()


if __name__ == '__main__':
    main()
