"""Map camera pixels to robot XY by having the arm draw a 3 + 3 line grid.

Steps:
1. Put the paper about 45 cm straight out from the robot base. Jog the marker
   tip (Kinova web app or joystick) until it just touches the paper where the
   board centre should be, then press Enter. This sets the drawing height and
   pen orientation.
2. The script fits the grid inside the arm's safe reach, picks a park pose
   beside the board, prints the plan and checks it.
3. Release control in the web app, type YES. The arm draws three vertical and
   three horizontal lines, one at a time. The camera photographs the paper
   before and after each line and fits a straight line through the new ink.
4. The nine points where the lines cross give a pixel-to-robot mapping, which
   is checked and saved to robot-camera.json.
5. Click the four outer corners of your board in the camera window.

--check prints the plan without moving. --reuse keeps the recorded touch pose.
Recalibrate if the camera, table or paper height moves.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

from board_camera import BoardCamera, UncertainMove, pick_corners, validate_calibration
from board_geometry import apply_homography, fit_homography
from cartesian_arm import CELLS, DEFAULTS, DrawingPlanner, KortexPen, image_corners, stroke_poses

OVERHANG = 0.015  # lines run this far past the outer crossings, in metres


def mark_mask(before, after):
    """Pixels that turned darker between two raw frames (new ink)."""
    a = cv2.GaussianBlur(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    b = cv2.GaussianBlur(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    delta = a - b
    delta -= np.median(delta)
    return ((delta > 25) & (b < 200)).astype(np.uint8)


def fit_new_line(before, after):
    """Straight image line (x0, y0, dx, dy) through the one new pen line between two frames.

    A lightly drawn or dashed line is fine: all of its ink is used for the fit, and
    gaps where it crosses earlier lines do not matter.
    """
    if before.shape != after.shape:
        raise UncertainMove('Camera image size changed.')
    width = after.shape[1]
    mask = mark_mask(before, after)
    k = max(7, int(round(width * .025)) | 1)  # join dashes up to ~16 px apart at 640 px
    count, labels, _, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask, np.ones((k, k), np.uint8)))
    ink = {i: int(np.count_nonzero(mask[labels == i])) for i in range(1, count)}
    blobs = sorted((i for i in ink if ink[i] >= 8), key=ink.get, reverse=True)
    if not blobs:
        raise UncertainMove('No new line found. Check the pen drew a solid line and the camera can see it.')
    if ink[blobs[0]] < .6 * sum(ink[i] for i in blobs):
        raise UncertainMove(f'Found {len(blobs)} separate changes of similar size; check for shadows or movement.')
    ys, xs = np.nonzero(mask & (labels == blobs[0]))
    if len(xs) < 30:
        raise UncertainMove('New line is too faint or short to measure; increase --press or move the camera closer.')
    pts = np.c_[xs, ys].astype(np.float32)
    dx, dy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, .01, .01).ravel()
    along = (pts[:, 0] - x0) * dx + (pts[:, 1] - y0) * dy
    across = (pts[:, 0] - x0) * dy - (pts[:, 1] - y0) * dx
    if along.max() - along.min() < .05 * width:
        raise UncertainMove('New mark is too short to be a calibration line.')
    if np.sqrt(np.mean(across ** 2)) > max(3.0, .006 * width):
        raise UncertainMove('New ink is not a straight line; something else changed in the view.')
    return np.array([x0, y0, dx, dy], float)


def intersect(a, b):
    """Crossing point of two image lines given as (x0, y0, dx, dy)."""
    m = np.array([[a[2], -b[2]], [a[3], -b[3]]])
    if abs(np.linalg.det(m)) < 1e-3:
        raise UncertainMove('Two calibration lines look parallel in the image.')
    s, _ = np.linalg.solve(m, b[:2] - a[:2])
    return a[:2] + s * a[2:]


def grid_lines(centre, area):
    """The six calibration strokes in robot XY: three at constant x, then three at constant y.

    Line i of the first set crosses line j of the second at (cx + offsets[i], cy + offsets[j]).
    """
    cx, cy = centre
    h, e = area / 2, area / 2 + OVERHANG
    offsets = (h, 0.0, -h)
    first = [[(cx + d, cy + e), (cx + d, cy - e)] for d in offsets]
    second = [[(cx + e, cy + d), (cx - e, cy + d)] for d in offsets]
    return first, second, offsets


def read_pose(args, prompt):
    input(prompt)
    with KortexPen(args) as pen:
        pose = pen.pose()
    print(f'  recorded x={pose[0]:.3f} y={pose[1]:.3f} z={pose[2]:.3f} m')
    return pose


def capture(camera, tries=3):
    for _ in range(tries):
        try:
            return camera.capture(warp=False)
        except UncertainMove as error:
            print(f'  capture retry: {error}')
    raise UncertainMove('Camera did not give a stable image.')


def reach_points(centre, area):
    """Every point the calibration pen touches: the ends of all six lines."""
    first, second, _ = grid_lines(centre, area)
    return np.array([p for line in first + second for p in line])


def plan_layout(touch, area, board_size, lo, hi, min_area=0.08, max_shift=0.10, suggest=0.45):
    """Fit the calibration grid inside the reach band. Keep the full size and slide it
    straight away from (or toward) the base first; shrink only if sliding is not
    enough. Returns centre, area, board size and notes describing any change."""
    touch_xy = np.array(touch[:2], float)
    r = math.hypot(*touch_xy)
    out = touch_xy / r if r > 1e-6 else np.array([1.0, 0.0])

    def fits(c, a):
        return all(lo <= math.hypot(x, y) <= hi for x, y in reach_points(c, a))

    a = area
    while a >= min_area - 1e-9:
        for step in range(int(round(max_shift * 100)) + 1):
            for sign in ((1,) if step == 0 else (1, -1)):
                centre = touch_xy + sign * 0.01 * step * out
                if fits(centre, a):
                    notes = []
                    if step:
                        notes.append(f'board centre moved {step} cm {"away from" if sign > 0 else "toward"} the base')
                    if a < area:
                        notes.append(f'calibration grid reduced from {area * 100:.0f} to {a * 100:.0f} cm')
                    return centre, a, board_size, notes
        a = round(a - 0.01, 3)
    raise RuntimeError(
        f'The touch point is {r:.2f} m from the base axis; no board fits there. Put the paper centre '
        f'about {suggest:.2f} m straight out from the base (the web app shows about x={suggest:.2f}, y=0.00) '
        'and redo the touch step.')


def auto_park(centre, touch, side=1, lateral=0.30, lift=0.20):
    """A park pose beside the board at the same distance from the base, lifted
    clear of the paper. Same distance keeps it inside the reach band."""
    r = math.hypot(*centre)
    angle = math.atan2(centre[1], centre[0]) + side * min(lateral / r, 0.9)
    return [r * math.cos(angle), r * math.sin(angle), touch[2] + lift, *touch[3:]]


def preflight(cal, points):
    """Every problem at once, before the arm moves."""
    lo, hi = cal['min_reach'], cal['max_reach']
    problems = []
    for name, (x, y) in [('park', cal['park'][:2])] + [(f'line end {i}', p) for i, p in enumerate(points, 1)]:
        r = math.hypot(x, y)
        if not lo <= r <= hi:
            problems.append(f'{name} at ({x:.3f}, {y:.3f}) m is {r:.2f} m from the base (allowed {lo}-{hi} m)')
    return problems


def run(args, cal, camera, pen_factory, centre, area, debug_dir='.'):
    """Draw the six lines, fit each in the image, and map the nine crossings."""
    first, second, offsets = grid_lines(centre, area)
    fitted = {}
    for n, (key, stroke) in enumerate([(('a', i), s) for i, s in enumerate(first)] +
                                      [(('b', j), s) for j, s in enumerate(second)], 1):
        print(f'  line {n}/6: moving to park pose')
        with pen_factory() as pen:
            pen.move(cal['park'], cal['travel_speed'])
        before = capture(camera)
        print(f'  line {n}/6: drawing')
        with pen_factory() as pen:
            for pose, speed in stroke_poses([stroke], cal):
                pen.move(pose, speed)  # the plan ends at the park pose
        after = capture(camera)
        try:
            fitted[key] = fit_new_line(before, after)
        except UncertainMove as error:
            for name, image in (('before', before), ('after', after), ('mask', mark_mask(before, after) * 255)):
                cv2.imwrite(str(Path(debug_dir) / f'calib-debug-line{n}-{name}.png'), image)
            print(f'  line {n}/6 SKIPPED: {error} (see calib-debug-line{n}-*.png)')
            continue
        print(f'  line {n}/6 found')
    pixels, robot = [], []
    for i in range(3):
        for j in range(3):
            if ('a', i) in fitted and ('b', j) in fitted:
                pixels.append(intersect(fitted[('a', i)], fitted[('b', j)]))
                robot.append((centre[0] + offsets[i], centre[1] + offsets[j]))
    if len(pixels) < 6:
        raise RuntimeError(f'Only {len(pixels)} of 9 crossings could be measured; at least 6 are needed. '
                           'Check the calib-debug-line*.png images.')
    pixels, robot = np.array(pixels), np.array(robot)
    h = fit_homography(pixels, robot)
    rms = float(np.sqrt(np.mean(np.sum((apply_homography(h, pixels) - robot) ** 2, axis=1)))) * 1000
    print(f'Pixel-to-robot RMS error over {len(pixels)} crossings: {rms:.2f} mm')
    if rms > args.max_error_mm:
        raise RuntimeError(f'Error above {args.max_error_mm} mm; check focus, lighting and that the paper did not move.')
    cal.update(image_to_robot=h.tolist(), reach_area=robot.tolist(), rms_error_mm=rms)
    return cal


def click_board(cal, camera):
    """Operator clicks the real board's corners; they become the board in robot XY."""
    print('\nClick the four OUTER corners of the board in the camera window: top-left, top-right, '
          'bottom-right, bottom-left as seen on screen. Enter saves, R resets, Esc skips.')
    frame = camera.capture(warp=False)
    points = pick_corners(frame)
    if points is None:
        print('  skipped; using a square board at the touch point.')
        return
    validate_calibration({'corners': points, 'resolution': cal['resolution']})
    robot = apply_homography(cal['image_to_robot'], points)
    cal['board'] = {'corners': robot.tolist(), 'image_corners': points}
    sides = [np.linalg.norm(robot[i] - robot[(i + 1) % 4]) * 100 for i in range(4)]
    print('  board sides measured through the camera: ' + ', '.join(f'{s:.1f}' for s in sides) + ' cm '
          '(compare with a ruler; a big difference means the calibration is off)')


def check_board(cal):
    """Every grid and X move must be reachable and near the calibrated area."""
    planner = DrawingPlanner(cal)
    for name in ('drawBoard', *(f'drawx{c}' for c in CELLS)):
        try:
            planner.plan(name)
        except ValueError as error:
            raise RuntimeError(f'{error}. Use a smaller board, or calibrate with a wider grid '
                               '(--board-size closer to the real board).') from error


def board_only(args):
    cal = json.loads(Path(args.output).read_text())
    if 'image_to_robot' not in cal:
        raise SystemExit(f'{args.output} has no finished calibration; run without --board-only first.')
    cal = {**DEFAULTS, **cal}
    camera = BoardCamera(args.camera_index)
    try:
        click_board(cal, camera)
        check_board(cal)
    except (UncertainMove, RuntimeError) as error:
        print(f'Board not saved: {error}', file=sys.stderr)
        return 1
    finally:
        camera.close()
    Path(args.output).write_text(json.dumps(cal, indent=2) + '\n')
    print(f'Saved board to {args.output}.')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ip', default='192.168.1.10')
    parser.add_argument('-u', '--username', default='admin')
    parser.add_argument('-p', '--password', default='admin')
    parser.add_argument('--timeout', type=float, default=60)
    parser.add_argument('--camera-index', type=int, default=0)
    parser.add_argument('--output', default='robot-camera.json')
    parser.add_argument('--board-size', type=float, default=0.15,
                        help='approximate side of your physical board in metres; the grid fits inside it')
    parser.add_argument('--area', type=float, help='spacing between the outer grid lines (default: 80%% of --board-size)')
    parser.add_argument('--no-click', action='store_true',
                        help='skip clicking the board corners; use a --board-size square at the touch point')
    parser.add_argument('--board-only', action='store_true',
                        help='keep the existing calibration and only re-click the board corners')
    parser.add_argument('--board-yaw', type=float, default=0.0, help='board rotation in degrees')
    parser.add_argument('--park-side', choices=('left', 'right'), default='left',
                        help='side of the board the arm parks on, looking out from the base')
    parser.add_argument('--manual-park', action='store_true', help='record the park pose by hand instead')
    parser.add_argument('--max-error-mm', type=float, default=3.0)
    parser.add_argument('--reuse', action='store_true', help='keep the recorded touch (and manual park) pose')
    parser.add_argument('--check', action='store_true', help='print the plan and exit without moving')
    parser.add_argument('--press', type=float, default=0.003,
                        help='how far below the recorded touch height the pen is pushed, in metres')
    parser.add_argument('--pen-test', action='store_true',
                        help='draw one 4 cm line at the board centre to check pen pressure, then stop')
    args = parser.parse_args()
    if args.area is None:
        args.area = round(.8 * args.board_size, 3)
    if args.board_only:
        return board_only(args)

    saved = json.loads(Path(args.output).read_text()) if args.reuse else {}
    cal = dict(DEFAULTS)
    cal['press'] = args.press
    if 'touch' in saved:
        cal['touch'] = saved['touch']
    else:
        print(__doc__)
        cal['touch'] = read_pose(args, 'Marker tip touching the paper at the board centre? Press Enter.')
    centre, area, board, notes = plan_layout(cal['touch'], args.area, args.board_size,
                                             cal['min_reach'], cal['max_reach'])
    if args.manual_park:
        cal['park'] = saved.get('park') or read_pose(
            args, 'Arm parked beside the board, out of camera view, 25+ cm from the base? Press Enter.')
    else:
        cal['park'] = auto_park(centre, cal['touch'], 1 if args.park_side == 'left' else -1)
    Path(args.output).write_text(json.dumps({'touch': cal['touch'], 'park': cal['park']}, indent=2) + '\n')
    cal['board'] = {'centre': centre.tolist(), 'size': board, 'yaw': args.board_yaw}

    print('\nPlan:')
    print(f'  board centre  x={centre[0]:.3f} y={centre[1]:.3f} m ({math.hypot(*centre):.2f} m from base)')
    print(f'  calibration   3 + 3 lines, outer lines {area * 100:.0f} cm apart, '
          f'each {(area + 2 * OVERHANG) * 100:.0f} cm long')
    print(f'  park          x={cal["park"][0]:.3f} y={cal["park"][1]:.3f} z={cal["park"][2]:.3f} m')
    for note in notes:
        print(f'  note: {note}')
    problems = preflight(cal, reach_points(centre, area))
    for problem in problems:
        print(f'  PROBLEM: {problem}')
    if problems:
        return 1
    if args.pen_test:
        if input('The arm will draw one line at the board centre. Workspace clear? Type YES: ').strip() != 'YES':
            return 1
        cx, cy = centre
        with KortexPen(args) as pen:
            for pose, speed in stroke_poses([[(cx, cy - 0.02), (cx, cy + 0.02)]], cal):
                pen.move(pose, speed)
        print(f'Drew a 4 cm line with press {args.press * 1000:.1f} mm. A solid, even line means the pressure '
              'is right. Dots or a faint line: increase --press by 0.001. Erase it before calibrating.')
        return 0
    if args.check:
        return 0
    print('Release control in the Kinova web app (or close its tab) and disconnect any joystick.')
    if input('The arm will draw three vertical and three horizontal lines. '
             'Workspace clear and E-stop ready? Type YES: ').strip() != 'YES':
        print('Cancelled; the robot was not moved.')
        return 1
    camera = BoardCamera(args.camera_index)
    try:
        frame = camera.frame()
        cal['resolution'] = [frame.shape[1], frame.shape[0]]
        run(args, cal, camera, lambda: KortexPen(args), centre, area)
        if not args.no_click:
            click_board(cal, camera)
        check_board(cal)
        corners = image_corners(cal)
        w, h = cal['resolution']
        if np.any(corners < 0) or np.any(corners[:, 0] >= w) or np.any(corners[:, 1] >= h):
            raise RuntimeError('The board would not be fully visible to the camera; move the camera or paper.')
    except (UncertainMove, RuntimeError) as error:
        print(f'Calibration failed: {error}', file=sys.stderr)
        print('Retry without re-jogging: add --reuse.', file=sys.stderr)
        return 1
    finally:
        camera.close()
    Path(args.output).write_text(json.dumps(cal, indent=2) + '\n')
    print(f'Saved {args.output}. Erase the calibration lines (or use a fresh sheet at the same height) before playing.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
