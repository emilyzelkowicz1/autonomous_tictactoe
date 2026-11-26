"""Map camera pixels to robot XY by having the arm draw small crosses the camera finds.

Steps:
1. Jog the marker tip until it just touches the paper where the board centre
   should be (Kinova web app or joystick), then press Enter. This sets the
   drawing height, pen orientation and board position.
2. Jog the arm to a parking pose fully out of the camera view, press Enter.
3. The arm draws nine crosses in a 3x3 pattern. Before and after each one the
   camera photographs the paper and finds the new cross.
4. A homography from pixels to robot XY is fitted and checked, then saved
   with the board placement to robot-camera.json.

Recalibrate if the camera, table or paper height moves. Use --reuse to keep the
recorded touch and park poses and only redo the camera part.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

from board_camera import BoardCamera, UncertainMove
from board_geometry import apply_homography, fit_homography
from cartesian_arm import DEFAULTS, KortexPen, image_corners, stroke_poses


def find_new_mark(before, after):
    """Pixel centroid of the single new dark mark between two raw frames."""
    if before.shape != after.shape:
        raise UncertainMove('Camera image size changed.')
    a = cv2.GaussianBlur(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    b = cv2.GaussianBlur(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    delta = a - b
    delta -= np.median(delta)
    mask = ((delta > 35) & (b < 160)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    blobs = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 6]
    if len(blobs) != 1:
        raise UncertainMove(f'Expected one new mark; found {len(blobs)}. Check the view is clear.')
    if stats[blobs[0], cv2.CC_STAT_AREA] > .01 * mask.size:
        raise UncertainMove('New mark is far too large; something else entered the view.')
    return centroids[blobs[0]]


def cross(x, y, arm=0.005):
    return [[(x - arm, y), (x + arm, y)], [(x, y - arm), (x, y + arm)]]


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


def check_reach(cal, targets):
    """Refuse poses near the base axis, where straight-line moves hit singularities."""
    lo, hi = cal['min_reach'], cal['max_reach']
    park = math.hypot(*cal['park'][:2])
    if park < lo:
        raise RuntimeError(f'Park pose is {park:.2f} m from the base axis; Cartesian moves need at least {lo} m. '
                           'Record a park pose farther out (to the side of the board, out of camera view, '
                           'about 15-25 cm above the table), using --repark.')
    for x, y in targets:
        if not lo <= math.hypot(x, y) <= hi:
            raise RuntimeError(f'Cross at ({x:.3f}, {y:.3f}) m is outside the {lo}-{hi} m reach band. '
                               'Move the board centre farther from the base or use a smaller --area.')


def run(args, cal, camera, pen_factory):
    cx, cy = cal['touch'][:2]
    half = args.area / 2
    targets = np.array([(cx + dx, cy + dy) for dx in (half, 0, -half) for dy in (half, 0, -half)])
    check_reach(cal, targets)
    pixels = []
    for i, (x, y) in enumerate(targets, 1):
        print(f'  cross {i}/9: moving to park pose')
        with pen_factory() as pen:
            pen.move(cal['park'], cal['travel_speed'])
        before = capture(camera)
        print(f'  cross {i}/9: drawing at robot ({x:.3f}, {y:.3f}) m')
        with pen_factory() as pen:
            for pose, speed in stroke_poses(cross(x, y), cal):
                pen.move(pose, speed)
        pixel = find_new_mark(before, capture(camera))
        print(f'  mark {i}/9 at robot ({x:.3f}, {y:.3f}) m -> pixel ({pixel[0]:.1f}, {pixel[1]:.1f})')
        pixels.append(pixel)
    pixels = np.array(pixels)
    h = fit_homography(pixels, targets)
    rms = float(np.sqrt(np.mean(np.sum((apply_homography(h, pixels) - targets) ** 2, axis=1)))) * 1000
    print(f'Pixel-to-robot RMS error: {rms:.2f} mm')
    if rms > args.max_error_mm:
        raise RuntimeError(f'Error above {args.max_error_mm} mm; check focus, lighting and that the paper did not move.')
    cal.update(image_to_robot=h.tolist(), reach_area=targets.tolist(), rms_error_mm=rms)
    return cal


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ip', default='192.168.1.10')
    parser.add_argument('-u', '--username', default='admin')
    parser.add_argument('-p', '--password', default='admin')
    parser.add_argument('--timeout', type=float, default=60)
    parser.add_argument('--camera-index', type=int, default=0)
    parser.add_argument('--output', default='robot-camera.json')
    parser.add_argument('--area', type=float, default=0.22, help='side of the calibration pattern in metres')
    parser.add_argument('--board-size', type=float, default=0.15, help='side of the drawn board in metres')
    parser.add_argument('--board-yaw', type=float, default=0.0, help='board rotation in degrees')
    parser.add_argument('--max-error-mm', type=float, default=3.0)
    parser.add_argument('--reuse', action='store_true', help='keep touch and park poses from --output')
    parser.add_argument('--repark', action='store_true', help='keep the touch pose from --output, record a new park pose')
    args = parser.parse_args()
    if args.board_size >= args.area:
        parser.error('--board-size must be smaller than --area so the board stays inside the calibrated region')

    if args.reuse or args.repark:
        old = json.loads(Path(args.output).read_text())
        cal = {**DEFAULTS, **{k: old[k] for k in ('touch', 'park')}}
        if args.repark:
            cal['park'] = read_pose(args, 'Jog the arm to a new park pose: out of camera view, '
                                          'at least 25 cm from the base axis. Press Enter.')
            Path(args.output).write_text(json.dumps({'touch': cal['touch'], 'park': cal['park']}, indent=2) + '\n')
    else:
        print(__doc__)
        cal = dict(DEFAULTS)
        cal['touch'] = read_pose(args, 'Step 1: marker tip touching the paper at the board centre? Press Enter.')
        cal['park'] = read_pose(args, 'Step 2: arm parked fully out of the camera view? Press Enter.')
        # Save the poses now so a failed run can be retried with --reuse.
        Path(args.output).write_text(json.dumps({'touch': cal['touch'], 'park': cal['park']}, indent=2) + '\n')
        print(f'  saved touch and park poses to {args.output}')
    cal['board'] = {'centre': cal['touch'][:2], 'size': args.board_size, 'yaw': args.board_yaw}

    print('Before continuing: release control in the Kinova web app (or close its tab) and '
          'disconnect any joystick. Only this script may control the arm.')
    if input('The arm will draw nine crosses. Workspace clear and E-stop ready? Type YES: ').strip() != 'YES':
        print('Cancelled; the robot was not moved.')
        return 1
    camera = BoardCamera(args.camera_index)
    try:
        frame = camera.frame()
        cal['resolution'] = [frame.shape[1], frame.shape[0]]
        run(args, cal, camera, lambda: KortexPen(args))
        corners = image_corners(cal)
        w, h = cal['resolution']
        if np.any(corners < 0) or np.any(corners[:, 0] >= w) or np.any(corners[:, 1] >= h):
            raise RuntimeError('The board would not be fully visible to the camera; move the board centre or camera.')
    except (UncertainMove, RuntimeError) as error:
        print(f'Calibration failed: {error}', file=sys.stderr)
        return 1
    finally:
        camera.close()
    Path(args.output).write_text(json.dumps(cal, indent=2) + '\n')
    print(f'Saved {args.output}. Erase the crosses (or use a fresh sheet at the same height) before playing.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
