"""Draw the grid and X marks with Cartesian moves computed from calibration.

Replaces the taught drawBoard/drawxRC movements. Picking up and putting away
the marker and eraser stay as saved movements, because the tool docks are fixed.
"""
import json
import math
import threading
from pathlib import Path

import numpy as np

from board_geometry import CELLS, BoardLayout, apply_homography, convex_hull, inside_convex, square_corners

TOOL_MOVEMENTS = ("getMarker", "markerDown", "eraserUp", "eraseBoard", "eraserDown")
DEFAULTS = {"press": 0.002, "travel_height": 0.04, "travel_speed": 0.10,
            "draw_speed": 0.03, "trust_margin": 0.05, "min_reach": 0.25, "max_reach": 0.85, "x_size": 0.6}


ORIENTATION_SPEED = 30.0  # deg/s


def describe(pose):
    x, y, z, tx, ty, tz = pose
    return f"x={x:.3f} y={y:.3f} z={z:.3f} m, theta=({tx:.1f}, {ty:.1f}, {tz:.1f}) deg"


HINTS = {"SESSION_NOT_IN_CONTROL":
         "\nAnother session controls the arm. In the Kinova web app, release control (or close the tab), "
         "disconnect any joystick/gamepad, then retry."}


def abort_reason(notification):
    """The arm's stated reason for aborting an action, if it gives one."""
    try:
        from kortex_api.autogen.messages import Errors_pb2
        code = notification.abort_details
        if code:
            return Errors_pb2.SubErrorCodes.Name(code)
    except Exception:
        pass
    return "no reason given (unreachable pose, joint limit, or protection zone)"


def kortex_error(error):
    """Readable Kortex error code and sub-code, when the exception carries them."""
    try:
        from kortex_api.autogen.messages import Errors_pb2
        code = Errors_pb2.ErrorCodes.Name(error.get_error_code())
        sub = Errors_pb2.SubErrorCodes.Name(error.get_error_sub_code())
        hint = HINTS.get(sub, "")
        return f"{code} / {sub} ({str(error).strip()}){hint}"
    except Exception:
        return str(error) or type(error).__name__


def load_calibration(path):
    data = {**DEFAULTS, **json.loads(Path(path).read_text())}
    for key in ("image_to_robot", "resolution", "touch", "park", "reach_area", "board"):
        if key not in data:
            raise ValueError(f"{path} is missing {key!r}; rerun robot_camera_calibration.py")
    if np.asarray(data["image_to_robot"]).shape != (3, 3):
        raise ValueError("image_to_robot must be a 3x3 matrix")
    if len(data["touch"]) != 6 or len(data["park"]) != 6:
        raise ValueError("touch and park must be six-value poses")
    return data


def board_corners(cal):
    """Board corners in robot XY: clicked on the real board if available, else a square."""
    board = cal["board"]
    if "corners" in board:
        return np.asarray(board["corners"], float)
    return square_corners(board["centre"], board["size"], board.get("yaw", 0.0))


def image_corners(cal):
    """Board corners in camera pixels, for BoardCamera."""
    if "image_corners" in cal["board"]:
        return np.asarray(cal["board"]["image_corners"], float)
    return apply_homography(np.linalg.inv(cal["image_to_robot"]), board_corners(cal))


def stroke_poses(strokes, cal):
    """(pose, speed) list: lift, travel, lower, draw each stroke, then park."""
    x0, y0, z0, *orient = cal["touch"]
    z_draw, z_up = z0 - cal["press"], z0 + cal["travel_height"]
    plan = []
    for stroke in strokes:
        (sx, sy), rest = stroke[0], stroke[1:]
        plan.append(([sx, sy, z_up, *orient], cal["travel_speed"]))
        plan.append(([sx, sy, z_draw, *orient], cal["draw_speed"]))
        plan += [([x, y, z_draw, *orient], cal["draw_speed"]) for x, y in rest]
        ex, ey = stroke[-1]
        plan.append(([ex, ey, z_up, *orient], cal["draw_speed"]))
    plan.append((list(cal["park"]), cal["travel_speed"]))
    return plan


class DrawingPlanner:
    def __init__(self, cal):
        self.cal = cal
        self.layout = BoardLayout(board_corners(cal))
        self.hull = convex_hull(cal["reach_area"])

    def strokes(self, name):
        if name == "drawBoard":
            return self.layout.grid_strokes()
        if name.startswith("drawx") and name[5:] in CELLS:
            return self.layout.x_strokes(name[5:], self.cal["x_size"])
        raise ValueError(f"No computed drawing for {name!r}")

    def plan(self, name):
        strokes = self.strokes(name)
        for x, y in (p for s in strokes for p in s):
            # The camera mapping is only trusted inside the area the arm tapped.
            # Allow a few cm beyond the crosses; the mapping extrapolates well that far.
            if not inside_convex((x, y), self.hull, self.cal["trust_margin"]):
                raise ValueError(f"{name} leaves the calibrated area at ({x:.3f}, {y:.3f}) m")
            if not self.cal["min_reach"] <= math.hypot(x, y) <= self.cal["max_reach"]:
                raise ValueError(f"{name} is outside the {self.cal['min_reach']}-{self.cal['max_reach']} m "
                                 f"reach band at ({x:.3f}, {y:.3f}) m")
        return stroke_poses(strokes, self.cal)


class KortexPen:
    """One Kortex session; each move is a reach_pose action that must end cleanly."""

    def __init__(self, args):
        self.args = args

    def __enter__(self):
        from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
        from kortex_api.autogen.messages import Base_pb2
        from utilities import DeviceConnection
        self.pb = Base_pb2
        self.connection = DeviceConnection.createTcpConnection(self.args)
        self.base = BaseClient(self.connection.__enter__())
        try:
            mode = Base_pb2.ServoingModeInformation()
            mode.servoing_mode = Base_pb2.SINGLE_LEVEL_SERVOING
            self.base.SetServoingMode(mode)
            self.done, self.event = threading.Event(), None

            def notify(n):
                if n.action_event in (Base_pb2.ACTION_END, Base_pb2.ACTION_ABORT):
                    self.event = n.action_event
                    self.abort_reason = abort_reason(n)
                    self.done.set()
            self.handle = self.base.OnNotificationActionTopic(notify, Base_pb2.NotificationOptions())
        except BaseException:
            self.connection.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        try:
            self.base.Unsubscribe(self.handle)
        finally:
            self.connection.__exit__(*exc)

    def pose(self):
        p = self.base.GetMeasuredCartesianPose()
        return [p.x, p.y, p.z, p.theta_x, p.theta_y, p.theta_z]

    def move(self, pose, speed):
        action = self.pb.Action()
        action.name = "tic tac toe move"
        target = action.reach_pose.target_pose
        target.x, target.y, target.z, target.theta_x, target.theta_y, target.theta_z = pose
        # Both limits must be set; a zero orientation speed is an invalid constraint.
        action.reach_pose.constraint.speed.translation = speed
        action.reach_pose.constraint.speed.orientation = ORIENTATION_SPEED
        self.done.clear()
        self.event = None
        try:
            try:
                self.base.ExecuteAction(action)
            except Exception as error:
                raise RuntimeError(f"Arm rejected move to {describe(pose)}: {kortex_error(error)}") from error
            if not self.done.wait(self.args.timeout):
                raise RuntimeError(f"Move to {describe(pose)} timed out")
            if self.event != self.pb.ACTION_END:
                raise RuntimeError(f"Move to {describe(pose)} aborted by the arm: {self.abort_reason}")
        except BaseException:
            try:
                self.base.Stop()
            except Exception:
                pass
            raise


class SimulatedPen:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def move(self, pose, speed):
        x, y, z = pose[:3]
        print(f"[simulation] move to x={x:.3f} y={y:.3f} z={z:.3f} m at {speed:.2f} m/s")


class CartesianArm:
    """Same interface as KinovaArm: run(name) for every movement the game uses."""

    def __init__(self, cal, tools, pen_factory):
        self.planner = DrawingPlanner(cal)
        self.tools = tools
        self.pen_factory = pen_factory

    def validate(self):
        for name in ("drawBoard", *(f"drawx{c}" for c in CELLS)):
            self.planner.plan(name)
        self.tools.validate()

    def run(self, name):
        if name in TOOL_MOVEMENTS:
            return self.tools.run(name)
        plan = self.planner.plan(name)
        print(f"Drawing {name} with {len(plan)} computed moves ...")
        with self.pen_factory() as pen:
            for pose, speed in plan:
                pen.move(pose, speed)


def check_moves(args):
    """Diagnose rejected moves: small reach_pose tests from the arm's current pose."""
    with KortexPen(args) as pen:
        here = pen.pose()
        print(f"Current pose: {describe(here)}")
        up = here[:2] + [here[2] + 0.01] + here[3:]
        tests = [("stay put, no speed limit", here, None),
                 ("stay put, with speed limit", here, 0.03),
                 ("1 cm up, with speed limit", up, 0.03),
                 ("back down, with speed limit", here, 0.03)]
        for label, pose, speed in tests:
            action = pen.pb.Action()
            action.name = "tic tac toe check"
            t = action.reach_pose.target_pose
            t.x, t.y, t.z, t.theta_x, t.theta_y, t.theta_z = pose
            if speed is not None:
                action.reach_pose.constraint.speed.translation = speed
                action.reach_pose.constraint.speed.orientation = ORIENTATION_SPEED
            pen.done.clear()
            pen.event = None
            try:
                pen.base.ExecuteAction(action)
            except Exception as error:
                print(f"FAIL  {label}: {kortex_error(error)}")
                return 1
            if not pen.done.wait(args.timeout):
                pen.base.Stop()
                print(f"FAIL  {label}: timed out")
                return 1
            ok = pen.event == pen.pb.ACTION_END
            print(f"{'OK   ' if ok else 'FAIL '} {label}{'' if ok else ': aborted by the arm'}")
            if not ok:
                return 1
    print("All checks passed: Cartesian moves are accepted.")
    return 0


if __name__ == "__main__":
    import argparse
    import sys
    parser = argparse.ArgumentParser(description="Check that the arm accepts Cartesian moves (moves at most 1 cm up).")
    parser.add_argument("--ip", default="192.168.1.10")
    parser.add_argument("-u", "--username", default="admin")
    parser.add_argument("-p", "--password", default="admin")
    parser.add_argument("--timeout", type=float, default=30)
    cli = parser.parse_args()
    if input("The arm will move 1 cm up and back. Workspace clear, E-stop ready? Type YES: ").strip() != "YES":
        sys.exit(1)
    sys.exit(check_moves(cli))
