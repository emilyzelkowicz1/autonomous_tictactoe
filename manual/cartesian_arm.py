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
            "draw_speed": 0.03, "max_reach": 0.85, "x_size": 0.6}


ORIENTATION_SPEED = 30.0  # deg/s


def describe(pose):
    x, y, z, tx, ty, tz = pose
    return f"x={x:.3f} y={y:.3f} z={z:.3f} m, theta=({tx:.1f}, {ty:.1f}, {tz:.1f}) deg"


def kortex_error(error):
    """Readable Kortex error code and sub-code, when the exception carries them."""
    try:
        from kortex_api.autogen.messages import Errors_pb2
        code = Errors_pb2.ErrorCodes.Name(error.get_error_code())
        sub = Errors_pb2.SubErrorCodes.Name(error.get_error_sub_code())
        return f"{code} / {sub}"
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
    board = cal["board"]
    return square_corners(board["centre"], board["size"], board.get("yaw", 0.0))


def image_corners(cal):
    """Board corners in camera pixels, for BoardCamera, derived from robot geometry."""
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
            if not inside_convex((x, y), self.hull, 1e-6):
                raise ValueError(f"{name} leaves the calibrated area at ({x:.3f}, {y:.3f}) m")
            if math.hypot(x, y) > self.cal["max_reach"]:
                raise ValueError(f"{name} is beyond the reach limit at ({x:.3f}, {y:.3f}) m")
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
                raise RuntimeError(f"Move to {describe(pose)} aborted by the arm "
                                   "(unreachable pose, joint limit, or protection zone)")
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
