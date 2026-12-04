"""Replay the inline targets in Kinova Web App JSON exports, one task at a time."""

import json
import math
from pathlib import Path
import secrets
import threading
import time

MOTION_DIR = Path(__file__).resolve().parent / "motions"
ACTION_TYPES = {"reachPose": 6, "reachJointAngles": 7, "sendGripperCommand": 33, "delay": 31}
AXES = ("x", "y", "z", "thetaX", "thetaY", "thetaZ")
JOINT_COUNT = 6
GRIPPER_TOLERANCE = 0.01  # recorded gripper positions this far outside [0, 1] are clamped


def load_catalog(directory=MOTION_DIR):
    def read(filename, group, items):
        with (Path(directory) / filename).open(encoding="utf-8-sig") as stream:
            return json.load(stream)[group][items]

    catalog = {}
    for sequence in read("sequence.json", "sequences", "sequence"):
        name, tasks = sequence["name"], sequence["tasks"]
        groups = [task["groupIdentifier"] for task in tasks]
        if groups != sorted(set(groups)):
            raise ValueError(f"{name}: parallel or out-of-order task groups are unsupported")
        if name in catalog:
            raise ValueError(f"Duplicate local movement {name!r}")
        catalog[name] = [task["action"] for task in tasks]

    for pose in read("jointAngles.json", "jointAnglesGroup", "jointAngles"):
        if pose["name"] in catalog:
            raise ValueError(f"Duplicate local movement {pose['name']!r}")
        catalog[pose["name"]] = [pose]
    # Older exports call the eraser pick-up "eraserUp"; the game asks for "pickupEraser".
    if "pickupEraser" not in catalog and "eraserUp" in catalog:
        catalog["pickupEraser"] = catalog["eraserUp"]
    return catalog


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def action_kind(action):
    """Check required targets before proto3 can silently supply zeros for missing fields."""
    kinds = action.keys() - {"name", "applicationData", "handle"}
    if len(kinds) != 1 or not kinds <= ACTION_TYPES.keys():
        raise ValueError(f"Unsupported action fields {sorted(kinds)}")
    kind = next(iter(kinds))
    target = action[kind]
    if kind == "reachPose":
        pose = target["targetPose"]
        if not all(number(pose.get(axis)) for axis in AXES):
            raise ValueError("A Cartesian pose needs six finite position/orientation values")
    elif kind == "reachJointAngles":
        joints = target["jointAngles"]["jointAngles"]
        if (sorted(j["jointIdentifier"] for j in joints) != list(range(JOINT_COUNT))
                or not all(number(j.get("value")) for j in joints)):
            raise ValueError("Expected a finite angle for each of the six joint IDs 0 through 5")
    elif kind == "sendGripperCommand":
        fingers = target["gripper"]["finger"]
        if (target["mode"] != 3 or len(fingers) != 1 or fingers[0]["fingerIdentifier"] != 1
                or not number(fingers[0].get("value"))
                or not -GRIPPER_TOLERANCE <= fingers[0]["value"] <= 1 + GRIPPER_TOLERANCE):
            raise ValueError("Expected a position in [0, 1] for gripper finger 1")
        # Web App exports record "fully open/closed" with float noise such as -0.0001.
        fingers[0]["value"] = min(max(fingers[0]["value"], 0.0), 1.0)
    elif type(target["duration"]) is not int or target["duration"] < 0:
        raise ValueError("Expected a non-negative delay in seconds")
    return kind


def checked_steps(catalog, name):
    if not catalog.get(name):
        raise ValueError(f"Missing or empty local movement {name!r}")
    result = []
    for i, action in enumerate(catalog[name], 1):
        try:
            result.append((action_kind(action), action))
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f"{name}, step {i}: {error}") from error
    return result


def compile_steps(catalog, name):
    from google.protobuf.json_format import ParseDict
    from kortex_api.autogen.messages import Base_pb2

    result = []
    for i, (kind, action) in enumerate(checked_steps(catalog, name), 1):
        try:
            # An export handle belongs to the old robot database. Send the payload by value.
            message = ParseDict({kind: action[kind], "name": action["name"]}, Base_pb2.Action())
            message.handle.action_type = ACTION_TYPES[kind]
            result.append(message)
        except Exception as error:
            raise ValueError(f"{name}, step {i}: invalid Kortex {kind}: {error}") from error
    return result


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("movement deadline expired")
    return seconds


def execute_action(base, action, deadline, api):
    # Individual inline actions have distinct IDs so delayed/unrelated notices cannot advance us.
    action.handle.identifier = secrets.randbelow(0x7ffffffe) + 1
    finished = threading.Event()
    terminal = []

    def on_event(notice):
        if notice.handle.identifier != action.handle.identifier:
            return
        if notice.action_event in (api.ACTION_END, api.ACTION_ABORT, api.ACTION_PREPROCESS_ABORT):
            terminal.append(notice)
            finished.set()

    subscription = base.OnNotificationActionTopic(on_event, api.NotificationOptions())
    try:
        remaining(deadline)
        base.ExecuteAction(action)
        if not finished.wait(remaining(deadline)):
            raise TimeoutError("waiting for the robot to finish the action")
        event = terminal[0]
        if event.action_event != api.ACTION_END:
            raise RuntimeError(f"{api.ActionEvent.Name(event.action_event)} (abort details {event.abort_details})")
    except BaseException as error:
        # Unsubscribe is also a network RPC. Request the stop before waiting on it.
        try:
            base.Stop()
        except Exception as stop_error:
            raise RuntimeError(f"Stop unconfirmed ({stop_error}). Use the E-stop.") from error
        raise
    finally:
        base.Unsubscribe(subscription)


def replay(base, name, actions, timeout):
    from kortex_api.autogen.messages import Base_pb2

    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be finite and positive")
    count = base.GetActuatorCount().count
    if count != JOINT_COUNT:
        raise ValueError(f"The recording is for {JOINT_COUNT} joints, connected arm reports {count}")
    deadline = time.monotonic() + timeout
    for i, action in enumerate(actions, 1):
        label = f"{name} [{i}/{len(actions)}] {action.name}"
        print(label, flush=True)
        try:
            if action.WhichOneof("action_parameters") == "delay":
                duration = action.delay.duration
                if duration > remaining(deadline):
                    raise TimeoutError("recorded delay exceeds time remaining")
                time.sleep(duration)
            else:
                execute_action(base, action, deadline, Base_pb2)
            remaining(deadline)
        except Exception as error:
            raise RuntimeError(f"{label}: {error}") from error


class LocalArm:
    def __init__(self, args, catalog=None):
        self.args = args
        self.catalog = load_catalog() if catalog is None else catalog
        self.prepared = {}

    def validate(self, names):
        missing = [name for name in names if not self.catalog.get(name)]
        if missing:
            hint = " Choose O for yourself so the robot draws X." if "drawo11" in missing else ""
            raise ValueError(f"Missing local movements: {', '.join(missing)}.{hint}")
        for name in names:
            self.prepared[name] = compile_steps(self.catalog, name)

    def run(self, name):
        from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
        if __package__:
            from .utilities import DeviceConnection
        else:
            from utilities import DeviceConnection
        if name not in self.prepared:
            self.validate([name])
        with DeviceConnection.createTcpConnection(self.args) as router:
            replay(BaseClient(router), name, self.prepared[name], self.args.timeout)
