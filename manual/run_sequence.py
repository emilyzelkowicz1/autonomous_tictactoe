"""Inspect or replay a movement from the local Kinova JSON exports."""

import argparse
import json
import math
import sys
import threading

if __package__:
    from .local_motion import LocalArm, checked_steps, load_catalog
else:
    from local_motion import LocalArm, checked_steps, load_catalog


def sequence_event_name(notification):
    """Return the sequence event enum name without depending on its field name."""
    for field, value in notification.ListFields():
        if field.enum_type is not None:
            enum_value = field.enum_type.values_by_number.get(value)
            if enum_value is not None:
                return enum_value.name
    return "UNKNOWN_SEQUENCE_EVENT"


def run_sequence(base, sequence, timeout):
    from kortex_api.autogen.messages import Base_pb2
    finished = threading.Event()
    result = {"event": None}

    def on_sequence_notification(notification):
        event_name = sequence_event_name(notification)
        print("Sequence event: {}".format(event_name))

        # Kortex versions use slightly different enum prefixes.  Matching the
        # meaningful suffix keeps this compatible with those versions.
        # A sequence is made of tasks, each reporting SEQUENCE_TASK_COMPLETED. Only the
        # sequence-level event means the whole sequence has finished.
        if ("COMPLETED" in event_name or "ABORTED" in event_name) and "TASK" not in event_name:
            result["event"] = event_name
            finished.set()

    notification_handle = base.OnNotificationSequenceInfoTopic(
        on_sequence_notification, Base_pb2.NotificationOptions()
    )
    try:
        print("Playing sequence {!r} ...".format(sequence.name))
        base.PlaySequence(sequence.handle)

        try:
            if not finished.wait(timeout):
                print("Timed out after {} seconds; stopping the sequence.".format(timeout))
                base.StopSequence()
                return False
        except KeyboardInterrupt:
            print("\nStopping the sequence ...", file=sys.stderr)
            base.StopSequence()
            raise

        if "ABORTED" in result["event"]:
            print("Sequence was aborted by the robot.")
            return False

        print("Sequence completed successfully.")
        return True
    finally:
        base.Unsubscribe(notification_handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", nargs="?", default="Test", help="local movement name")
    parser.add_argument("--ip", default="192.168.1.10")
    parser.add_argument("-u", "--username", default="admin")
    parser.add_argument("-p", "--password", default="admin")
    parser.add_argument("--timeout", type=float, default=300, help="seconds for the entire movement")
    parser.add_argument("--list", action="store_true", help="list local movement names and task counts")
    parser.add_argument("--dry-run", action="store_true", help="print each recorded target offline")
    parser.add_argument("-y", "--yes", action="store_true", help="skip the movement confirmation")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a finite positive number")
    try:
        catalog = load_catalog()
        if args.list:
            for name, tasks in catalog.items():
                print(f"{name}: {len(tasks)}")
            return 0
        matches = [name for name in catalog if name.casefold() == args.sequence.casefold()]
        if len(matches) != 1:
            parser.error(f"Expected one local movement named {args.sequence!r}. Use --list for names.")
        name = matches[0]
        if args.dry_run:
            for i, (kind, action) in enumerate(checked_steps(catalog, name), 1):
                print(f"{i:02} {action['name']} | {kind} {json.dumps(action[kind])}")
            return 0
        arm = LocalArm(args, catalog)
        arm.validate([name])
        if not args.yes:
            answer = input(f"Clear the workspace for {name}, keep the E-stop ready, then type YES: ")
            if answer.strip() != "YES":
                print("Cancelled.")
                return 1
        arm.run(name)
        return 0
    except (KeyboardInterrupt, EOFError):
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Could not run the movement: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
