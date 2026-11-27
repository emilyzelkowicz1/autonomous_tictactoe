"""Minimax tic-tac-toe using saved Kinova movements. The person chooses X or O; X goes first."""

import argparse
from functools import lru_cache
from collections import Counter
import math
import sys
import threading

CELLS = tuple(f"{row}{col}" for row in range(1, 4) for col in range(1, 4))
TOOLS = ("getMarker", "drawBoard", "markerDown", "eraserUp", "eraseBoard", "eraserDown")


def movements_for(robot):
    """Saved movements needed when the robot plays `robot` ("X" uses drawx11..., "O" drawo11...)."""
    return (*TOOLS, *(f"draw{robot.lower()}{cell}" for cell in CELLS))


class SimulatedArm:
    def validate(self, names=()):
        pass

    def run(self, name):
        print(f"[simulation] {name}")


class KinovaArm:
    """Open a fresh session per movement so human turns cannot expire it."""

    def __init__(self, args):
        self.args = args

    def catalog(self, base):
        from kortex_api.autogen.messages import Base_pb2
        if self.args.kind == "sequence":
            return list(base.ReadAllSequences().sequence_list)
        return list(base.ReadAllActions(Base_pb2.RequestedActionType()).action_list)

    def connect(self):
        from utilities import DeviceConnection
        return DeviceConnection.createTcpConnection(self.args)

    def validate(self, names):
        from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
        with self.connect() as router:
            counts = Counter(item.name for item in self.catalog(BaseClient(router)))
            invalid = [name for name in names if counts[name] != 1]
            if invalid:
                raise RuntimeError("Expected exactly one saved movement for: " + ", ".join(invalid))

    def run(self, name):
        from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
        from kortex_api.autogen.messages import Base_pb2
        from run_sequence import run_sequence
        with self.connect() as router:
            base = BaseClient(router)
            matches = [item for item in self.catalog(base) if item.name == name]
            if len(matches) != 1:
                raise RuntimeError(f"Expected exactly one saved movement named {name!r}")
            if self.args.kind == "sequence":
                if not run_sequence(base, matches[0], self.args.timeout):
                    raise RuntimeError(f"Movement {name!r} did not complete")
                return
            done = threading.Event()
            result = []

            def on_notification(notification):
                if notification.action_event in (Base_pb2.ACTION_END, Base_pb2.ACTION_ABORT):
                    result.append(notification.action_event)
                    done.set()

            handle = base.OnNotificationActionTopic(on_notification, Base_pb2.NotificationOptions())
            try:
                print(f"Running {name} ...")
                base.ExecuteActionFromReference(matches[0].handle)
                if not done.wait(self.args.timeout):
                    raise RuntimeError(f"Movement {name!r} timed out")
                if result[0] != Base_pb2.ACTION_END:
                    raise RuntimeError(f"Movement {name!r} aborted")
            except BaseException:
                base.Stop()
                raise
            finally:
                base.Unsubscribe(handle)


def ask_yes_no(prompt, read=input, write=print):
    while True:
        answer = read(prompt).strip().lower()
        if answer in ("yes", "y"):
            return True
        if answer in ("no", "n"):
            return False
        write("Please enter yes or no.")


LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7),
         (2, 5, 8), (0, 4, 8), (2, 4, 6))
MOVE_ORDER = (4, 0, 2, 6, 8, 1, 3, 5, 7)


def outcome(board):
    for a, b, c in LINES:
        if board[a] and board[a] == board[b] == board[c]:
            return board[a]
    return "draw" if all(board) else None


@lru_cache(maxsize=None)
def minimax(board, turn):
    result = outcome(board)
    if result is not None:
        remaining = board.count("")
        return (1 + remaining) if result == "X" else (-1 - remaining) if result == "O" else 0
    scores = []
    for i in MOVE_ORDER:
        if not board[i]:
            child = board[:i] + (turn,) + board[i + 1:]
            scores.append(minimax(child, "O" if turn == "X" else "X"))
    return max(scores) if turn == "X" else min(scores)


def choose_move(board, player):
    """Return an empty cell for `player`, preferring faster wins and a central opening.

    Scores are from X's point of view, so X takes the highest and O the lowest.
    """
    board = tuple(board)
    if outcome(board) is not None:
        raise ValueError("The round has already ended")
    other = "O" if player == "X" else "X"
    pick = max if player == "X" else min
    i = pick((i for i in MOVE_ORDER if not board[i]),
             key=lambda i: minimax(board[:i] + (player,) + board[i + 1:], other))
    return CELLS[i]


def choose_x(board):
    return choose_move(board, "X")


def show_board(board, write):
    for row in range(3):
        write(" | ".join(board[i] or CELLS[i] for i in range(row * 3, row * 3 + 3)))


def ask_symbol(read=input, write=print):
    while True:
        answer = read("Do you want to be X or O? X goes first. (x/o): ").strip().upper()
        if answer in ("X", "O"):
            return answer
        write("Please enter X or O.")


def human_turn(board, human, camera, read, write):
    """Get the box where the person drew their mark; returns a cell or 'done'."""
    reference = camera.baseline(read, write, human) if camera else None
    write(f"Once the arm has stopped, draw {human} in an empty box, then move clear.")
    while True:
        cell = (camera.human_move(reference, board, read, write, human) if camera else
                read(f"Where did you draw {human}? Enter row/column, or 'done' to end: ").strip().lower())
        if cell == "done":
            return cell
        if cell not in CELLS:
            write("Enter a row and column from 1 to 3, such as 11 or 23.")
            continue
        if board[CELLS.index(cell)]:
            write(f"That box is occupied. Enter the empty box where you drew {human}.")
            continue
        return cell


def play(arm, read=input, write=print, camera=None):
    """The person picks X or O, X moves first; the robot plays the other symbol."""
    validated = set()
    while ask_yes_no("Do you want to play a round of tic tac toe? (yes/no): ", read, write):
        human = ask_symbol(read, write)
        robot = "O" if human == "X" else "X"
        if robot not in validated:
            arm.validate(movements_for(robot))
            validated.add(robot)
        write("Clear the board area before continuing; the arm will move.")
        if not ask_yes_no("Is the workspace clear and ready? (yes/no): ", read, write):
            continue
        arm.run("getMarker")
        arm.run("drawBoard")
        board = [""] * 9
        write(f"You are {human}, I am {robot}. X goes first. Boxes: 11 12 13 / 21 22 23 / 31 32 33.")
        turn = "X"
        while outcome(board) is None:
            if turn == robot:
                cell = choose_move(board, robot)
                write(f"I choose {cell}.")
                arm.run(f"draw{robot.lower()}{cell}")
                board[CELLS.index(cell)] = robot
                show_board(board, write)
            else:
                cell = human_turn(board, human, camera, read, write)
                if cell == "done":
                    write("Round ended by the user.")
                    break
                board[CELLS.index(cell)] = human
                show_board(board, write)
                if outcome(board) is None:
                    while not ask_yes_no(f"Are you clear of the workspace for my next {robot}? (yes/no): ", read, write):
                        write("Waiting for the workspace to be clear.")
            turn = "O" if turn == "X" else "X"
        result = outcome(board)
        if result:
            write("The round is a draw." if result == "draw" else
                  f"{result} wins! " + ("I win." if result == robot else "You win."))
        # Do not move back into the board area until the human is clear.
        while not ask_yes_no("Ready to put the marker away and erase? Clear the workspace (yes/no): ", read, write):
            write("Waiting for the workspace to be clear.")
        for name in ("markerDown", "eraserUp", "eraseBoard", "eraserDown"):
            arm.run(name)
    write("Goodbye!")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true", help="print movements without connecting to a robot")
    parser.add_argument("--kind", choices=("sequence", "action"), default="sequence",
                        help="type of saved robot movement (default: sequence)")
    parser.add_argument("--camera", action="store_true", help="detect human moves with a calibrated USB camera")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--calibration", default="board-camera.json")
    parser.add_argument("--settle", type=float, default=2.5, help="seconds to let autofocus settle before each photo")
    parser.add_argument("--lock-focus", action="store_true", help="lock camera focus after warm-up, if supported")
    parser.add_argument("--ip", default="192.168.1.10")
    parser.add_argument("-u", "--username", default="admin")
    parser.add_argument("-p", "--password", default="admin")
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a finite positive number")
    camera = None
    try:
        if args.camera:
            from board_camera import BoardCamera
            camera = BoardCamera(args.camera_index, args.calibration, settle=args.settle, lock_focus=args.lock_focus)
        play(SimulatedArm() if args.simulate else KinovaArm(args), camera=camera)
        return 0
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. No automatic cleanup will run; check the arm before restarting.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Stopped: {error}. Check the arm before restarting; no further movements will run.", file=sys.stderr)
        return 1

    finally:
        if camera is not None:
            camera.close()


if __name__ == "__main__":
    sys.exit(main())
