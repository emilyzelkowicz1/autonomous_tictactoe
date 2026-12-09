import argparse
from functools import lru_cache
import math
from pathlib import Path
import sys
import threading

CELLS = tuple(f"{row}{col}" for row in range(1, 4) for col in range(1, 4))
TOOLS = ("getMarker", "drawBoard", "markerDown")
ERASER = ("pickupEraser", "eraseBoard", "eraserDown")


def movements_for(robot, robot_eraser=True):
    # list of motions the robot needs for a round (drawx11... if it plays X, drawo11... if O)
    tools = TOOLS + ERASER if robot_eraser else TOOLS
    return (*tools, *(f"draw{robot.lower()}{cell}" for cell in CELLS))


def no_notify(event, **data):
    pass


class SimulatedArm:
    def validate(self, names=()):
        pass

    def run(self, name):
        print(f"[simulation] {name}")


class KinovaArm:

    def __init__(self, args):
        self.args = args

    def catalog(self, base):
        
        from kortex_api.autogen.messages import Base_pb2
        kinds = ("action", "sequence") if self.args.kind == "auto" else (self.args.kind,)
        items = []

        for kind in kinds:
            if kind == "action":
                items += [("action", a) for a in base.ReadAllActions(Base_pb2.RequestedActionType()).action_list]
            else:
                items += [("sequence", q) for q in base.ReadAllSequences().sequence_list]

        return items


    @staticmethod
    def resolve(items, name):
        
        for kind in ("action", "sequence"):
            matches = [item for k, item in items if k == kind and item.name == name]

            if len(matches) > 1:
                raise RuntimeError(f"More than one saved {kind} is named {name!r}")

            if matches:
                return kind, matches[0]

        raise RuntimeError(f"No saved action or sequence named {name!r}")

    def connect(self):
        from utilities import DeviceConnection
        return DeviceConnection.createTcpConnection(self.args)



    def validate(self, names):
        from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient

        with self.connect() as router:
            items = self.catalog(BaseClient(router))

        problems = []

        for name in names:
            try:
                kind, _ = self.resolve(items, name)
                print(f"  {name}: saved {kind}")
            except RuntimeError as error:
                problems.append(str(error))

        if problems:
            raise RuntimeError("; ".join(problems))

    def run(self, name):
        from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
        from kortex_api.autogen.messages import Base_pb2
        from run_sequence import run_sequence

        with self.connect() as router:
            base = BaseClient(router)
            kind, item = self.resolve(self.catalog(base), name)

            if kind == "sequence":
                if not run_sequence(base, item, self.args.timeout):
                    raise RuntimeError(f"Movement {name!r} did not complete")

                return

            done = threading.Event()
            result = []


            finished = {Base_pb2.ACTION_END, Base_pb2.ACTION_ABORT}

            if hasattr(Base_pb2, "ACTION_PREPROCESS_ABORT"):
                finished.add(Base_pb2.ACTION_PREPROCESS_ABORT)

            def on_notification(notification):
                event = notification.action_event

                if event != getattr(Base_pb2, "ACTION_FEEDBACK", None):
                    print(f"  {name}: {Base_pb2.ActionEvent.Name(event)}")

                if event in finished:
                    result.append(notification)
                    done.set()


            handle = base.OnNotificationActionTopic(on_notification, Base_pb2.NotificationOptions())
     
            try:     
                print(f"Running {name} ...")   
                base.ExecuteActionFromReference(item.handle)

                if not done.wait(self.args.timeout):
                    raise RuntimeError(f"Movement {name!r} timed out")

                if result[0].action_event != Base_pb2.ACTION_END:
                    raise RuntimeError(f"Movement {name!r} aborted by the arm: {abort_reason(result[0])}")
            except BaseException:
                base.Stop()
                raise
            finally:
                base.Unsubscribe(handle)


def abort_reason(notification):
    
    try:
        from kortex_api.autogen.messages import Errors_pb2

        if notification.abort_details:
            return Errors_pb2.SubErrorCodes.Name(notification.abort_details)
    except Exception:
        pass

    return "no reason given (check the web app for faults, joint limits or protection zones)"


def ask_yes_no(prompt, read=input, write=print):
    while True:
        answer = read(prompt).strip().lower()

        if answer in ("yes", "y"):
            return True

        if answer in ("no", "n"):
            return False
    
        write("Please enter yes or no.")   

#the 8 ways to get 3 in a row (boxes are numbered 0-8)
LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))
MOVE_ORDER = (4, 0, 2, 6, 8, 1, 3, 5, 7)  # try the middle first, then corners, then edges



def outcome(board):
    for a, b, c in LINES:
        if board[a] and board[a] == board[b] == board[c]:
            return board[a]

    return "draw" if all(board) else None


@lru_cache(maxsize=None)
def minimax(board, turn):
    # tries every possible rest of the game, X wants a high score and O wants a low one

    result = outcome(board)

    if result is not None:
        remaining = board.count("")  # winning sooner = better score
        return (1 + remaining) if result == "X" else (-1 - remaining) if result == "O" else 0

    scores = []

    for i in MOVE_ORDER:
        if not board[i]:
            child = board[:i] + (turn,) + board[i + 1:]
            scores.append(minimax(child, "O" if turn == "X" else "X"))

    return max(scores) if turn == "X" else min(scores)


def choose_move(board, player):

    board = tuple(board)

    if outcome(board) is not None:
        raise ValueError("The round has already ended")

    other = "O" if player == "X" else "X"
    pick = max if player == "X" else min
    i = pick((i for i in MOVE_ORDER if not board[i]), key=lambda i: minimax(board[:i] + (player,) + board[i + 1:], other))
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


def play(arm, read=input, write=print, camera=None, robot_eraser=True, notify=no_notify):
    # keeps playing rounds until the player says no, notify() lets the browser UI follow along
    validated = set()

    while ask_yes_no("Do you want to play a round of tic tac toe? (yes/no): ", read, write):
        human = ask_symbol(read, write)
        robot = "O" if human == "X" else "X"

        if robot not in validated:
            arm.validate(movements_for(robot, robot_eraser))
            validated.add(robot)

        write("Clear the board area before continuing; the arm will move.")

        if not ask_yes_no("Is the workspace clear and ready? (yes/no): ", read, write):
            continue

        arm.run("getMarker")
        arm.run("drawBoard")
        board = [""] * 9
        notify("round", human=human, robot=robot)
        notify("board", board=list(board))

        write(f"You are {human}, I am {robot}. X goes first. Boxes: 11 12 13 / 21 22 23 / 31 32 33.")
        turn = "X"


        while outcome(board) is None:
            if turn == robot:
                cell = choose_move(board, robot)
                write(f"I choose {cell}.")
                arm.run(f"draw{robot.lower()}{cell}")
                board[CELLS.index(cell)] = robot
                notify("board", board=list(board), last=cell)
                show_board(board, write)

            else:
                cell = human_turn(board, human, camera, read, write)

                if cell == "done":
                    write("Round ended by the user.")
                    break

                board[CELLS.index(cell)] = human
                notify("board", board=list(board), last=cell)
                show_board(board, write)


                if outcome(board) is None:
                    while not ask_yes_no(f"Are you clear of the workspace for my next {robot}? (yes/no): ", read, write):
                        write("Waiting for the workspace to be clear.")

            turn = "O" if turn == "X" else "X"

        result = outcome(board)
        notify("result", result=result or "ended", robot=robot)

        if result:
            write("The round is a draw." if result == "draw" else
                  f"{result} wins! " + ("I win." if result == robot else "You win."))

        while not ask_yes_no("Ready for me to put the marker away? Clear the workspace (yes/no): ", read, write):
            write("Waiting for the workspace to be clear.")

        arm.run("markerDown")

        if robot_eraser:
            while not ask_yes_no("Are you ready for me to erase the board? Clear the workspace (yes/no): ", read, write):
                write("Waiting until you are ready to erase.")

            for name in ERASER:
                arm.run(name)

            notify("erased")
            write("Board erased.")
        else:
            write("Marker returned. Erase the board by hand before starting another round.")

    write("Goodbye!")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true", help="print movements without connecting to a robot")
    parser.add_argument("--kind", choices=("local", "auto", "action", "sequence"), default="local", help="local uses the JSON exports. Other modes look up movements on the arm.")
    parser.add_argument("--hand-erase", action="store_true", help="skip the robot eraser movements and erase the board by hand")
    parser.add_argument("--robot-eraser", action="store_true", help=argparse.SUPPRESS)  # old option, robot erasing is on by default now
    parser.add_argument("--ui", action="store_true", help="play in a browser window instead of the terminal")
    parser.add_argument("--port", type=int, default=8765, help="local port for --ui (default 8765)")
    parser.add_argument("--camera", action="store_true", help="require the camera (it is used automatically whenever --calibration exists)")
    parser.add_argument("--no-camera", action="store_true", help="type each move instead of using the camera")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--calibration", default="board-camera.json")
    parser.add_argument("--settle", type=float, default=6.0, help="seconds autofocus gets when the camera opens and before every photo (default 6)")
    parser.add_argument("--lock-focus", action="store_true", help="lock camera focus after warm-up, if supported")
    parser.add_argument("--burst", type=int, default=15, help="camera frames averaged into each photo (default 15)")
    parser.add_argument("--focus", type=int, help="fixed manual camera focus value; turns autofocus off")
    parser.add_argument("--exposure", type=int, help="fixed manual camera exposure (default: automatic exposure)")
    parser.add_argument("--plain-camera", action="store_true",
                        help="open the camera with OpenCV defaults only (the older behaviour)")
    parser.add_argument("--ip", default="192.168.1.10")
    parser.add_argument("-u", "--username", default="admin")
    parser.add_argument("-p", "--password", default="admin")
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()


    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a finite positive number")

    camera = None

    try:
        use_camera = not args.no_camera and (args.camera or Path(args.calibration).exists())

        if args.camera and not args.no_camera and not Path(args.calibration).exists():
            raise RuntimeError(f"camera calibration {args.calibration} not found; " "run python3 manual/board_camera.py --calibrate first")

        if use_camera:
            from board_camera import BoardCamera
            print(f"Camera mode: your moves are read by camera {args.camera_index} using {args.calibration}.")
            camera = BoardCamera(args.camera_index, args.calibration, settle=args.settle,
                                 lock_focus=args.lock_focus, burst=args.burst, focus=args.focus, exposure=args.exposure, plain=args.plain_camera)
        else:
            print("Typed mode: you will enter each move's box (no camera"
                  + (" calibration found" if not args.no_camera else "") + ").")

        if args.simulate:
            arm = SimulatedArm()
        elif args.kind == "local":
            if __package__:
                from .local_motion import LocalArm
            else:
                from local_motion import LocalArm

            arm = LocalArm(args)

            if not all(arm.catalog.get(f"drawo{cell}") for cell in CELLS):
                print("This recording supports the robot playing X. Choose O for yourself.")


        else:
            arm = KinovaArm(args)

        robot_eraser = not args.hand_erase

        if args.ui:
            if __package__:
                from .game_ui import run_ui
            else:
                from game_ui import run_ui

            run_ui(lambda read, write, notify, arm: play(arm, read, write, camera, robot_eraser, notify),
                   arm, port=args.port)
        else:
            play(arm, camera=camera, robot_eraser=robot_eraser)

        return 0
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. No automatic cleanup will run; check the arm before restarting.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1

    finally:
        if camera is not None:
            camera.close()


if __name__ == "__main__":
    sys.exit(main())
