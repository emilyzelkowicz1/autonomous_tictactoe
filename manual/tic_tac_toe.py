"""Perfect-play tic-tac-toe planner. No robot motion is executed here.

Board: nine entries, row-major, X/O/space (empty). X plays first.
get_robot_move returns a proposed move; commit it only after motion succeeds.
"""
from functools import lru_cache

EMPTY = " "
WIN_LINES = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),
    (0, 3, 6), (1, 4, 7), (2, 5, 8),
    (0, 4, 8), (2, 4, 6),
)
# Prefer the center, then corners, then edges when scores are tied.
MOVE_ORDER = (4, 0, 2, 6, 8, 1, 3, 5, 7)


def get_winner(board):
    """Return X, O, or None."""
    for a, b, c in WIN_LINES:
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return board[a]
    return None


def game_status(board):
    winner = get_winner(board)
    if winner:
        return winner + "_wins"
    return "draw" if EMPTY not in board else "in_progress"


def other(symbol):
    return "O" if symbol == "X" else "X"


def place(board, index, symbol):
    return board[:index] + (symbol,) + board[index + 1:]


@lru_cache(maxsize=None)
def is_reachable(board):
    """Check that the board could arise in a legal game that stops on a win."""
    x, o = board.count("X"), board.count("O")
    if not (x == o or x == o + 1):
        return False
    if x == o == 0:
        return True
    last = "X" if x > o else "O"
    for i, cell in enumerate(board):
        if cell == last:
            previous = place(board, i, EMPTY)
            if get_winner(previous) is None and is_reachable(previous):
                return True
    return False


def validate_board(board):
    board = tuple(board)
    if len(board) != 9 or any(cell not in ("X", "O", EMPTY) for cell in board):
        raise ValueError("Board must contain nine X, O or space entries.")
    if not is_reachable(board):
        raise ValueError("Board is not reachable in a legal game.")
    return board


@lru_cache(maxsize=None)
def minimax(board, turn, robot_symbol):
    """Return a score from the robot's perspective."""
    winner = get_winner(board)
    # More empty squares means an earlier win (or earlier loss).
    if winner == robot_symbol:
        return 10 + board.count(EMPTY)
    if winner is not None:
        return -10 - board.count(EMPTY)
    if EMPTY not in board:
        return 0
    scores = [
        minimax(place(board, i, turn), other(turn), robot_symbol)
        for i in MOVE_ORDER if board[i] == EMPTY
    ]
    return max(scores) if turn == robot_symbol else min(scores)


def get_robot_move(board, robot_symbol):
    """Return one proposed move as a dict, or None if the game is over.

    Raises ValueError for an invalid board, symbol or out-of-turn call.
    Does not mutate the supplied board or execute a movement sequence.
    """
    if robot_symbol not in ("X", "O"):
        raise ValueError("Robot symbol must be X or O.")
    board = validate_board(board)
    if game_status(board) != "in_progress":
        return None
    turn = "X" if board.count("X") == board.count("O") else "O"
    if turn != robot_symbol:
        raise ValueError("It is not the robot's turn.")

    best_index = max(
        (i for i in MOVE_ORDER if board[i] == EMPTY),
        key=lambda i: minimax(place(board, i, robot_symbol),
                              other(robot_symbol), robot_symbol),
    )
    next_board = place(board, best_index, robot_symbol)
    return {
        "position": best_index + 1,
        "symbol": robot_symbol,
        "sequence": f"draw_{robot_symbol}_{best_index + 1}",
        "board_after": list(next_board),
        "status": game_status(next_board),
    }


def apply_human_move(board, position, human_symbol):
    """Return an updated board after validating one human move (1-9)."""
    board = validate_board(board)
    turn = "X" if board.count("X") == board.count("O") else "O"
    if game_status(board) != "in_progress" or human_symbol != turn:
        raise ValueError("It is not the human's turn, or the game is over.")
    if type(position) is not int or not 1 <= position <= 9:
        raise ValueError("Position must be an integer from 1 to 9.")
    if board[position - 1] != EMPTY:
        raise ValueError("That square is already occupied.")
    return list(place(board, position - 1, human_symbol))


if __name__ == "__main__":
    # Dry-run example: the human plays X in the top-left square.
    board = [EMPTY] * 9
    board = apply_human_move(board, 1, "X")
    print(get_robot_move(board, "O"))
