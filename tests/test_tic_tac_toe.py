import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('game', Path(__file__).resolve().parents[1] / 'manual/tic_tac_toe.py')
game = importlib.util.module_from_spec(spec)
spec.loader.exec_module(game)


class Arm:
    def __init__(self, fail=None):
        self.calls = []
        self.fail = fail

    def validate(self, names=()):
        self.calls.append('validate')
        self.names = tuple(names)

    def run(self, name):
        self.calls.append(name)
        if name == self.fail:
            raise RuntimeError('robot failed')


class GameTests(unittest.TestCase):
    def play(self, answers, arm=None):
        arm = arm or Arm()
        answers = iter(answers)
        game.play(arm, lambda _: next(answers), lambda _: None)
        return arm.calls

    def test_camera_move_reaches_algorithm(self):
        class Camera:
            def baseline(self, read, write, symbol='O'):
                return 'reference'

            def human_move(self, reference, board, read, write, symbol='O'):
                self.last_board = board.copy()
                return '11' if board[0] == '' else 'done'
        camera = Camera()
        arm = Arm()
        answers = iter(['yes', 'o', 'yes', 'yes', 'yes', 'yes', 'no'])
        game.play(arm, lambda _: next(answers), lambda _: None, camera=camera)
        self.assertEqual(camera.last_board[0], 'O')
        self.assertNotIn('drawx11', arm.calls)
        self.assertEqual(arm.calls[-4:], ['markerDown', 'pickupEraser', 'eraseBoard', 'eraserDown'])

    def test_no_does_not_connect(self):
        self.assertEqual(self.play(['maybe', 'no']), [])

    def test_two_rounds_and_invalid_moves(self):
        answers = ['yes', 'o', 'yes', '44', '22', '11', 'yes', '11', 'done', 'yes', 'yes',
                   'yes', 'o', 'yes', 'done', 'yes', 'yes', 'no']
        calls = self.play(answers)
        self.assertEqual(calls.count('drawx22'), 2)
        self.assertEqual(calls.count('eraserDown'), 2)
        self.assertNotIn('drawx11', calls)
        self.assertEqual(calls.count('validate'), 1)

    def test_wins_and_blocks(self):
        self.assertEqual(game.choose_x(['X', 'X', '', 'O', 'O', '', '', '', '']), '13')
        self.assertEqual(game.choose_x(['O', 'O', '', '', 'X', '', '', '', 'X']), '13')

    def test_all_human_responses_never_lose_or_overlap(self):
        terminals = []
        def visit(board):
            result = game.outcome(board)
            if result:
                terminals.append(result)
                self.assertNotEqual(result, 'O')
                return
            cell = game.choose_x(board)
            i = game.CELLS.index(cell)
            self.assertEqual(board[i], '')
            next_board = list(board)
            next_board[i] = 'X'
            if game.outcome(next_board):
                visit(next_board)
                return
            for j in range(9):
                if not next_board[j]:
                    child = next_board.copy()
                    child[j] = 'O'
                    visit(child)
        visit([''] * 9)
        self.assertGreater(len(terminals), 0)
        self.assertIn('draw', terminals)
        self.assertIn('X', terminals)

    def test_done_cleans_up(self):
        self.assertEqual(self.play(['yes', 'o', 'yes', 'done', 'yes', 'yes', 'no'])[-4:],
                         ['markerDown', 'pickupEraser', 'eraseBoard', 'eraserDown'])

    def test_failure_stops_further_motion(self):
        arm = Arm('drawx22')
        with self.assertRaises(RuntimeError):
            self.play(['yes', 'o', 'yes', '11'], arm)
        self.assertEqual(arm.calls[-1], 'drawx22')
        self.assertNotIn('pickupEraser', arm.calls)

    def test_erase_waits_for_ready(self):
        prompts = []
        answers = iter(['yes', 'o', 'yes', 'done', 'yes', 'no', 'yes', 'no'])
        arm = Arm()
        def read(prompt):
            prompts.append((prompt, list(arm.calls)))
            return next(answers)
        game.play(arm, read, lambda _: None)
        erase_prompts = [calls for prompt, calls in prompts if 'erase the board' in prompt]
        self.assertEqual(len(erase_prompts), 2)
        self.assertEqual(erase_prompts[0][-1], 'markerDown')
        self.assertNotIn('pickupEraser', erase_prompts[1])
        self.assertEqual(arm.calls[-3:], ['pickupEraser', 'eraseBoard', 'eraserDown'])

    def test_hand_erase_skips_eraser(self):
        arm = Arm()
        answers = iter(['yes', 'o', 'yes', 'done', 'yes', 'no'])
        game.play(arm, lambda _: next(answers), lambda _: None, robot_eraser=False)
        self.assertEqual(arm.calls[-1], 'markerDown')
        self.assertNotIn('pickupEraser', arm.names)

    def test_declining_clearance_does_not_move(self):
        self.assertEqual(self.play(['yes', 'o', 'no', 'no']), ['validate'])


class ResolveTests(unittest.TestCase):
    class Item:
        def __init__(self, name):
            self.name = name

    def test_action_preferred_over_sequence_with_same_name(self):
        action, sequence = self.Item('getMarker'), self.Item('getMarker')
        items = [('action', action), ('sequence', sequence)]
        self.assertEqual(game.KinovaArm.resolve(items, 'getMarker'), ('action', action))

    def test_sequence_used_when_no_action(self):
        sequence = self.Item('drawBoard')
        items = [('action', self.Item('getMarker')), ('sequence', sequence)]
        self.assertEqual(game.KinovaArm.resolve(items, 'drawBoard'), ('sequence', sequence))

    def test_missing_or_duplicate_rejected(self):
        items = [('action', self.Item('drawx11')), ('action', self.Item('drawx11'))]
        with self.assertRaisesRegex(RuntimeError, 'More than one'):
            game.KinovaArm.resolve(items, 'drawx11')
        with self.assertRaisesRegex(RuntimeError, 'No saved'):
            game.KinovaArm.resolve(items, 'drawo11')


class SymbolTests(unittest.TestCase):
    def test_person_x_goes_first_and_robot_draws_o(self):
        arm = Arm()
        answers = iter(['yes', 'maybe', 'x', 'yes', '11', 'yes', 'done', 'yes', 'yes', 'no'])
        game.play(arm, lambda _: next(answers), lambda _: None)
        self.assertIn('drawo22', arm.names)
        self.assertNotIn('drawx22', arm.names)
        draws = [c for c in arm.calls if c.startswith('draw') and c != 'drawBoard']
        self.assertEqual(draws, ['drawo22'])  # robot answers the person's corner with the centre

    def test_robot_as_o_never_loses_or_overlaps(self):
        terminals = []

        def visit(board):
            result = game.outcome(board)
            if result:
                terminals.append(result)
                self.assertNotEqual(result, 'X')
                return
            for j in range(9):
                if not board[j]:
                    child = list(board)
                    child[j] = 'X'
                    if game.outcome(child):
                        visit(child)
                        continue
                    cell = game.choose_move(child, 'O')
                    i = game.CELLS.index(cell)
                    self.assertEqual(child[i], '')
                    child[i] = 'O'
                    visit(child)
        visit([''] * 9)
        self.assertIn('draw', terminals)
        self.assertIn('O', terminals)

    def test_o_takes_win_and_blocks(self):
        self.assertEqual(game.choose_move(['O', 'O', '', 'X', 'X', '', 'X', '', ''], 'O'), '13')
        self.assertEqual(game.choose_move(['X', 'X', '', '', 'O', '', '', '', ''], 'O'), '13')

    def test_movements_for_each_symbol(self):
        self.assertIn('drawx33', game.movements_for('X'))
        self.assertIn('drawo11', game.movements_for('O'))
        self.assertNotIn('drawx11', game.movements_for('O'))


if __name__ == '__main__':
    unittest.main()
