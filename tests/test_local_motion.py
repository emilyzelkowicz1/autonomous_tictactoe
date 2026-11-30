import contextlib
import copy
import io
import unittest
from unittest.mock import Mock, patch

from manual import local_motion as motion
from manual import tic_tac_toe as game

try:
    from kortex_api.autogen.messages import Base_pb2 as api
    from google.protobuf.json_format import ParseDict
except ImportError:
    api = None


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.catalog = motion.load_catalog()

    def test_every_required_x_move_has_inline_targets(self):
        for name in game.movements_for("X", robot_eraser=False):
            with self.subTest(name=name):
                self.assertTrue(motion.checked_steps(self.catalog, name))
        with self.assertRaisesRegex(ValueError, "Choose O"):
            motion.LocalArm(None, self.catalog).validate(game.movements_for("O"))

    def test_incomplete_cartesian_target_cannot_default_to_zero(self):
        bad = copy.deepcopy(self.catalog["drawBoard"])
        pose = next(s for s in bad if "reachPose" in s)
        del pose["reachPose"]["targetPose"]["z"]
        with self.assertRaisesRegex(ValueError, "step"):
            motion.checked_steps({"board": bad}, "board")

    def test_manual_erase_round_only_returns_marker(self):
        arm = Mock()
        answers = iter(["yes", "o", "yes", "done", "yes", "no"])
        game.play(arm, lambda _: next(answers), lambda _: None, robot_eraser=False)
        self.assertEqual([call.args[0] for call in arm.run.call_args_list],
                         ["getMarker", "drawBoard", "drawx22", "markerDown"])

    def test_empty_recording_is_not_executable(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            motion.checked_steps(self.catalog, "Test Move")


@unittest.skipIf(api is None, "Kortex SDK required for protobuf and replay tests")
class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.catalog = motion.load_catalog()
        self.base = Mock(spec=["GetActuatorCount", "ExecuteAction", "Stop",
                               "OnNotificationActionTopic", "Unsubscribe"])
        self.base.GetActuatorCount.return_value.count = 6

    def send_event(self, action, event_type, wrong_id=False):
        event = api.ActionNotification()
        event.handle.identifier = action.handle.identifier + int(wrong_id)
        event.action_event = event_type
        callback = self.base.OnNotificationActionTopic.call_args.args[0]
        callback(event)

    def replay(self, actions, timeout=30):
        with contextlib.redirect_stdout(io.StringIO()):
            motion.replay(self.base, "test", actions, timeout)

    def test_all_exported_payloads_survive_sdk_conversion(self):
        for name, steps in self.catalog.items():
            if not steps:
                continue
            compiled = motion.compile_steps(self.catalog, name)
            self.assertEqual(len(steps), len(compiled))
            for raw, message in zip(steps, compiled):
                original = ParseDict(raw, api.Action())
                field = original.WhichOneof("action_parameters")
                self.assertEqual(getattr(message, field), getattr(original, field))
                self.assertEqual(message.handle.action_type, original.handle.action_type)
                self.assertEqual(message.handle.identifier, 0)

    def test_marker_steps_wait_for_matching_end_and_keep_delays(self):
        actions = motion.compile_steps(self.catalog, "getMarker")
        actual = []

        def execute(action):
            actual.append(action.WhichOneof("action_parameters"))
            self.send_event(action, api.ACTION_ABORT, wrong_id=True)
            self.send_event(action, api.ACTION_END)

        self.base.ExecuteAction.side_effect = execute
        def delay(duration):
            self.assertEqual(duration, 1)
            actual.append("delay")

        with patch.object(motion.time, "sleep", side_effect=delay):
            self.replay(actions)
        self.assertEqual(actual, [a.WhichOneof("action_parameters") for a in actions])
        self.base.Stop.assert_not_called()

    def test_timeout_abort_and_interrupt_each_stop_before_next_task(self):
        actions = motion.compile_steps(self.catalog, "drawBoard")
        for cause in ("timeout", "abort", "interrupt"):
            with self.subTest(cause=cause):
                self.base.reset_mock()

                def execute(action):
                    if cause == "abort":
                        self.send_event(action, api.ACTION_PREPROCESS_ABORT)
                    elif cause == "interrupt":
                        raise KeyboardInterrupt
                    else:
                        self.send_event(action, api.ACTION_END, wrong_id=True)

                self.base.ExecuteAction.side_effect = execute
                expected = KeyboardInterrupt if cause == "interrupt" else RuntimeError
                with self.assertRaises(expected):
                    self.replay(actions, 0.05 if cause == "timeout" else 5)
                self.base.Stop.assert_called_once()
                self.base.Unsubscribe.assert_called_once()
                self.base.ExecuteAction.assert_called_once()

    def test_actuator_count_mismatch_before_first_command(self):
        self.base.GetActuatorCount.return_value.count = 7
        with self.assertRaisesRegex(ValueError, "reports 7"):
            self.replay(motion.compile_steps(self.catalog, "drawBoard"))
        self.base.ExecuteAction.assert_not_called()
