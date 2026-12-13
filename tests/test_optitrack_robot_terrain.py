"""Independent robot feedback must update live IK even on held mocap poses."""

import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from app.optitrack_converter import MocapFrame, OptiTrackConverterApp


def _app():
    app = OptiTrackConverterApp.__new__(OptiTrackConverterApp)
    app.receiver = Mock()
    app.robot_terrain_receiver = Mock()
    app.pose_adapter = Mock()
    app.retargeter = Mock()
    app.retargeter.terrain_adapter.status = {"state": "active"}
    app.retargeter.terrain_adapter.debug_points.return_value = np.zeros((2, 3), np.float32)
    app.retargeter.solve.return_value = np.r_[np.zeros(6), 1., np.zeros(29)].astype(np.float32)
    app.retarget_udp = Mock()
    app.frame_dt = 1 / 50
    app.time = 0.
    app.source_sample_time = 0.
    app.stream_reset_gap = 1.
    app.last_frame_time = 0.
    app.last_source_stamp_ns = None
    app.latest_source_frame = None
    app._robot_source_instance = None
    app._last_robot_solve_time = None
    app.frame_count = 0
    app._shared_lock = threading.Lock()
    return app


class OptiTrackRobotTerrainTests(unittest.TestCase):
    def test_map_only_updates_solve_with_held_pose_and_independent_output_clock(self):
        app = _app()
        frame = MocapFrame(["Hips"], [[0, 0, 1]], [[0, 0, 0, 1]], {"sec": 20, "nanosec": 0})
        app.receiver.latest.side_effect = [(frame, 10.), (frame, 10.01), (frame, 10.02)]
        snapshots = [object(), object(), object()]
        app.robot_terrain_receiver.latest.side_effect = snapshots
        with patch("app.optitrack_converter.time.monotonic", side_effect=[10., 10.02, 10.04]):
            for _ in snapshots:
                app.step(update_visual_state=False)
        self.assertEqual(app.pose_adapter.update.call_count, 1)
        self.assertEqual(app.retargeter.solve.call_count, 3)
        self.assertEqual(app.retarget_udp.update.call_count, 3)
        self.assertEqual(app.frame_count, 3)
        calls = app.retargeter.solve.call_args_list
        self.assertEqual([c.kwargs["new_sample"] for c in calls], [True, False, False])
        self.assertAlmostEqual(calls[2].kwargs["dt"], .02)
        outputs = app.retarget_udp.update.call_args_list
        self.assertEqual([c.kwargs["frame_index"] for c in outputs], [1, 2, 3])
        self.assertEqual([c.kwargs["sample_time"] for c in outputs], [10., 10.02, 10.04])
        self.assertTrue(all(c.kwargs["source_stamp"] == frame.stamp for c in outputs))
        self.assertEqual(
            [c.args[0] for c in app.retargeter.terrain_adapter.set_snapshot.call_args_list], snapshots,
        )

    def test_source_interval_remains_distinct_from_solve_interval(self):
        app = _app()
        first = MocapFrame(["Hips"], [[0, 0, 1]], [[0, 0, 0, 1]], {"sec": 20, "nanosec": 0})
        second = MocapFrame(["Hips"], [[.01, 0, 1]], [[0, 0, 0, 1]],
                            {"sec": 20, "nanosec": 40_000_000})
        app.receiver.latest.side_effect = [(first, 10.), (first, 10.01), (second, 10.03)]
        with patch("app.optitrack_converter.time.monotonic", side_effect=[10., 10.02, 10.04]):
            for _ in range(3):
                app.step(update_visual_state=False)
        call = app.retargeter.solve.call_args
        self.assertTrue(call.kwargs["new_sample"])
        self.assertAlmostEqual(call.kwargs["sample_dt"], .04)
        self.assertAlmostEqual(call.kwargs["dt"], .02)

    def test_no_motion_is_invented_before_first_observation(self):
        app = _app()
        app.receiver.latest.return_value = (None, 0.)
        app.step(update_visual_state=False)
        app.retargeter.solve.assert_not_called()
        app.retarget_udp.update.assert_not_called()

    def test_source_restart_resets_filters_and_output_velocity_history(self):
        app = _app()
        first = MocapFrame(["Hips"], [[0, 0, 1]], [[0, 0, 0, 1]], {"sec": 20, "nanosec": 0})
        resumed = MocapFrame(["Hips"], [[0, 0, 1]], [[0, 0, 0, 1]], {"sec": 1, "nanosec": 0})
        app.receiver.latest.side_effect = [(first, 10.), (resumed, 10.02)]
        with patch("app.optitrack_converter.time.monotonic", side_effect=[10., 10.02]):
            app.step(update_visual_state=False)
            app.step(update_visual_state=False)
        app.retargeter.reset.assert_called_once_with(reset_placement=False)
        app.retarget_udp.reset.assert_called_once_with()
        self.assertAlmostEqual(app.retargeter.solve.call_args.kwargs["sample_dt"], .02)


if __name__ == "__main__":
    unittest.main()
