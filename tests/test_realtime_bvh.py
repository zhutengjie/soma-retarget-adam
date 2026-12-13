"""Causality, placement, and clip-boundary contracts for realtime playback."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from app.bvh_to_csv_converter import BVHStreamApp
from soma_retargeter.realtime_motion import CausalMotionPlacement


class RealtimeBVHTests(unittest.TestCase):
    def test_fractional_playback_uses_only_current_source_frame(self):
        app = BVHStreamApp.__new__(BVHStreamApp)
        frame = np.zeros((3, 7), dtype=np.float32)
        frame[:, 6] = 1.0
        app.animation = SimpleNamespace(
            sample_rate=30.0, num_frames=20,
            sample=Mock(side_effect=AssertionError("Future-frame interpolation is forbidden")),
            get_local_transforms=Mock(return_value=frame),
        )
        app.motion_time = 1.5 / 30.0
        app.motion_tick = 6
        app.last_source_frame_index = None
        app.frame_dt = 1.0 / 120.0
        app.time = 0.0
        app.frame_count = 0
        app.source_instance = Mock()
        app.retargeter = Mock()
        app.retarget_udp = None
        app.step()
        app.animation.get_local_transforms.assert_called_once_with(1)
        app.animation.sample.assert_not_called()
        app.retargeter.solve.assert_called_once_with(
            app.source_instance, dt=app.frame_dt, new_sample=True, sample_dt=1.0/30.0,
        )
        self.assertEqual(app.frame_count, 1)

    def test_source_samples_do_not_repeat_or_skip_from_float_drift(self):
        app = BVHStreamApp.__new__(BVHStreamApp)
        frame = np.zeros((3, 7), dtype=np.float32)
        frame[:, 6] = 1.0
        app.animation = SimpleNamespace(sample_rate=120.0, num_frames=776,
                                        get_local_transforms=Mock(return_value=frame))
        app.motion_time = app.time = 0.0
        app.motion_tick = app.frame_count = 0
        app.last_source_frame_index = None
        app.frame_dt = 1.0/120.0
        app.source_instance = Mock()
        app.retargeter = Mock()
        app.retarget_udp = None
        for _ in range(776):
            app.step()
        self.assertEqual(
            [call.args[0] for call in app.animation.get_local_transforms.call_args_list], list(range(776)),
        )

    def test_single_clip_loop_resets_temporal_state(self):
        app = BVHStreamApp.__new__(BVHStreamApp)
        app.current_motion_index = 0
        app.motion_files = ["walk.bvh"]
        app.motion_time = 5.0
        app.advance_after_render = True
        app.retargeter = Mock()
        app.retarget_udp = Mock()
        app._advance_motion()
        app.retargeter.reset.assert_called_once_with()
        app.retarget_udp.reset.assert_called_once_with()
        self.assertEqual(app.motion_time, 0.0)
        self.assertEqual(app.motion_tick, 0)
        self.assertIsNone(app.last_source_frame_index)
        self.assertFalse(app.advance_after_render)

    def test_motion_placement_preserves_lift_and_rotates_trajectory(self):
        placement = CausalMotionPlacement(
            ["Hips", "LeftFoot"],
            {"yaw_degrees": 90.0, "origin": [0.2, 0.1, 0.0]},
        )
        first = np.array([[3, 4, 0.8, 0, 0, 0, 1], [3, 4.1, 0.1, 0, 0, 0, 1]], dtype=np.float32)
        positioned = placement.adjust(first)
        np.testing.assert_allclose(positioned[0, :3], [0.2, 0.1, 0.8], atol=1e-6)
        np.testing.assert_allclose(positioned[:, 5:7], np.full((2, 2), 2**-0.5), atol=1e-6)
        second = first.copy()
        second[:, 1] -= 0.3
        second[1, 2] += 0.04
        moved = placement.adjust(second)
        np.testing.assert_allclose(moved[0, :3], [0.5, 0.1, 0.8], atol=1e-6)
        self.assertAlmostEqual(float(moved[1, 2]), 0.14, places=6)
        placement.reset()
        np.testing.assert_array_equal(placement.adjust(first), positioned)


if __name__ == "__main__":
    unittest.main()
