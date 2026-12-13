"""Observed OptiTrack frames must reach terrain IK and the local UDP stream."""

import json
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import warp as wp

from app.optitrack_converter import (
    MocapFrame,
    OptiTrackConverterApp,
    OptiTrackPoseAdapter,
    RealtimeNewtonRetargeter,
    RetargetUdpPublisher,
    UnixJsonFrameReceiver,
    _build_retarget_joint_names,
)
from soma_retargeter.assets.bvh import load_bvh
from soma_retargeter.terrain import StairTerrain, StairTerrainConfig


def _step_app(receiver, pose_adapter, retargeter, publisher=None):
    """Use the production stream step without creating a GL window/thread."""
    app = OptiTrackConverterApp.__new__(OptiTrackConverterApp)
    app.receiver = receiver
    app.pose_adapter = pose_adapter
    app.retargeter = retargeter
    app.retarget_udp = publisher
    app.frame_dt = 1.0 / 50.0
    app.time = 0.0
    app.source_sample_time = 0.0
    app.last_frame_time = 0.0
    app.last_source_stamp_ns = None
    app.stream_reset_gap = 1.0
    app.frame_count = 0
    app.latest_source_frame = None
    app.last_step_profile = {}
    app._shared_lock = threading.Lock()
    app._latest_retarget_q = None
    app._latest_retarget_frame_count = 0
    app._visual_frame_count = 0
    return app


class OptiTrackStreamTests(unittest.TestCase):
    def test_only_new_observations_solve_and_the_observed_interval_reaches_terrain_ik(self):
        first = MocapFrame(["Hips"], [[0, 0, 1]], [[0, 0, 0, 1]], {"sec": 0, "nanosec": 0})
        second = MocapFrame(["Hips"], [[0.01, 0, 1]], [[0, 0, 0, 1]], {"sec": 0, "nanosec": 0})
        receiver = Mock()
        receiver.latest.side_effect = [(None, 0.0), (first, 10.0), (first, 10.0),
                                       (first, 9.0), (second, 10.04)]
        adapter = Mock()
        retargeter = Mock()
        retargeter.solve.return_value = np.r_[np.zeros(6), 1.0, np.zeros(29)].astype(np.float32)
        publisher = Mock()
        app = _step_app(receiver, adapter, retargeter, publisher)
        for _ in range(5):
            app.step(update_visual_state=False)
        self.assertEqual(retargeter.solve.call_count, 2)
        self.assertEqual(adapter.update.call_count, 2)
        self.assertEqual(publisher.update.call_count, 2)
        self.assertEqual(app.frame_count, 2)
        calls = retargeter.solve.call_args_list
        self.assertAlmostEqual(calls[0].kwargs["dt"], 1 / 50)
        self.assertAlmostEqual(calls[1].kwargs["dt"], 0.04)
        self.assertFalse(calls[1].kwargs["update_visual_state"])
        self.assertEqual(publisher.update.call_args.kwargs["source_stamp"], second.stamp)
        np.testing.assert_array_equal(app._consume_latest_retarget_q(), retargeter.solve.return_value)
        self.assertIsNone(app._consume_latest_retarget_q())

    def test_source_stamps_deduplicate_bridge_repeats_and_remove_arrival_jitter_from_dt(self):
        first = MocapFrame(["Hips"], [[0, 0, 1]], [[0, 0, 0, 1]], {"sec": 20, "nanosec": 100})
        second = MocapFrame(["Hips"], [[0.01, 0, 1]], [[0, 0, 0, 1]],
                            {"sec": 20, "nanosec": 40_000_100})
        receiver, adapter, retargeter = Mock(), Mock(), Mock()
        retargeter.solve.return_value = np.r_[np.zeros(6), 1.0, np.zeros(29)].astype(np.float32)
        receiver.latest.side_effect = [(first, 100.0), (first, 100.01), (second, 100.2)]
        publisher = Mock()
        app = _step_app(receiver, adapter, retargeter, publisher)
        for _ in range(3):
            app.step(update_visual_state=False)
        self.assertEqual(app.frame_count, 2)
        self.assertEqual(adapter.update.call_count, 2)
        self.assertEqual(publisher.update.call_count, 2)
        self.assertAlmostEqual(retargeter.solve.call_args.kwargs["dt"], 0.04)
        sample_times = [call.kwargs["sample_time"] for call in publisher.update.call_args_list]
        self.assertAlmostEqual(sample_times[1] - sample_times[0], 0.04)
        retargeter.reset.assert_not_called()

    def test_source_clock_restart_and_stream_gaps_clear_filter_and_udp_history(self):
        for arrival, stamp in ((10.02, {"sec": 99, "nanosec": 0}),
                               (10.02, {"sec": 102, "nanosec": 0}),
                               (12.0, {"sec": 100, "nanosec": 40_000_000})):
            with self.subTest(arrival=arrival, stamp=stamp):
                first = MocapFrame(["Hips"], [[0, 0, 1]], [[0, 0, 0, 1]],
                                   {"sec": 100, "nanosec": 0})
                resumed = MocapFrame(["Hips"], [[0.01, 0, 1]], [[0, 0, 0, 1]], stamp)
                receiver, adapter, retargeter, publisher = Mock(), Mock(), Mock(), Mock()
                retargeter.solve.return_value = np.r_[np.zeros(6), 1.0, np.zeros(29)].astype(np.float32)
                receiver.latest.side_effect = [(first, 10.0), (resumed, arrival)]
                app = _step_app(receiver, adapter, retargeter, publisher)
                app.step(update_visual_state=False)
                app.step(update_visual_state=False)
                retargeter.reset.assert_called_once_with(reset_placement=False)
                publisher.reset.assert_called_once_with()
                self.assertAlmostEqual(retargeter.solve.call_args.kwargs["dt"], app.frame_dt)
                self.assertEqual(publisher.update.call_args.kwargs["source_stamp"], stamp)
                self.assertEqual(app.frame_count, 2)

    def test_udp_reset_does_not_derive_velocity_across_stream_boundaries(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as consumer:
            consumer.bind(("127.0.0.1", 0))
            consumer.settimeout(2.0)
            publisher = RetargetUdpPublisher("127.0.0.1", consumer.getsockname()[1], queue_size=2)
            try:
                pose = np.array([0, 0, 1, 0, 0, 0, 1, 0.2], dtype=np.float32)
                publisher.update(pose, 1, 0.02, 100.0, {"sec": 100})
                publisher.reset()
                pose[-1] = 1.2
                publisher.update(pose, 1, 0.02, 101.0, {"sec": 101})
                publisher.send(1, "optitrack", "unitree_g1")
                packet = json.loads(consumer.recv(65535))
                self.assertEqual(len(packet["frames"]), 2)
                self.assertEqual(packet["frames"][-1]["dof_vel"], [0.0])
                self.assertTrue(all(frame["source_stamp"] == {"sec": 101} for frame in packet["frames"]))
            finally:
                publisher.close()

    def test_unix_json_frame_drives_real_cpu_terrain_ik_and_udp(self):
        # Isolate and restore Warp's cache setting; no process-wide device or
        # cache override leaks into other tests. Only one real rig is built.
        with tempfile.TemporaryDirectory(prefix="soma-optitrack-test-") as directory:
            with patch.object(wp.config, "kernel_cache_dir", str(Path(directory) / "warp")):
                with wp.ScopedDevice("cpu"):
                    self._check_real_stream(Path(directory))

    def _check_real_stream(self, directory):
        reference = Path(__file__).resolve().parents[1] / "soma_retargeter/configs/ours/g1_set_zero.bvh"
        skeleton, _ = load_bvh(str(reference), source_type="optitrack")
        pose_adapter = OptiTrackPoseAdapter(skeleton)
        terrain = StairTerrain(StairTerrainConfig(
            origin=(-1.0, 0.0, 0.0), step_count=1, step_depth=3.0,
            step_width=4.0, step_height=0.2, body_transition_width=0.1,
        ))
        retargeter = RealtimeNewtonRetargeter(
            skeleton, "optitrack", "unitree_g1", [0.0, 0.0, 0.0],
            terrain=terrain, enable_post_processing=False, frame_dt=1 / 50,
        )
        source = pose_adapter.reference_global
        payload = {
            "body_names": list(skeleton.joint_names),
            "body_pos": source[:, :3].tolist(),
            "body_xyzw": source[:, 3:7].tolist(),
            "stamp": {"sec": 123, "nanosec": 456},
        }
        # Same rig, initial IK state, and current source pose: disable only
        # adaptation to establish the raw-motion result before the socket test.
        instance = pose_adapter.update(MocapFrame(**payload))
        terrain_adapter = retargeter.terrain_adapter
        retargeter.terrain_adapter = None
        flat_q = retargeter.solve(instance, update_visual_state=False)
        flat_targets = retargeter.last_frame_targets.copy()
        retargeter.terrain_adapter = terrain_adapter
        retargeter.reset()

        socket_path = directory / "current-pose.sock"
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(str(socket_path))
            server.listen(1)
            server.settimeout(2.0)
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as consumer:
                consumer.bind(("127.0.0.1", 0))
                consumer.settimeout(2.0)
                root_pos, root_rot, dofs, joints, root = _build_retarget_joint_names(retargeter.pipeline.ik_model)
                publisher = RetargetUdpPublisher(
                    "127.0.0.1", consumer.getsockname()[1], queue_size=2,
                    root_name=root, root_pos_names=root_pos, root_rot_names=root_rot,
                    dof_names=dofs, joint_q_names=joints,
                )
                receiver = UnixJsonFrameReceiver(str(socket_path), reconnect_delay=0.01)
                receiver.start()
                connection = None
                try:
                    connection, _ = server.accept()
                    encoded = (json.dumps(payload) + "\n").encode()
                    midpoint = len(encoded) // 2
                    connection.sendall(encoded[:midpoint])
                    self.assertIsNone(receiver.latest()[0])
                    connection.sendall(encoded[midpoint:])
                    deadline = time.monotonic() + 2.0
                    while receiver.latest()[0] is None and time.monotonic() < deadline:
                        time.sleep(0.005)
                    frame, received_time = receiver.latest()
                    self.assertIsNotNone(frame, "The current JSON-line frame was not received")
                    self.assertEqual(frame.stamp, payload["stamp"])
                    self.assertGreater(received_time, 0.0)

                    app = _step_app(receiver, pose_adapter, retargeter, publisher)
                    with patch.object(retargeter, "solve", wraps=retargeter.solve) as solve:
                        app.step(update_visual_state=False)
                        app.step(update_visual_state=False)
                        self.assertEqual(solve.call_count, 1, "A held source pose must not be solved again")
                    terrain_q = app._latest_retarget_q
                    self.assertTrue(np.isfinite(terrain_q).all())
                    np.testing.assert_allclose(retargeter.last_frame_targets[:, 2] - flat_targets[:, 2],
                                               0.2, atol=1e-5)
                    self.assertGreater(float(terrain_q[2] - flat_q[2]), 0.12)
                    publisher.send(app.frame_count, "optitrack", "unitree_g1")
                    packet = json.loads(consumer.recv(65535))
                    latest = packet["frames"][-1]
                    received_q = latest["root_pos"] + latest["root_rot_xyzw"] + latest["dof_pos"]
                    np.testing.assert_allclose(received_q, terrain_q, atol=1e-7)
                    self.assertEqual(packet["schema"], "soma_retargeter.retarget_udp.v1")
                    self.assertEqual(len(packet["joint_q_names"]), len(terrain_q))
                    self.assertEqual(latest["source_stamp"], payload["stamp"])
                    self.assertEqual(latest["frame_index"], 1)
                    # Stop must wake a receiver blocked on a still-open sender;
                    # a persistent reader would outlive app shutdown/restart.
                    receiver.stop()
                    self.assertFalse(receiver._thread.is_alive())
                finally:
                    if connection is not None:
                        connection.close()
                    receiver.stop()
                    publisher.close()


if __name__ == "__main__":
    unittest.main()
