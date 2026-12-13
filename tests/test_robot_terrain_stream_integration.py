"""Actual local-map transport -> CPU Newton IK -> UDP, using the live app step."""

import copy
import json
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

from app.optitrack_converter import (
    MocapFrame,
    OptiTrackConverterApp,
    OptiTrackPoseAdapter,
    RealtimeNewtonRetargeter,
    RetargetUdpPublisher,
    _build_retarget_joint_names,
)
from soma_retargeter.assets.bvh import load_bvh
from soma_retargeter.robot_terrain import (
    HEADING_SCHEMA,
    HEIGHTMAP_SCHEMA,
    STATE_SCHEMA,
    RobotTerrainAdapter,
    RobotTerrainReceiver,
)


class _HeldMocap:
    def __init__(self, frame):
        self.frame = frame

    def latest(self):
        return self.frame, 99.0


def _live_step_app(frame, pose_adapter, retargeter, receiver, publisher):
    # The production solve/publication path needs no window, renderer or worker
    # thread. Only presentation setup is skipped; all kinematics are real.
    app = OptiTrackConverterApp.__new__(OptiTrackConverterApp)
    app.receiver = _HeldMocap(frame)
    app.robot_terrain_receiver = receiver
    app.pose_adapter = pose_adapter
    app.retargeter = retargeter
    app.retarget_udp = publisher
    app.frame_dt = 0.02
    app.time = 0.0
    app.source_sample_time = 0.0
    app.stream_reset_gap = 1.0
    app.last_frame_time = 0.0
    app.last_source_stamp_ns = None
    app.latest_source_frame = None
    app._robot_source_instance = None
    app._last_robot_solve_time = None
    app.frame_count = 0
    app._shared_lock = threading.Lock()
    return app


def _map(sequence, *, stepped=False):
    def height(x, y):
        if not stepped:
            return 0.0
        if x >= 0.25:
            return 0.16
        return 0.08 if y > 0.02 and x >= -0.15 else 0.0

    return {
        "schema": HEIGHTMAP_SCHEMA, "session_id": "integration-simulator", "sequence": sequence,
        "stamp_ns": time.monotonic_ns(), "sim_time": sequence * 0.05, "frame": "base_yaw",
        "resolution": 0.05, "width": 41, "height": 33, "origin_xy": [-0.6, -0.8],
        "base_position_world": [10.0, -7.0, 0.8], "base_quaternion_xyzw": [0, 0, 0, 1], "base_yaw": 0.0,
        "heights": [height(-0.6 + x * 0.05, -0.8 + y * 0.05) - 0.8
                    for y in range(33) for x in range(41)],
        # The observed soles remain planted behind the pelvis. Map sampling
        # around the reference feet can therefore encounter a higher surface.
        "feet": {"left": {"position_world": [9.6, -6.88, 0.0], "contact": True},
                 "right": {"position_world": [9.6, -7.12, 0.0], "contact": True}},
        "terrain_geom_names": ["floor", "terrain_step"],
    }


def _state(terrain, *, sequence, shift_x=0.0):
    state = {key: copy.deepcopy(value) for key, value in terrain.items()
             if key in ("session_id", "sim_time", "base_position_world", "base_quaternion_xyzw", "base_yaw", "feet")}
    state.update(schema=STATE_SCHEMA, sequence=sequence, stamp_ns=time.monotonic_ns())
    state["base_position_world"][0] += shift_x
    return state


class RobotTerrainStreamIntegrationTests(unittest.TestCase):
    def test_held_mocap_map_and_state_updates_change_real_ik_and_udp(self):
        with tempfile.TemporaryDirectory(prefix="soma-map-ik-") as directory:
            with patch.object(wp.config, "kernel_cache_dir", str(Path(directory) / "warp")):
                with wp.ScopedDevice("cpu"):
                    self._exercise_live_path(Path(directory))

    def _exercise_live_path(self, directory):
        reference = Path(__file__).resolve().parents[1] / "soma_retargeter/configs/ours/g1_set_zero.bvh"
        skeleton, _ = load_bvh(str(reference), source_type="optitrack")
        pose_adapter = OptiTrackPoseAdapter(skeleton)
        source = pose_adapter.reference_global
        frame = MocapFrame(list(skeleton.joint_names), source[:, :3].tolist(),
                           source[:, 3:].tolist(), {"sec": 123, "nanosec": 456})
        retargeter = RealtimeNewtonRetargeter(
            skeleton, "optitrack", "unitree_g1", [0, 0, 0],
            enable_post_processing=False, frame_dt=0.02,
            motion_config={"origin": [0, 0, 0], "recenter_xy": False},
        )
        self.assertFalse(retargeter.joint_q.device.is_cuda)
        # Compile CPU kernels before sending timestamped live observations.
        retargeter.solve(pose_adapter.update(frame), update_visual_state=False)
        retargeter.reset()
        ages = {"map_max_age": 2.0, "heading_max_age": 2.0, "state_max_age": 2.0}
        adapter = RobotTerrainAdapter(
            retargeter.pipeline.mapped_joints,
            {**ages, "foot_probe_radius": 0.0, "swing_probe_margin": 0.0},
        )
        retargeter.terrain_adapter = adapter
        path = str(directory / "terrain.sock")
        receiver = RobotTerrainReceiver(path, **ages).start()
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as consumer:
                consumer.bind(("127.0.0.1", 0))
                consumer.settimeout(2.0)
                root_pos, root_rot, dofs, joints, root = _build_retarget_joint_names(retargeter.pipeline.ik_model)
                publisher = RetargetUdpPublisher(
                    "127.0.0.1", consumer.getsockname()[1], queue_size=4, fps=50,
                    root_name=root, root_pos_names=root_pos, root_rot_names=root_rot,
                    dof_names=dofs, joint_q_names=joints,
                )
                try:
                    app = _live_step_app(frame, pose_adapter, retargeter, receiver, publisher)

                    def send(message, field):
                        sender.sendto(json.dumps(message, allow_nan=False).encode(), path)
                        deadline = time.monotonic() + 2
                        while time.monotonic() < deadline:
                            latest = getattr(receiver.latest(), field)
                            if latest is not None and latest.sequence == message["sequence"]:
                                return
                            time.sleep(0.002)
                        self.fail(f"Receiver did not accept {field}: {receiver.last_error}")

                    flat_map = _map(1)
                    send(flat_map, "heightmap")
                    send({"schema": HEADING_SCHEMA, "session_id": "integration-sonic", "sequence": 1,
                          "stamp_ns": time.monotonic_ns(), "active": True,
                          "reference_to_world_quaternion_xyzw": [0, 0, 0, 1], "reference_frame_index": 7}, "heading")
                    send(_state(flat_map, sequence=1), "robot_state")
                    results, queries = [], []
                    with patch.object(pose_adapter, "update", wraps=pose_adapter.update) as source_update:
                        for tick in range(3):
                            if tick == 1:
                                send(_map(2, stepped=True), "heightmap")
                            elif tick == 2:
                                # Reuse the exact same stored heightmap. Only
                                # actual pelvis position changes; soles stay put.
                                send(_state(flat_map, sequence=2, shift_x=0.4), "robot_state")
                            with patch("app.optitrack_converter.time.monotonic", return_value=100 + tick * 0.02):
                                app.step(update_visual_state=False)
                            self.assertEqual(adapter.status["state"], "adapting")
                            results.append(app._latest_retarget_q.copy())
                            queries.append(dict(adapter.status["queries_xy"]))
                        self.assertEqual(source_update.call_count, 1)

                    # Both kinds of robot feedback cause actual articulated
                    # joint changes despite an unchanged source frame/stamp.
                    self.assertGreater(float(np.max(np.abs(results[1][7:] - results[0][7:]))), 0.02)
                    self.assertGreater(float(np.max(np.abs(results[2][7:] - results[1][7:]))), 0.02)
                    for side in ("left", "right"):
                        np.testing.assert_allclose(queries[2][side], np.asarray(queries[1][side]) + [0.4, 0], atol=1e-6)
                    self.assertTrue(np.isfinite(results).all())
                    self.assertEqual(app.frame_count, 3)
                    self.assertEqual(receiver.latest().heightmap.sequence, 2)

                    publisher.send(app.frame_count, "optitrack", "unitree_g1")
                    packet = json.loads(consumer.recv(65535))
                    self.assertEqual(packet["schema"], "soma_retargeter.retarget_udp.v1")
                    streamed = packet["frames"][-3:]
                    self.assertEqual([entry["frame_index"] for entry in streamed], [1, 2, 3])
                    for tick, entry in enumerate(streamed):
                        received_q = entry["root_pos"] + entry["root_rot_xyzw"] + entry["dof_pos"]
                        np.testing.assert_allclose(received_q, results[tick], atol=1e-7)
                        self.assertEqual(entry["source_stamp"], frame.stamp)
                        expected_velocity = (np.zeros_like(results[0][7:]) if tick == 0
                                             else (results[tick][7:] - results[tick - 1][7:]) / 0.02)
                        np.testing.assert_allclose(entry["dof_vel"], expected_velocity, atol=2e-5)
                        self.assertTrue(np.isfinite(entry["dof_vel"]).all())
                    self.assertAlmostEqual(app.source_sample_time, 0.02)
                    self.assertAlmostEqual(publisher._last_sample_time, 100.04)

                    # Reference-world placement is independent of map/world
                    # alignment, including while the same mocap frame is held.
                    prior_targets = retargeter.last_frame_targets.copy()
                    prior_queries = dict(adapter.status["queries_xy"])
                    retargeter.motion_placement.origin[:] = [2, -1, 0]
                    with patch("app.optitrack_converter.time.monotonic", return_value=100.06):
                        app.step(update_visual_state=False)
                    np.testing.assert_allclose(retargeter.last_frame_targets[:, :2] - prior_targets[:, :2],
                                               np.broadcast_to([2, -1], prior_targets[:, :2].shape), atol=1e-6)
                    for side in ("left", "right"):
                        np.testing.assert_allclose(adapter.status["queries_xy"][side], prior_queries[side], atol=1e-6)
                finally:
                    publisher.close()
                    receiver.close()


if __name__ == "__main__":
    unittest.main()
