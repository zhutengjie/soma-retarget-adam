import copy
import json
import math
import os
import socket
import tempfile
import time
import unittest

import numpy as np

from soma_retargeter.robot_terrain import (
    HEIGHTMAP_SCHEMA,
    HEADING_SCHEMA,
    STATE_SCHEMA,
    RobotTerrainAdapter,
    RobotTerrainReceiver,
    RobotTerrainSnapshot,
    parse_terrain_message,
)


NAMES = ["Hips", "LeftFoot", "RightFoot", "LeftHand"]
NOW = 5_000_000_000


def _q(yaw):
    return [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]


def _rotate(xy, yaw):
    x, y = xy
    return np.array((math.cos(yaw) * x - math.sin(yaw) * y,
                     math.sin(yaw) * x + math.cos(yaw) * y))


def _map(height=lambda x, y: 0.0, *, yaw=0.0, base=(3.0, 5.0, 0.8), stamp=NOW,
         sequence=1, session="simulation-A"):
    feet = {}
    for side, xy in (("left", (-0.3, 0.1)), ("right", (-0.3, -0.1))):
        world_xy = np.asarray(base[:2]) + _rotate(xy, yaw)
        feet[side] = {"position_world": [*world_xy, height(*xy)], "contact": True}
    return {"schema": HEIGHTMAP_SCHEMA, "session_id": session,
            "sequence": sequence, "stamp_ns": stamp, "sim_time": 4.0, "frame": "base_yaw",
            "resolution": 0.1, "width": 21, "height": 21, "origin_xy": [-1.0, -1.0],
            "base_position_world": list(base), "base_quaternion_xyzw": _q(yaw), "base_yaw": yaw,
            "feet": feet, "terrain_geom_names": ["floor", "terrain_step"],
            "heights": [height(-1 + x * 0.1, -1 + y * 0.1) - base[2]
                        for y in range(21) for x in range(21)]}


def _heading(yaw=0.0, *, stamp=NOW, sequence=1, active=True, session="sonic-A"):
    return {"schema": HEADING_SCHEMA, "session_id": session, "sequence": sequence,
            "stamp_ns": stamp, "active": active, "reference_to_world_quaternion_xyzw": _q(yaw),
            "reference_frame_index": 9}


def _state(map_message, *, stamp=NOW + 20_000_000, x=0.0, z=0.0):
    state = {k: copy.deepcopy(v) for k, v in map_message.items()
             if k in ("session_id", "sequence", "stamp_ns", "sim_time", "base_position_world",
                      "base_quaternion_xyzw", "base_yaw", "feet")}
    state.update(schema=STATE_SCHEMA, stamp_ns=stamp, sequence=10)
    state["base_position_world"][0] += x
    state["base_position_world"][2] += z
    for foot in state["feet"].values():
        foot["position_world"][0] += x
    return state


def _snapshot(terrain=None, heading=None, state=None):
    return RobotTerrainSnapshot(
        heightmap=parse_terrain_message(terrain or _map()),
        heading=parse_terrain_message(heading or _heading()),
        robot_state=parse_terrain_message(state) if state is not None else None,
        received_map_ns=NOW, received_heading_ns=NOW, received_state_ns=NOW,
    )


def _pose(x=0.0, left_x=0.3, right_x=-0.3, lift=0.0):
    pose = np.zeros((4, 7))
    pose[:, 6] = 1.0
    pose[:, 0] = (x, x + left_x, x + right_x, x)
    pose[:, 1] = (0, 0.1, -0.1, 0.4)
    pose[:, 2] = (0.9, 0.1 + lift, 0.1, 0.6)
    return pose


def _adapter(snapshot):
    adapter = RobotTerrainAdapter(NAMES, {"foot_probe_radius": 0.0, "swing_probe_margin": 0.0})
    adapter.set_snapshot(snapshot)
    return adapter


class HeightmapProtocolTests(unittest.TestCase):
    def test_parsed_heights_and_feet_cannot_be_mutated(self):
        terrain = parse_terrain_message(_map())
        with self.assertRaises(ValueError):
            terrain.heights[0, 0] = 0
        with self.assertRaises(ValueError):
            terrain.heights.setflags(write=True)
        with self.assertRaises(TypeError):
            terrain.feet["left"] = None
        self.assertEqual(terrain.feet["left"].position_world,
                         terrain.feet["left"].position_worldsole)

    def test_rejects_bad_dimensions_nonfinite_numbers_and_coordinate_frames(self):
        changes = [dict(width=True), dict(height=99999), dict(heights=[0]), dict(resolution=0),
                   dict(base_yaw=math.nan), dict(frame="body_tilted"), dict(sequence=-1),
                   dict(stamp_ns=0), dict(base_position_world=[0, 0, math.inf]),
                   dict(base_yaw=1.0), dict(base_quaternion_xyzw=[0, 0, 0, 0]),
                   dict(terrain_geom_names=[1])]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                parse_terrain_message({**_map(), **change})
        for value in (math.nan, math.inf, True, "0.5"):
            message = _map()
            message["heights"][10] = value
            with self.subTest(height=value), self.assertRaises(ValueError):
                parse_terrain_message(message)

    def test_unknown_space_is_never_interpolated_as_zero(self):
        message = _map(lambda x, y: 0.2)
        message["heights"][10 * 21 + 11] = None
        terrain = parse_terrain_message(message)
        self.assertIsNone(terrain.sample((0.05, 0.02)))
        self.assertIsNone(terrain.sample((2, 0)))
        self.assertAlmostEqual(terrain.sample((0, 0))[0], -0.6)

    def test_stair_edge_is_conservative_and_not_a_ramp(self):
        terrain = parse_terrain_message(_map(lambda x, y: 0.2 if x >= 0.1 else 0.0))
        height, normal = terrain.sample((0.05, 0.03))
        self.assertAlmostEqual(height, -0.6)
        np.testing.assert_array_equal(normal, (0, 0, 1))
        # Smooth slopes retain their actual local normal.
        slope = parse_terrain_message(_map(lambda x, y: 0.2 * x))
        height, normal = slope.sample((0.05, 0.03))
        self.assertAlmostEqual(height, -0.79)
        np.testing.assert_allclose(normal, np.array((-0.2, 0, 1)) / math.sqrt(1.04), atol=1e-12)

    def test_receiver_topics_order_independently_and_allow_session_restart(self):
        receiver = RobotTerrainReceiver()
        self.assertTrue(receiver.ingest(_map(), received_ns=NOW))
        self.assertTrue(receiver.ingest(_heading(), received_ns=NOW))
        self.assertFalse(receiver.ingest(_map(), received_ns=NOW))
        self.assertFalse(receiver.ingest(_map(stamp=NOW + 1), received_ns=NOW + 1))
        self.assertTrue(receiver.ingest(_map(sequence=2, stamp=NOW + 2), received_ns=NOW + 2))
        self.assertTrue(receiver.ingest(_map(session="simulation-B", stamp=NOW + 3), received_ns=NOW + 3))
        # A delayed old publisher cannot take control back, even with a later clock.
        self.assertFalse(receiver.ingest(_map(sequence=99, stamp=NOW + 4), received_ns=NOW + 4))
        self.assertEqual(receiver.latest().heightmap.session_id, "simulation-B")
        self.assertEqual(receiver.latest().heading.session_id, "sonic-A")
        self.assertFalse(receiver.ingest(_map(session="simulation-C", stamp=NOW + 1_000_000_000),
                                         received_ns=NOW))
        self.assertFalse(receiver.ingest(_heading(stamp=NOW - 1_000_000_000), received_ns=NOW))

    def test_robot_state_has_independent_sequence_and_immutable_feet(self):
        receiver = RobotTerrainReceiver()
        terrain = _map()
        state = _state(terrain)
        self.assertTrue(receiver.ingest(terrain, received_ns=NOW))
        self.assertTrue(receiver.ingest(state, received_ns=state["stamp_ns"]))
        self.assertFalse(receiver.ingest(state, received_ns=state["stamp_ns"]))
        self.assertIsNotNone(receiver.latest().robot_state)
        self.assertEqual(receiver.latest().heightmap.sequence, 1)
        self.assertEqual(receiver.latest().robot_state.sequence, 10)

    def test_socket_roundtrip_active_collision_and_owned_cleanup(self):
        with tempfile.TemporaryDirectory(prefix="soma-map-test-") as directory:
            path = os.path.join(directory, "terrain.sock")
            receiver = RobotTerrainReceiver(path).start()
            try:
                with self.assertRaises(RuntimeError):
                    RobotTerrainReceiver(path).start()
                with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
                    now = time.monotonic_ns()
                    sender.sendto(json.dumps(_map(stamp=now)).encode(), path)
                    sender.sendto(json.dumps(_heading(stamp=now)).encode(), path)
                    deadline = time.monotonic() + 1
                    while receiver.latest().heading is None and time.monotonic() < deadline:
                        time.sleep(0.005)
                self.assertIsNotNone(receiver.latest().heightmap)
                self.assertIsNotNone(receiver.latest().heading)
            finally:
                receiver.close()
            self.assertFalse(os.path.exists(path))
            receiver.start().close()
            # Closing must not remove another owner's replacement socket.
            receiver.start()
            os.unlink(path)
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as replacement:
                replacement.bind(path)
                receiver.close()
                self.assertTrue(os.path.exists(path))

    def test_stale_socket_recovered_and_regular_file_preserved(self):
        with tempfile.TemporaryDirectory(prefix="soma-map-stale-") as directory:
            path = os.path.join(directory, "terrain.sock")
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as stale:
                stale.bind(path)
            RobotTerrainReceiver(path).start().close()
            with open(path, "w") as stream:
                stream.write("must survive")
            with self.assertRaises(RuntimeError):
                RobotTerrainReceiver(path).start()
            with open(path) as stream:
                self.assertEqual(stream.read(), "must survive")


class RobotTerrainAdapterTests(unittest.TestCase):
    def test_robot_translation_and_global_rotation_do_not_change_relative_queries(self):
        terrain = lambda x, y: 0.2 if x > 0.1 else 0.0
        a = _adapter(_snapshot(_map(terrain)))
        yaw = 1.2
        b = _adapter(_snapshot(_map(terrain, yaw=yaw, base=(-40, 21, 0.8)), _heading(yaw)))
        for _ in range(30):
            first = a.adjust(_pose(), 0.02, now_ns=NOW)
            second = b.adjust(_pose(), 0.02, now_ns=NOW)
        np.testing.assert_allclose(first, second, atol=1e-6)
        np.testing.assert_allclose(a.status["queries_xy"]["left"], b.status["queries_xy"]["left"], atol=1e-12)
        translated = b.adjust(_pose(x=100), 0.02, now_ns=NOW)
        np.testing.assert_allclose(translated[:, 2:], second[:, 2:], atol=1e-5)

    def test_sonic_heading_is_used_instead_of_overwriting_with_actual_yaw(self):
        adapter = _adapter(_snapshot(_map(), _heading(math.pi / 2)))
        output = adapter.adjust(_pose(), 0.02, now_ns=NOW)
        np.testing.assert_allclose(adapter.status["queries_xy"]["left"], (-0.1, 0.3), atol=1e-12)
        np.testing.assert_allclose(output[:, 3:], _pose()[:, 3:], atol=1e-6)

    def test_base_height_common_mode_does_not_create_a_terrain_correction(self):
        a = _adapter(_snapshot(_map(base=(3, 5, 0.8))))
        b = _adapter(_snapshot(_map(base=(3, 5, 0.5))))
        for _ in range(10):
            first = a.adjust(_pose(), 0.02, now_ns=NOW)
            second = b.adjust(_pose(), 0.02, now_ns=NOW)
        np.testing.assert_allclose(first, _pose(), atol=1e-6)
        np.testing.assert_allclose(second, first, atol=1e-6)

    def test_stairs_change_feet_relative_to_pelvis_and_preserve_source_lift(self):
        snapshot = _snapshot(_map(lambda x, y: 0.2 if x > 0.1 else 0.0))
        a, b = _adapter(snapshot), _adapter(snapshot)
        for _ in range(40):
            a.adjust(_pose(), 0.02, now_ns=NOW)
            b.adjust(_pose(), 0.02, now_ns=NOW)
        grounded = a.adjust(_pose(), 0.02, now_ns=NOW)
        lifted = b.adjust(_pose(lift=0.1), 0.02, now_ns=NOW)
        original_relative = _pose()[1, 2] - _pose()[0, 2]
        self.assertGreater(grounded[1, 2] - grounded[0, 2] - original_relative, 0.15)
        self.assertAlmostEqual(lifted[1, 2] - grounded[1, 2], 0.1, places=6)
        self.assertAlmostEqual(grounded[2, 2], 0.1, places=6)

    def test_new_robot_state_compensates_motion_inside_an_older_map(self):
        terrain = _map(lambda x, y: 0.2 if x >= 0.3 else 0.0)
        before = _adapter(_snapshot(terrain))
        after = _adapter(_snapshot(terrain, state=_state(terrain, x=0.15)))
        raw = _pose(left_x=0.15)
        first = before.adjust(raw, 0.02, now_ns=NOW + 20_000_000)
        second = after.adjust(raw, 0.02, now_ns=NOW + 20_000_000)
        self.assertAlmostEqual(before.status["queries_xy"]["left"][0], 0.15)
        self.assertAlmostEqual(after.status["queries_xy"]["left"][0], 0.3)
        self.assertGreater(second[1, 2] - first[1, 2], 0.15)
        # A state-only base Z change does not change the support datum or grid.
        z_only = _adapter(_snapshot(terrain, state=_state(terrain, z=-0.2)))
        np.testing.assert_allclose(z_only.adjust(raw, 0.02, now_ns=NOW + 20_000_000), first, atol=1e-6)

    def test_source_hold_still_consumes_changed_map_without_changing_source_history(self):
        adapter = _adapter(_snapshot())
        raw = _pose()
        adapter.adjust(raw, 0.02, now_ns=NOW)
        previous = adapter._previous
        adapter.set_snapshot(_snapshot(_map(lambda x, y: 0.2 if x > 0.1 else 0.0, sequence=2)))
        output = adapter.adjust(raw, 0.02, new_sample=False, now_ns=NOW)
        self.assertGreater(output[1, 2], raw[1, 2] + 0.19)
        self.assertIs(adapter._previous, previous)

    def test_actual_contact_blocks_expanded_probe_during_pelvis_motion(self):
        snapshot = _snapshot(_map(lambda x, y: 0.2 if x > 0.1 else 0.0))
        adapter = RobotTerrainAdapter(NAMES, {"foot_probe_radius": 0.0, "swing_probe_margin": 0.3})
        adapter.set_snapshot(snapshot)
        first = adapter.adjust(_pose(left_x=0), 0.02, now_ns=NOW)
        self.assertAlmostEqual(first[1, 2], 0.1, places=6)
        # A planted foot's relative position changes as the pelvis passes it;
        # that speed must not count as swing against observed foot contact.
        next_pose = _pose(x=0.1, left_x=-0.1, right_x=-0.4)
        second = adapter.adjust(next_pose, 0.02, now_ns=NOW)
        self.assertGreater(adapter._source_speeds["left"], 1)
        self.assertAlmostEqual(second[1, 2], 0.1, places=6)
        # Clear source lift is allowed to initiate swing before hardware contact releases.
        lifted = adapter.adjust(_pose(left_x=0, lift=0.1), 0.02, now_ns=NOW)
        self.assertGreater(lifted[1, 2], 0.2)

    def test_terrain_foot_tilt_fades_during_source_swing(self):
        adapter = _adapter(_snapshot(_map(lambda x, y: 0.2 * x)))
        for _ in range(40):
            grounded = adapter.adjust(_pose(), 0.02, now_ns=NOW)
        self.assertGreater(abs(float(grounded[1, 4])), 0.05)
        for _ in range(50):
            lifted = adapter.adjust(_pose(lift=0.2), 0.02, now_ns=NOW)
        self.assertLess(abs(float(lifted[1, 4])), 1e-5)
        self.assertGreater(abs(float(lifted[2, 4])), 0.05)

    def test_missing_stale_unknown_and_inactive_inputs_hold_last_correction(self):
        snapshot = _snapshot(_map(lambda x, y: 0.2 if x > 0.1 else 0.0))
        adapter = _adapter(snapshot)
        previous = adapter.adjust(_pose(), 0.02, now_ns=NOW)
        stale = adapter.adjust(_pose(lift=0.1), 0.02, now_ns=NOW + 1_000_000_000)
        self.assertEqual(adapter.status["state"], "stale_heightmap")
        self.assertAlmostEqual(stale[1, 2] - previous[1, 2], 0.1, places=6)
        inactive = _snapshot(_map(), _heading(active=False))
        adapter.set_snapshot(inactive)
        np.testing.assert_allclose(adapter.adjust(_pose(), 0.02, now_ns=NOW), previous, atol=1e-6)
        self.assertEqual(adapter.status["state"], "reference_inactive")
        unknown = _map()
        unknown["heights"] = [None] * len(unknown["heights"])
        adapter.set_snapshot(_snapshot(unknown))
        np.testing.assert_allclose(adapter.adjust(_pose(), 0.02, now_ns=NOW), previous, atol=1e-6)
        self.assertEqual(adapter.status["state"], "unknown_support")
        adapter.set_snapshot(RobotTerrainSnapshot())
        np.testing.assert_allclose(adapter.adjust(_pose(), 0.02, now_ns=NOW), previous, atol=1e-6)
        self.assertEqual(adapter.status["state"], "waiting_heightmap")

    def test_state_and_map_session_mismatch_or_stale_state_hold(self):
        terrain = _map()
        state = _state(terrain)
        state["session_id"] = "restarted-simulation"
        adapter = _adapter(_snapshot(terrain, state=state))
        np.testing.assert_allclose(adapter.adjust(_pose(), 0.02, now_ns=NOW + 20_000_000), _pose(), atol=1e-6)
        self.assertEqual(adapter.status["state"], "map_state_session_mismatch")
        adapter.set_snapshot(_snapshot(terrain, state=_state(terrain)))
        adapter.adjust(_pose(), 0.02, now_ns=NOW + 200_000_000)
        self.assertEqual(adapter.status["state"], "stale_robot_state")

    def test_causal_prefix_output_and_debug_height_datum(self):
        snapshot = _snapshot(_map(lambda x, y: 0.2 if x > 0.1 else 0.0))
        frames = [_pose(left_x=-0.2 + i * 0.01, lift=max(0, math.sin(i * 0.1)) * 0.1)
                  for i in range(60)]

        def run(frames):
            adapter = _adapter(snapshot)
            outputs = [adapter.adjust(raw, 0.02, now_ns=NOW) for raw in frames]
            return np.array(outputs), adapter

        prefix, _ = run(frames[:30])
        full, adapter = run(frames)
        np.testing.assert_array_equal(prefix, full[:30])
        debug = adapter.debug_points()
        self.assertEqual(debug.shape, (21 * 21, 3))
        self.assertAlmostEqual(float(np.min(debug[:, 2])), 0.1, places=6)
        self.assertAlmostEqual(float(np.max(debug[:, 2])), 0.3, places=6)
        adapter.reset()
        np.testing.assert_array_equal(adapter.adjust(frames[0], 0.02, now_ns=NOW), full[0])


if __name__ == "__main__":
    unittest.main()
