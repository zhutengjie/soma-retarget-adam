# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace

import numpy as np

from soma_retargeter.realtime_terrain import CausalTerrainAdapter


NAMES = ["Hips", "LeftFoot", "RightFoot", "LeftHand"]


class _Terrain:
    def __init__(self, height=lambda positions: np.zeros(positions.shape[:-1]), normal=None):
        self.config = SimpleNamespace(body_height_scale=1.0, foot_height_scale=1.0, foot_clearance=0.0)
        self.base_height = 0.0
        self._height = height
        self._normal = np.array(normal if normal is not None else (0.0, 0.0, 1.0))

    def height_at(self, positions, *, smooth_transition=False):
        return self._height(np.asarray(positions))

    def normal_at(self, position):
        return self._normal.copy()

    def adjust_ik_targets(self, targets, names):
        result = np.array(targets, dtype=np.float32)
        delta = float(self.height_at(result[0, :3]))
        result[:, 2] += delta
        return result


def _pose(x=0.0, left_lift=0.0, right_lift=0.0):
    result = np.zeros((4, 7), dtype=np.float64)
    result[:, 6] = 1.0
    result[:, 0] = x
    result[:, 2] = (0.95, 0.10 + left_lift, 0.10 + right_lift, 0.7)
    result[1, 1], result[2, 1] = -0.1, 0.1
    return result


class RealtimeTerrainTests(unittest.TestCase):
    def test_output_is_prefix_invariant_and_accepts_only_one_frame(self):
        terrain = _Terrain(lambda positions: 0.2 * np.sin(positions[..., 0]))
        frames = [_pose(i * 0.004, 0.08 * max(0.0, np.sin(i * 0.12))) for i in range(70)]

        def run(sequence):
            adapter = CausalTerrainAdapter(terrain, NAMES)
            return np.array([adapter.adjust(pose, 1 / 60) for pose in sequence])

        prefix = run(frames[:40])
        np.testing.assert_array_equal(prefix, run(frames)[:40])
        np.testing.assert_array_equal(prefix, run(frames[:40] + [_pose(-20)] * 10)[:40])
        with self.assertRaises(ValueError):
            CausalTerrainAdapter(terrain, NAMES).adjust(np.array(frames), 1 / 60)

    def test_filters_reduce_body_and_foot_jitter_without_losing_source_lift(self):
        terrain = _Terrain(lambda positions: np.where(positions[..., 0] > 0, 0.2, 0.18))
        adapter = CausalTerrainAdapter(terrain, NAMES, {"foot_probe_radius": 0.0, "lock_feet": False})
        frames = [_pose((-1) ** i * 0.001) for i in range(120)]
        result = np.array([adapter.adjust(pose, 1 / 60) for pose in frames])
        body_jitter = np.std(np.diff(result[30:, 0, 2]))
        foot_jitter = np.std(np.diff(result[30:, 1, 2]))
        self.assertLess(body_jitter, 0.002)
        self.assertLess(foot_jitter, 0.006)
        # Both branches have exactly the same terrain history, so only the
        # current source lift changes the ankle target; it is not low-passed.
        a = CausalTerrainAdapter(_Terrain(lambda p: np.full(p.shape[:-1], 0.2)), NAMES)
        b = CausalTerrainAdapter(_Terrain(lambda p: np.full(p.shape[:-1], 0.2)), NAMES)
        a.adjust(_pose(), 1 / 60)
        b.adjust(_pose(), 1 / 60)
        grounded = a.adjust(_pose(), 1 / 60)
        lifted = b.adjust(_pose(left_lift=0.2), 1 / 60)
        self.assertAlmostEqual(float(lifted[1, 2] - grounded[1, 2]), 0.2, places=6)

    def test_sampled_support_clamp_preserves_ankle_height_on_a_sudden_riser(self):
        terrain = _Terrain(lambda positions: np.where(positions[..., 0] >= 0, 0.3, 0.0))
        adapter = CausalTerrainAdapter(terrain, NAMES, {"lock_feet": False})
        adapter.adjust(_pose(-0.2), 1 / 60)
        result = adapter.adjust(_pose(-0.02), 1 / 60)
        # The leading footprint sample has reached the step before the center.
        self.assertGreaterEqual(float(result[1, 2]), 0.4 - 1e-6)
        for x in np.linspace(-0.01, 0.3, 30):
            pose = _pose(x, left_lift=0.02)
            result = adapter.adjust(pose, 1 / 60)
            self.assertGreaterEqual(float(result[1, 2]), 0.4 - 1e-6)

    def test_constant_step_response_agrees_at_different_frame_rates(self):
        terrain = _Terrain(lambda positions: np.where(positions[..., 0] >= 0, 0.2, 0.0))

        def run(fps):
            adapter = CausalTerrainAdapter(terrain, NAMES, {"lock_feet": False, "foot_probe_radius": 0.0})
            adapter.adjust(_pose(-0.2), 1 / fps)
            for _ in range(int(0.2 * fps)):
                result = adapter.adjust(_pose(0.2, left_lift=0.3), 1 / fps)
            return result

        np.testing.assert_allclose(run(30)[:, :3], run(120)[:, :3], atol=1e-6)

    def test_held_30_hz_samples_keep_contact_decisions_at_120_hz(self):
        # Low-lift swing followed by stance, small drift, and lift-off. Repeated
        # render frames must not count as zero-speed source observations.
        positions = [0.0, 0.015, 0.03, 0.045, 0.06, 0.06, 0.061, 0.062, 0.08]
        slow = CausalTerrainAdapter(_Terrain(), NAMES)
        fast = CausalTerrainAdapter(_Terrain(), NAMES)
        decisions = []
        for i, x in enumerate(positions):
            pose = _pose(x, left_lift=0.1 if i == len(positions) - 1 else 0.0)
            slow.adjust(pose, 1 / 30)
            expected = [(slow._feet[j].planted, slow._feet[j].speed) for j in (1, 2)]
            decisions.append(expected[0][0])
            for tick in range(4):
                fast.adjust(pose, 1 / 120, new_sample=tick == 0, sample_dt=1 / 30)
                actual = [(fast._feet[j].planted, fast._feet[j].speed) for j in (1, 2)]
                self.assertEqual(actual, expected)
        self.assertEqual(decisions[:5], [False] * 5)
        self.assertEqual(decisions[5:8], [True] * 3)
        self.assertFalse(decisions[-1])

    def test_held_frames_continue_springs_without_mutating_raw_history(self):
        terrain = _Terrain(lambda positions: np.where(positions[..., 0] >= 0, 0.2, 0.0))
        adapter = CausalTerrainAdapter(terrain, NAMES)
        adapter.adjust(_pose(-0.2), 1 / 30)
        pose = _pose(0.2)
        first = adapter.adjust(pose, 1 / 120, sample_dt=1 / 30)
        observed = adapter._previous
        contact = adapter._feet[1].planted
        later = adapter.adjust(pose, 1 / 120, new_sample=False)
        self.assertIs(adapter._previous, observed)
        self.assertEqual(adapter._feet[1].planted, contact)
        self.assertGreater(float(later[0, 2]), float(first[0, 2]))

    def test_current_swing_neighborhood_reduces_riser_jump_without_lifting_stance(self):
        terrain = _Terrain(lambda positions: np.where(positions[..., 0] >= 0, 0.2, 0.0))

        def cross_riser(margin):
            adapter = CausalTerrainAdapter(terrain, NAMES,
                                           {"swing_probe_margin": margin, "source_ground_height": 0.1})
            adapter.adjust(_pose(-0.25), 1 / 120)
            terrain_offsets = []
            for i in range(100):
                pose = _pose(-0.25 + (i + 1) * 0.6 / 120, left_lift=0.015)
                pose[2, 0] = -0.25  # The other foot remains planted below the step.
                result = adapter.adjust(pose, 1 / 120)
                terrain_offsets.append(float(result[1, 2]) - pose[1, 2])
                self.assertAlmostEqual(float(result[2, 2]), 0.1, places=6)
                if pose[1, 0] >= -0.035:
                    self.assertGreaterEqual(float(result[1, 2]), 0.3 - 1e-6)
            return np.asarray(terrain_offsets)

        direct, nearby = cross_riser(0.0), cross_riser(0.1)
        self.assertLess(np.max(np.abs(np.diff(nearby))), 0.25 * np.max(np.abs(np.diff(direct))))
        # A stationary foot near an edge must not lift just because the wider
        # neighborhood intersects the next tread.
        adapter = CausalTerrainAdapter(terrain, NAMES)
        for _ in range(20):
            result = adapter.adjust(_pose(-0.1), 1 / 120)
            np.testing.assert_allclose(result[1:3, 2], [0.1, 0.1], atol=1e-7)

    def test_flat_terrain_preserves_source_positions_lift_and_arbitrary_ankle_axes(self):
        adapter = CausalTerrainAdapter(_Terrain(), NAMES, {"lock_feet": False})
        for i in range(40):
            pose = _pose(i * 0.004, left_lift=0.08 * abs(np.sin(i * 0.2)))
            pose[1, 3:7] = (0.5, 0.5, 0.5, 0.5)
            np.testing.assert_allclose(adapter.adjust(pose, 1 / 60), pose, atol=1e-7)

    def test_stance_hysteresis_anchor_release_and_reset(self):
        adapter = CausalTerrainAdapter(_Terrain(), NAMES, {"contact_blend_time": 0.0})
        adapter.adjust(_pose(), 0.02)
        anchored = adapter.adjust(_pose(0.001), 0.02)
        self.assertTrue(adapter._feet[1].planted)
        self.assertAlmostEqual(float(anchored[1, 0]), 0.0)
        # Between the enter/exit speed thresholds, a planted foot stays planted.
        anchored = adapter.adjust(_pose(0.006), 0.02)
        self.assertTrue(adapter._feet[1].planted)
        self.assertAlmostEqual(float(anchored[1, 0]), 0.0)
        released = adapter.adjust(_pose(0.05), 0.02)
        self.assertFalse(adapter._feet[1].planted)
        self.assertAlmostEqual(float(released[1, 0]), 0.05)
        adapter.reset()
        fresh = CausalTerrainAdapter(_Terrain(), NAMES, {"contact_blend_time": 0.0})
        np.testing.assert_array_equal(adapter.adjust(_pose(0.2), 0.02), fresh.adjust(_pose(0.2), 0.02))

    def test_slow_stance_drift_cannot_lock_the_foot_beyond_maximum_reach(self):
        adapter = CausalTerrainAdapter(_Terrain(), NAMES,
                                       {"max_foot_lock_distance": 0.02, "contact_blend_time": 0.0})
        released = False
        for i in range(40):
            pose = _pose(i * 0.001)
            result = adapter.adjust(pose, 0.02)
            self.assertLessEqual(abs(float(result[1, 0]) - pose[1, 0]), 0.020001)
            if i > 2 and not adapter._feet[1].planted:
                released = True
        self.assertTrue(released)

    def test_normal_correction_is_bounded_and_preserves_source_rotation(self):
        terrain = _Terrain(normal=(-0.9, 0.0, 0.4358899))
        adapter = CausalTerrainAdapter(terrain, NAMES, {"max_foot_tilt_degrees": 25.0})
        result = adapter.adjust(_pose(), 1 / 60)
        angle = 2.0 * np.arccos(np.clip(result[1, 6], -1, 1))
        self.assertAlmostEqual(float(np.degrees(angle)), 25.0, places=4)
        self.assertAlmostEqual(float(np.linalg.norm(result[1, 3:7])), 1.0, places=6)
        # Normals change abruptly but the ankle correction uses causal blending.
        terrain._normal = np.array((0.0, 0.0, 1.0))
        next_result = adapter.adjust(_pose(), 1 / 60)
        next_angle = 2.0 * np.arccos(np.clip(next_result[1, 6], -1, 1))
        self.assertGreater(next_angle, 0.0)
        self.assertLess(next_angle, angle)

    def test_discontinuity_and_long_frame_reset_stale_terrain_offsets(self):
        terrain = _Terrain(lambda positions: np.where(positions[..., 0] >= 0, 0.3, 0.0))
        for x, dt in ((-2.0, 1 / 60), (-0.2, 0.5)):
            with self.subTest(x=x, dt=dt):
                adapter = CausalTerrainAdapter(terrain, NAMES)
                adapter.adjust(_pose(0.2), 1 / 60)
                fresh = CausalTerrainAdapter(terrain, NAMES)
                np.testing.assert_array_equal(adapter.adjust(_pose(x), dt), fresh.adjust(_pose(x), dt))

    def test_disabled_uses_legacy_projection_and_invalid_inputs_fail_clearly(self):
        terrain = _Terrain(lambda positions: np.full(positions.shape[:-1], 0.2))
        adapter = CausalTerrainAdapter(terrain, NAMES, {"enabled": False})
        np.testing.assert_array_equal(adapter.adjust(_pose(), 1 / 60), terrain.adjust_ik_targets(_pose(), NAMES))
        for dt in (0.0, -0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                adapter.adjust(_pose(), dt)
            with self.assertRaises(ValueError):
                adapter.adjust(_pose(), 1 / 60, sample_dt=dt)
        bad = _pose()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            adapter.adjust(bad, 1 / 60)
        with self.assertRaises(ValueError):
            CausalTerrainAdapter(terrain, NAMES, {"foot_smooth_time": -1})


if __name__ == "__main__":
    unittest.main()
