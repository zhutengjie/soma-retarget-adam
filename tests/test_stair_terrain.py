# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

import newton
import numpy as np

from soma_retargeter.terrain import (
    SlopeTerrain,
    SlopeTerrainConfig,
    StairTerrain,
    StairTerrainConfig,
    terrain_from_config,
)


class StairTerrainTests(unittest.TestCase):
    def setUp(self):
        self.terrain = StairTerrain(
            StairTerrainConfig(
                step_count=3,
                step_depth=0.3,
                step_height=0.2,
                step_width=1.0,
                body_transition_width=0.1,
            )
        )

    def test_height_at_uses_treads_and_width(self):
        positions = np.asarray(
            [
                [-0.1, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.31, 0.0, 0.0],
                [0.61, 0.0, 0.0],
                [0.31, 0.6, 0.0],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(
            self.terrain.height_at(positions),
            [0.0, 0.2, 0.4, 0.6, 0.0],
            atol=1.0e-6,
        )

    def test_adjust_ik_targets_smooths_body_and_projects_feet(self):
        targets = np.zeros((3, 7), dtype=np.float32)
        targets[:, 6] = 1.0
        targets[:, 0] = 0.31
        adjusted = self.terrain.adjust_ik_targets(
            targets, ["Hips", "LeftFoot", "RightFoot"]
        )

        self.assertGreater(adjusted[0, 2], 0.2)
        self.assertLess(adjusted[0, 2], 0.4)
        np.testing.assert_allclose(adjusted[1:, 2], [0.4, 0.4], atol=1.0e-6)

    def test_add_to_builder_creates_ground_steps_and_platform(self):
        builder = newton.ModelBuilder()
        self.terrain.add_to_builder(builder)
        model = builder.finalize()
        self.assertEqual(model.shape_count, 5)

    def test_descending_height_starts_high_and_reaches_ground(self):
        terrain = StairTerrain(
            StairTerrainConfig(
                step_count=3,
                step_depth=0.3,
                step_height=0.2,
                step_width=1.0,
                descending=True,
            )
        )
        positions = np.asarray(
            [
                [-0.1, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.31, 0.0, 0.0],
                [0.61, 0.0, 0.0],
                [0.91, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(
            terrain.height_at(positions),
            [0.6, 0.6, 0.4, 0.2, 0.0],
            atol=1.0e-6,
        )

    def test_descending_body_transition_is_smooth(self):
        terrain = StairTerrain(
            StairTerrainConfig(
                step_count=3,
                step_depth=0.3,
                step_height=0.2,
                step_width=1.0,
                body_transition_width=0.1,
                descending=True,
            )
        )
        before = terrain.height_at([0.24, 0.0, 0.0], smooth_transition=True)
        middle = terrain.height_at([0.30, 0.0, 0.0], smooth_transition=True)
        after = terrain.height_at([0.36, 0.0, 0.0], smooth_transition=True)
        self.assertGreater(before, middle)
        self.assertGreater(middle, after)
        self.assertAlmostEqual(middle, 0.5, places=5)

    def test_descending_boxes_put_platform_before_first_tread(self):
        terrain = StairTerrain(
            StairTerrainConfig(
                direction=(1.0, 0.0),
                step_count=3,
                step_depth=0.3,
                step_height=0.2,
                step_width=1.0,
                top_platform_depth=1.0,
                descending=True,
            )
        )
        boxes = terrain.box_specs()
        self.assertEqual(
            [box[0] for box in boxes[:3]],
            [
                "stair_step_00",
                "stair_step_01",
                "stair_step_02",
            ],
        )
        np.testing.assert_allclose(
            [box[1][2] + box[2][2] for box in boxes[:3]],
            [0.6, 0.4, 0.2],
            atol=1.0e-6,
        )
        self.assertEqual(boxes[-1][0], "stair_top_platform")
        self.assertLess(boxes[-1][1][0], 0.0)

    def test_terrain_is_opt_in(self):
        self.assertIsNone(terrain_from_config({}))
        self.assertIsNone(terrain_from_config({"terrain": {"enabled": False}}))

    def test_slope_height_profiles_are_continuous_and_reversible(self):
        ascending = SlopeTerrain(SlopeTerrainConfig(length=2.0, height=1.0, width=1.0))
        descending = SlopeTerrain(
            SlopeTerrainConfig(
                length=2.0,
                height=1.0,
                width=1.0,
                descending=True,
            )
        )
        positions = np.asarray(
            [
                [-0.1, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(
            ascending.height_at(positions),
            [0.0, 0.0, 0.5, 1.0],
            atol=1.0e-6,
        )
        np.testing.assert_allclose(
            descending.height_at(positions),
            [1.0, 1.0, 0.5, 0.0],
            atol=1.0e-6,
        )

    def test_slope_mesh_matches_height_endpoints(self):
        terrain = SlopeTerrain(
            SlopeTerrainConfig(
                direction=(0.0, -1.0),
                length=2.0,
                width=1.0,
                height=0.8,
                descending=True,
            )
        )
        _, vertices, indices = terrain.mesh_specs()[0]
        self.assertEqual(vertices.shape, (6, 3))
        self.assertEqual(indices.shape, (24,))
        self.assertAlmostEqual(float(np.max(vertices[:, 2])), 0.8, places=6)
        builder = newton.ModelBuilder()
        terrain.add_to_builder(builder)
        model = builder.finalize()
        self.assertEqual(model.shape_count, 3)

    def test_slope_config_parser(self):
        terrain = terrain_from_config(
            {
                "terrain": {
                    "type": "slope",
                    "length": 3.5,
                    "height": 1.2,
                    "descending": True,
                }
            }
        )
        self.assertIsInstance(terrain, SlopeTerrain)
        self.assertTrue(terrain.config.descending)


if __name__ == "__main__":
    unittest.main()
