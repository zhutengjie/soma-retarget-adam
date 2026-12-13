# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import tempfile
import unittest
from pathlib import Path

import newton
import numpy as np

from soma_retargeter.xml_terrain import MujocoTerrain


class MujocoTerrainTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def terrain(self, contents, **config):
        path = self.directory / "scene.xml"
        path.write_text(contents)
        return MujocoTerrain({"xml_path": str(path), **config})

    def test_includes_groups_and_dynamic_ancestor_filtering(self):
        (self.directory / "ground.xml").write_text('''
            <mujocoinclude><worldbody>
              <geom name="floor" type="plane" size="0 0 .1" group="2"/>
              <geom name="not_terrain" type="box" size=".2 .2 .2" pos="0 0 3" group="1"/>
              <geom name="visual_only" type="box" size=".2 .2 .2" pos="0 0 4" group="2" contype="0" conaffinity="0"/>
              <body pos="0 0 5"><freejoint/>
                <geom type="sphere" size=".1"/>
                <body><geom name="moving_child" type="box" size=".2 .2 .2" group="2"/></body>
              </body>
              <body mocap="true" pos="0 0 6"><geom name="mocap" type="box" size=".2 .2 .2" group="2"/></body>
              <body pos="1 0 .2"><body pos="0 0 .1">
                <geom name="static_child" type="box" size=".1 .1 .1" group="2" rgba="1 0 0 0"/>
              </body></body>
            </worldbody></mujocoinclude>''')
        terrain = self.terrain('<mujoco><include file="ground.xml"/></mujoco>')
        self.assertEqual(terrain.geom_names, ("floor", "static_child"))
        self.assertAlmostEqual(terrain.height_at([0, 0]), 0.0)
        self.assertAlmostEqual(terrain.height_at([1, 0]), 0.4)
        np.testing.assert_allclose(terrain.normal_at([1, 0]), [0, 0, 1])
        builder = newton.ModelBuilder()
        terrain.add_to_builder(builder)
        self.assertEqual(builder.shape_count, 2)

    def test_non_symmetric_hfield_rows_normalization_and_pose(self):
        terrain = self.terrain('''<mujoco>
          <compiler angle="radian"/>
          <asset><hfield name="h" nrow="2" ncol="3" size="1 1 2 .2" elevation="10 15 20 10 10 10"/></asset>
          <worldbody><body pos="3 4 .5" euler="0 0 1.5707963267948966">
            <geom name="terrain" type="hfield" hfield="h" group="2"/>
          </body></worldbody></mujoco>''', visual_offset=[10, -7, 2])
        # XML first row is +Y, compiled first row is -Y. The rotation maps
        # local +Y to world -X; compiled normalized elevation maps to 0..2m.
        points = np.array([[4, 3], [4, 4], [4, 5], [2, 3], [2, 4], [2, 5]], dtype=float)
        # Avoid floating-point ambiguity exactly on a rotated hfield boundary.
        points = [3, 4] + (points - [3, 4]) * (1 - 1e-8)
        np.testing.assert_allclose(terrain.height_at(points), [.5, .5, .5, .5, 1.5, 2.5], atol=1e-7)
        _, vertices, _ = terrain.mesh_specs()[0]
        # Exported top row is displayed in XML world coordinates + visual offset.
        np.testing.assert_allclose(vertices[:3], [[14, -4, 2.5], [14, -3, 2.5], [14, -2, 2.5]], atol=1e-6)
        self.assertAlmostEqual(terrain.height_at([2, 4, -100]), 1.5)
        self.assertEqual(terrain.height_at([12, -3]), 0.0)

    def test_hfield_mesh_triangles_match_exact_ray_height_and_normal(self):
        terrain = self.terrain('''<mujoco><asset>
          <hfield name="h" nrow="2" ncol="2" size="1 1 1 .1" elevation="0 1 0 0"/>
          </asset><worldbody><geom name="terrain" type="hfield" hfield="h" group="2"/></worldbody></mujoco>''')
        # A wrong diagonal gives 0 rather than .5 at the center of this saddle.
        np.testing.assert_allclose(terrain.height_at([[0, 0], [.5, -.5], [-.5, .5]]), [.5, .25, .25])
        np.testing.assert_allclose(terrain.normal_at([.5, -.5]), [0, -1 / np.sqrt(5), 2 / np.sqrt(5)])
        _, vertices, indices = terrain.mesh_specs()[0]
        for xy in [[.6, -.4], [-.3, .7]]:
            found = []
            for triangle in vertices[indices[:6].reshape(-1, 3)]:
                weights = np.linalg.solve(np.vstack((triangle[:, :2].T, np.ones(3))), [*xy, 1])
                if np.all(weights >= 0):
                    found.append(float(np.dot(weights, triangle[:, 2])))
            self.assertEqual(len(found), 1)
            self.assertAlmostEqual(terrain.height_at(xy), found[0])
        # The base and side faces form a closed solid, including the hfield base.
        edges = np.sort(np.concatenate((indices.reshape(-1, 3)[:, [0, 1]], indices.reshape(-1, 3)[:, [1, 2]], indices.reshape(-1, 3)[:, [2, 0]])), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        np.testing.assert_array_equal(counts, 2)

    def test_builder_mesh_pose_and_static_geometry(self):
        terrain = self.terrain('''<mujoco><asset>
          <hfield name="h" nrow="2" ncol="2" size="1 1 1 .1" elevation="0 1 0 0"/>
          </asset><worldbody>
          <geom name="floor" type="plane" size="0 0 .1" pos="0 0 -.2" group="2"/>
          <geom name="hfield" type="hfield" hfield="h" pos="2 3 .4" group="2"/>
          </worldbody></mujoco>''', visual_offset=[10, 20, 30])
        builder = newton.ModelBuilder()
        terrain.add_to_builder(builder)
        self.assertEqual(builder.shape_count, 2)
        np.testing.assert_allclose(np.asarray(builder.shape_transform[0])[:3], [10, 20, 29.8], atol=2e-6)
        np.testing.assert_allclose(np.asarray(builder.shape_transform[1])[:3], [12, 23, 30.4], atol=2e-6)
        self.assertEqual(builder.shape_body, [-1, -1])
        model = builder.finalize(device="cpu")
        self.assertEqual(model.shape_count, 2)
        self.assertEqual(model.body_count, 0)

    def test_primitives_and_tilted_plane_with_distant_query(self):
        terrain = self.terrain('''<mujoco><compiler angle="radian"/><worldbody>
          <geom name="floor" type="plane" size="0 0 .1" euler="0 -.2 0" group="2"/>
          <geom name="sphere" type="sphere" pos="0 0 2" size=".5" group="2"/>
          <geom name="cylinder" type="cylinder" pos="2 0 2" size=".5 .5" group="2"/>
          <geom name="capsule" type="capsule" pos="4 0 2" size=".5 .5" group="2"/>
          <geom name="ellipsoid" type="ellipsoid" pos="6 0 2" size=".2 .3 .4" group="2"/>
          </worldbody></mujoco>''')
        np.testing.assert_allclose(terrain.height_at([[0, 0], [2, 0], [4, 0], [6, 0]]), [2.5, 2.5, 3, 2.4])
        self.assertAlmostEqual(terrain.height_at([1000, 0]), 1000 * np.tan(.2))
        builder = newton.ModelBuilder()
        terrain.add_to_builder(builder)
        self.assertEqual(builder.shape_count, 5)
        with self.assertRaisesRegex(ValueError, "Use --viewer gl"):
            terrain.mesh_specs()
        # Curved primitives retain their own exact native shapes in Newton;
        # the optional offline tessellations also use centered MuJoCo frames.
        for index, maximum in zip(terrain.geom_ids[1:], [.5, .5, 1.0, .4]):
            vertices, _ = terrain._local_mesh(index)
            self.assertAlmostEqual(float(vertices[:, 2].max()), maximum, places=6)
            self.assertAlmostEqual(float(vertices[:, 2].min()), -maximum, places=6)

    def test_compiled_mesh_asset_transform(self):
        terrain = self.terrain('''<mujoco><compiler angle="radian"/><asset>
          <mesh name="ramp" vertex="0 -1 0 2 -1 0 2 -1 1 0 1 0 2 1 0 2 1 1"
                face="0 1 2 3 5 4 0 3 4 0 4 1 1 4 5 1 5 2 0 2 5 0 5 3"/>
          </asset><worldbody><body pos="3 4 .5" euler="0 0 1.5707963267948966">
          <geom name="ramp" type="mesh" mesh="ramp" group="2"/></body></worldbody></mujoco>''')
        self.assertAlmostEqual(terrain.height_at([3, 5]), 1.0, places=6)
        _, vertices, _ = terrain.mesh_specs()[0]
        np.testing.assert_allclose(vertices.min(axis=0), [2, 4, .5], atol=1e-6)
        np.testing.assert_allclose(vertices.max(axis=0), [4, 6, 1.5], atol=1e-6)

    def test_no_hit_baseline_arrays_and_invalid_inputs(self):
        xml = '<mujoco><worldbody><geom type="box" size="1 1 .1" group="2"/></worldbody></mujoco>'
        terrain = self.terrain(xml, base_height=-.2, no_hit_height=-.3)
        self.assertIsInstance(terrain.height_at([0, 0]), float)
        self.assertEqual(terrain.base_height, -.2)
        self.assertEqual(terrain.height_at([5, 5]), -.3)
        self.assertEqual(terrain.height_at(np.zeros((2, 3, 2))).shape, (2, 3))
        self.assertEqual(terrain.normal_at(np.zeros((2, 3, 2))).shape, (2, 3, 3))
        np.testing.assert_array_equal(terrain.normal_at([5, 5]), [0, 0, 1])
        for invalid in [0, [1], [1, 2, 3, 4], [np.nan, 0]]:
            with self.assertRaises(ValueError):
                terrain.height_at(invalid)
        for groups in [[], [-1], [6], [2.0], "2"]:
            with self.assertRaisesRegex(ValueError, "geom_groups"):
                self.terrain(xml, geom_groups=groups)
        with self.assertRaisesRegex(ValueError, "No static collision"):
            self.terrain(xml, geom_groups=[1])


if __name__ == "__main__":
    unittest.main()
