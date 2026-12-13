# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static MuJoCo scene terrain, queried in XML coordinates and rendered by Newton.

MuJoCo compiles the complete scene so includes, asset paths, heightfield row order,
normalization, mesh frames and nested body transforms retain their original meaning.
Only the selected static collision geoms participate in terrain queries or rendering.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import newton
import numpy as np
import warp as wp


@dataclass(frozen=True)
class MujocoTerrainConfig:
    xml_path: str
    geom_groups: tuple[int, ...] = (2,)
    base_height: float = 0.0
    no_hit_height: float = 0.0
    body_height_scale: float = 1.0
    foot_height_scale: float = 1.0
    foot_clearance: float = 0.0
    visual_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


class MujocoTerrain:
    """Causal vertical surface queries against selected static MJCF collision geoms.

    ``raw`` is the terrain configuration dictionary, with ``xml_path`` required
    and ``geom_groups`` defaulting to ``[2]``. Query positions are in the XML world
    frame. ``visual_offset`` only translates displayed geometry, matching the
    existing terrain classes; it never translates motion or ray coordinates.

    A height query returns the topmost selected surface, or ``no_hit_height``
    (default: ``base_height``) outside the terrain. This is a 2.5D walking surface
    interface: overhangs/multiple floors cannot be selected by the query's Z.
    """

    def __init__(self, raw: dict, visual_offset=(0.0, 0.0, 0.0)):
        xml_path = raw.get("xml_path")
        if not xml_path:
            raise ValueError("[ERROR]: MuJoCo terrain requires terrain.xml_path.")
        path = Path(xml_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"[ERROR]: Terrain XML does not exist: {path}")

        groups = raw.get("geom_groups", [2])
        if not isinstance(groups, (list, tuple)) or not groups or any(
            isinstance(group, bool) or not isinstance(group, int) or not 0 <= group <= 5
            for group in groups
        ):
            raise ValueError("[ERROR]: terrain.geom_groups must be a nonempty list of integers in [0, 5].")
        offset = tuple(float(value) for value in raw.get("visual_offset", visual_offset))
        if len(offset) != 3 or not np.all(np.isfinite(offset)):
            raise ValueError("[ERROR]: terrain.visual_offset must contain finite [x, y, z].")
        base = float(raw.get("base_height", 0.0))
        self.config = MujocoTerrainConfig(
            xml_path=str(path),
            geom_groups=tuple(groups),
            base_height=base,
            no_hit_height=float(raw.get("no_hit_height", base)),
            body_height_scale=float(raw.get("body_height_scale", 1.0)),
            foot_height_scale=float(raw.get("foot_height_scale", 1.0)),
            foot_clearance=float(raw.get("foot_clearance", 0.0)),
            visual_offset=offset,
        )
        if not np.all(np.isfinite([
            base, self.config.no_hit_height, self.config.body_height_scale,
            self.config.foot_height_scale, self.config.foot_clearance,
        ])):
            raise ValueError("[ERROR]: MuJoCo terrain heights and scales must be finite.")

        try:
            self._model = mujoco.MjModel.from_xml_path(str(path))
        except ValueError as error:
            raise ValueError(f"[ERROR]: Could not compile terrain XML {path}: {error}") from error
        self._data = mujoco.MjData(self._model)
        mujoco.mj_forward(self._model, self._data)
        model = self._model

        # mj_ray's flg_static includes static geoms, rather than excluding dynamic
        # ones. Check every ancestor explicitly, including mocap-driven bodies.
        static_bodies = np.ones(model.nbody, dtype=bool)
        for body in range(1, model.nbody):
            static_bodies[body] = (
                static_bodies[model.body_parentid[body]]
                and model.body_jntnum[body] == 0
                and model.body_mocapid[body] < 0
            )
        selected = (
            np.isin(model.geom_group, groups)
            & static_bodies[model.geom_bodyid]
            & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
        )
        self.geom_ids = tuple(int(index) for index in np.flatnonzero(selected))
        self.geom_names = tuple(
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, index) or f"terrain_geom_{index}"
            for index in self.geom_ids
        )
        if not self.geom_ids:
            raise ValueError(
                f"[ERROR]: No static collision terrain geoms in groups {list(groups)} in {path}. "
                "Set terrain.geom_groups to the ground/terrain collision groups in this XML."
            )
        supported = {
            mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_HFIELD,
            mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE,
            mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_CYLINDER,
            mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_MESH,
        }
        for index, name in zip(self.geom_ids, self.geom_names):
            if model.geom_type[index] not in supported:
                raise ValueError(f"[ERROR]: Unsupported MuJoCo terrain geometry '{name}', type {model.geom_type[index]}.")
        self._colors = {}
        for index in self.geom_ids:
            material = model.geom_matid[index]
            color = model.mat_rgba[material] if material >= 0 else model.geom_rgba[index]
            self._colors[index] = tuple(float(value) for value in color[:3])

        # This is a private compiled model: repurpose groups solely for ray
        # filtering. Hidden collision geometry must still support the feet.
        model.geom_group[:] = 5
        model.geom_group[list(self.geom_ids)] = 2
        model.geom_rgba[list(self.geom_ids), 3] = 1.0
        model.geom_matid[list(self.geom_ids)] = -1
        self._ray_groups = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)
        self._ray_direction = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self._ray_height = max(
            self.base_height, self.config.no_hit_height,
            *(float(self._data.geom_xpos[index, 2] + model.geom_rbound[index]) for index in self.geom_ids),
        ) + 1.0
        self._planes = tuple(
            (self._data.geom_xpos[index].copy(), self._data.geom_xmat[index].reshape(3, 3)[:, 2].copy())
            for index in self.geom_ids
            if model.geom_type[index] == mujoco.mjtGeom.mjGEOM_PLANE
        )
        self._mesh_cache = {}

    @property
    def base_height(self) -> float:
        return self.config.base_height

    def _sample(self, positions):
        positions = np.asarray(positions, dtype=np.float64)
        if positions.ndim == 0 or positions.shape[-1] not in (2, 3):
            raise ValueError("[ERROR]: Terrain positions must have shape (..., 2) or (..., 3).")
        if not np.all(np.isfinite(positions)):
            raise ValueError("[ERROR]: Terrain positions must be finite.")
        shape = positions.shape[:-1]
        points = positions.reshape(-1, positions.shape[-1])
        heights = np.full(len(points), self.config.no_hit_height, dtype=np.float64)
        normals = np.zeros((len(points), 3), dtype=np.float64)
        normals[:, 2] = 1.0
        hit_geom = np.empty(1, dtype=np.int32)
        for index, point in enumerate(points):
            ray_height = self._ray_height
            # An infinite tilted plane has no globally bounded maximum Z.
            for origin, normal in self._planes:
                if abs(normal[2]) > 1.0e-10:
                    plane_height = origin[2] - np.dot(normal[:2], point[:2] - origin[:2]) / normal[2]
                    ray_height = max(ray_height, float(plane_height) + 1.0)
            start = np.array([point[0], point[1], ray_height], dtype=np.float64)
            normal = np.zeros(3, dtype=np.float64)
            distance = mujoco.mj_ray(
                self._model, self._data, start, self._ray_direction,
                self._ray_groups, 1, -1, hit_geom, normal,
            )
            if distance >= 0.0:
                heights[index] = ray_height - distance
                length = np.linalg.norm(normal)
                if length > 1.0e-10:
                    normals[index] = normal / length * (-1.0 if normal[2] < 0.0 else 1.0)
        return heights.reshape(shape), normals.reshape((*shape, 3))

    def height_at(self, positions, *, smooth_transition: bool = False):
        """Return exact collision height; temporal smoothing belongs to the adapter."""
        del smooth_transition
        heights, _ = self._sample(positions)
        return float(heights) if heights.ndim == 0 else heights

    def normal_at(self, positions):
        """Return upward unit surface normals, or +Z when the ray misses."""
        return self._sample(positions)[1]

    def adjust_ik_targets(self, targets, joint_names: list[str]):
        from soma_retargeter.terrain import _adjust_heightfield_ik_targets

        return _adjust_heightfield_ik_targets(self, targets, joint_names)

    def _hfield_mesh(self, index):
        model = self._model
        asset = model.geom_dataid[index]
        rows, columns = int(model.hfield_nrow[asset]), int(model.hfield_ncol[asset])
        size = model.hfield_size[asset]
        address = model.hfield_adr[asset]
        # Compiled data is normalized and runs from -Y to +Y already. Do not
        # reinterpret XML elevation strings or flip the compiled array again.
        elevation = model.hfield_data[address:address + rows * columns].reshape(rows, columns)
        x, y = np.meshgrid(np.linspace(-size[0], size[0], columns), np.linspace(-size[1], size[1], rows))
        top = np.column_stack((x.ravel(), y.ravel(), elevation.ravel() * size[2]))
        sw = (np.arange(rows - 1)[:, None] * columns + np.arange(columns - 1)).ravel()
        # MuJoCo splits every cell along its southwest-to-northeast diagonal.
        faces = np.concatenate((
            np.column_stack((sw, sw + 1, sw + columns + 1)),
            np.column_stack((sw, sw + columns + 1, sw + columns)),
        ))
        border = np.concatenate((
            np.arange(columns),
            np.arange(2 * columns - 1, rows * columns, columns),
            np.arange(rows * columns - 2, (rows - 1) * columns - 1, -1),
            np.arange((rows - 2) * columns, 0, -columns),
        ))
        bottom = top[border].copy()
        bottom[:, 2] = -size[3]
        vertices = np.concatenate((top, bottom, [[0.0, 0.0, -size[3]]]))
        lower = np.arange(len(border)) + len(top)
        following = np.roll(np.arange(len(border)), -1)
        faces = np.concatenate((
            faces,
            np.column_stack((border, lower, lower[following])),
            np.column_stack((border, lower[following], border[following])),
            np.column_stack((np.full(len(border), len(vertices) - 1), lower[following], lower)),
        ))
        return vertices, faces.ravel()

    def _local_mesh(self, index):
        if index in self._mesh_cache:
            return self._mesh_cache[index]
        model = self._model
        kind = model.geom_type[index]
        if kind == mujoco.mjtGeom.mjGEOM_HFIELD:
            vertices, indices = self._hfield_mesh(index)
        elif kind == mujoco.mjtGeom.mjGEOM_MESH:
            asset = model.geom_dataid[index]
            vertex_start, face_start = model.mesh_vertadr[asset], model.mesh_faceadr[asset]
            vertices = model.mesh_vert[vertex_start:vertex_start + model.mesh_vertnum[asset]].copy()
            indices = model.mesh_face[face_start:face_start + model.mesh_facenum[asset]].ravel().copy()
        else:
            # Used only by the optional offline mesh export. Newton receives exact
            # primitive shapes through add_to_builder below.
            import trimesh

            size = model.geom_size[index]
            if kind == mujoco.mjtGeom.mjGEOM_BOX:
                mesh = trimesh.creation.box(extents=2.0 * size)
            elif kind in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                mesh = trimesh.creation.icosphere(subdivisions=3)
                mesh.apply_scale(size if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID else size[0])
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                mesh = trimesh.creation.cylinder(radius=size[0], height=2.0 * size[1], sections=48)
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                mesh = trimesh.creation.capsule(radius=size[0], height=2.0 * size[1], count=[24, 48])
            else:
                raise ValueError(f"[ERROR]: Unsupported MuJoCo terrain geom type {kind} at index {index}.")
            vertices, indices = mesh.vertices, mesh.faces.ravel()
        result = np.asarray(vertices, dtype=np.float32), np.asarray(indices, dtype=np.int32)
        self._mesh_cache[index] = result
        return result

    def box_specs(self):
        """Boxes export as meshes to retain arbitrary XML rotations."""
        return []

    def mesh_specs(self):
        """Export non-plane geometry in display coordinates for the offline viewer.

        Plane geometry is added exactly by ``add_to_builder``. The existing offline
        renderer supplies its own horizontal ground at ``base_height``.
        """
        specs = []
        for index, name in zip(self.geom_ids, self.geom_names):
            if self._model.geom_type[index] == mujoco.mjtGeom.mjGEOM_PLANE:
                normal = self._data.geom_xmat[index].reshape(3, 3)[:, 2]
                displayed_height = self._data.geom_xpos[index, 2] + self.config.visual_offset[2]
                if not np.allclose(normal, [0, 0, 1], atol=1e-8) or not np.isclose(displayed_height, self.base_height):
                    raise ValueError(
                        f"[ERROR]: XML plane '{name}' cannot be represented by the offline renderer's "
                        "horizontal base_height floor. Use --viewer gl for the original XML geometry."
                    )
                continue
            vertices, indices = self._local_mesh(index)
            rotation = self._data.geom_xmat[index].reshape(3, 3)
            translation = self._data.geom_xpos[index] + self.config.visual_offset
            specs.append((name, (vertices @ rotation.T + translation).astype(np.float32), indices.copy()))
        return specs

    def add_to_builder(self, builder: newton.ModelBuilder) -> None:
        """Add only selected static collision terrain, preserving its world poses."""
        for index, name in zip(self.geom_ids, self.geom_names):
            size = self._model.geom_size[index]
            kind = self._model.geom_type[index]
            position = self._data.geom_xpos[index] + self.config.visual_offset
            quaternion = np.empty(4, dtype=np.float64)
            mujoco.mju_mat2Quat(quaternion, self._data.geom_xmat[index])
            transform = wp.transform(wp.vec3(*position), wp.quat(*quaternion[1:], quaternion[0]))
            friction = self._model.geom_friction[index]
            config = newton.ModelBuilder.ShapeConfig(
                mu=float(friction[0]), mu_torsional=float(friction[1]), mu_rolling=float(friction[2]),
            )
            kwargs = dict(body=-1, xform=transform, cfg=config, label=name)
            if kind == mujoco.mjtGeom.mjGEOM_PLANE:
                # MuJoCo plane sizes only control display: collision is infinite.
                builder.add_shape_plane(width=0.0, length=0.0, **kwargs)
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                builder.add_shape_box(hx=float(size[0]), hy=float(size[1]), hz=float(size[2]), **kwargs)
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                builder.add_shape_sphere(radius=float(size[0]), **kwargs)
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                builder.add_shape_cylinder(radius=float(size[0]), half_height=float(size[1]), **kwargs)
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                builder.add_shape_capsule(radius=float(size[0]), half_height=float(size[1]), **kwargs)
            elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                builder.add_shape_ellipsoid(a=float(size[0]), b=float(size[1]), c=float(size[2]), **kwargs)
            else:
                vertices, indices = self._local_mesh(index)
                mesh = newton.Mesh(vertices, indices, compute_inertia=False, is_solid=True, color=self._colors[index])
                builder.add_shape_mesh(mesh=mesh, **kwargs)
