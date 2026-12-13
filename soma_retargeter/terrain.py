# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from dataclasses import dataclass

import newton
import numpy as np
import warp as wp


@dataclass(frozen=True)
class StairTerrainConfig:
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction: tuple[float, float] = (1.0, 0.0)
    step_count: int = 8
    step_width: float = 1.2
    step_depth: float = 0.30
    step_height: float = 0.16
    top_platform_depth: float = 1.0
    descending: bool = False
    foot_clearance: float = 0.0
    body_height_scale: float = 1.0
    foot_height_scale: float = 1.0
    body_transition_width: float = 0.15
    friction: float = 1.0
    visual_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class SlopeTerrainConfig:
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction: tuple[float, float] = (1.0, 0.0)
    length: float = 3.0
    width: float = 1.2
    height: float = 1.0
    top_platform_depth: float = 1.0
    descending: bool = False
    foot_clearance: float = 0.0
    body_height_scale: float = 1.0
    foot_height_scale: float = 1.0
    friction: float = 1.0
    visual_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


def _adjust_heightfield_ik_targets(terrain, targets, joint_names: list[str]):
    adjusted = np.asarray(targets, dtype=np.float32).copy()
    if adjusted.ndim not in (2, 3) or adjusted.shape[-1] != 7:
        raise ValueError(
            f"[ERROR]: IK targets must have shape (joints, 7) or (frames, joints, 7), got {adjusted.shape}."
        )
    if adjusted.shape[-2] != len(joint_names):
        raise ValueError(
            f"[ERROR]: IK target joint count {adjusted.shape[-2]} does not match names {len(joint_names)}."
        )

    root_candidates = ("Hips", "pelvis", "Pelvis", "root", "Root")
    root_index = next(
        (joint_names.index(name) for name in root_candidates if name in joint_names),
        0,
    )
    root_heights = terrain.height_at(
        adjusted[..., root_index, 0:3],
        smooth_transition=True,
    )
    body_delta = (root_heights - terrain.base_height) * terrain.config.body_height_scale
    adjusted[..., :, 2] += np.expand_dims(body_delta, axis=-1)

    foot_names = (
        "LeftFoot",
        "RightFoot",
        "LEFT_FOOT",
        "RIGHT_FOOT",
        "left_foot",
        "right_foot",
    )
    for foot_name in foot_names:
        if foot_name not in joint_names:
            continue
        foot_index = joint_names.index(foot_name)
        foot_height = terrain.height_at(adjusted[..., foot_index, 0:3])
        foot_delta = (
            foot_height - terrain.base_height
        ) * terrain.config.foot_height_scale
        adjusted[..., foot_index, 2] += (
            foot_delta - body_delta + terrain.config.foot_clearance
        )

    return adjusted


class StairTerrain:
    """Static staircase geometry plus terrain-aware IK target projection."""

    def __init__(self, config: StairTerrainConfig):
        self.config = config
        direction = np.asarray(config.direction, dtype=np.float32)
        norm = float(np.linalg.norm(direction))
        if norm <= 1.0e-8:
            raise ValueError("[ERROR]: Stair terrain direction must be non-zero.")
        self.direction = direction / norm
        self.lateral_direction = np.asarray(
            [-self.direction[1], self.direction[0]], dtype=np.float32
        )

        if config.step_count <= 0:
            raise ValueError("[ERROR]: Stair terrain step_count must be positive.")
        if (
            config.step_width <= 0.0
            or config.step_depth <= 0.0
            or config.step_height <= 0.0
        ):
            raise ValueError(
                "[ERROR]: Stair width, depth, and height must be positive."
            )
        if config.top_platform_depth < 0.0:
            raise ValueError("[ERROR]: Stair top_platform_depth cannot be negative.")
        if config.body_transition_width < 0.0:
            raise ValueError("[ERROR]: Stair body_transition_width cannot be negative.")

    @property
    def base_height(self) -> float:
        return float(self.config.origin[2])

    @property
    def top_height(self) -> float:
        return self.base_height + self.config.step_count * self.config.step_height

    def _project_positions(
        self, positions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        xy = positions[..., :2]
        origin_xy = np.asarray(self.config.origin[:2], dtype=np.float32)
        relative_xy = xy - origin_xy
        progress = np.sum(relative_xy * self.direction, axis=-1)
        lateral = np.sum(relative_xy * self.lateral_direction, axis=-1)
        return progress, lateral

    def height_at(self, positions, *, smooth_transition: bool = False):
        """Return stair surface height for one position or an array of positions."""
        positions = np.asarray(positions, dtype=np.float32)
        if positions.shape[-1] < 2:
            raise ValueError(
                "[ERROR]: Terrain positions must have at least x/y coordinates."
            )

        progress, lateral = self._project_positions(positions)
        inside_width = np.abs(lateral) <= self.config.step_width * 0.5

        if smooth_transition and self.config.body_transition_width > 0.0:
            half_width = self.config.body_transition_width * 0.5
            if self.config.descending:
                levels = np.full_like(
                    progress, float(self.config.step_count), dtype=np.float32
                )
                edge_indices = range(1, self.config.step_count + 1)
                level_delta = -1.0
            else:
                levels = np.zeros_like(progress, dtype=np.float32)
                edge_indices = range(self.config.step_count)
                level_delta = 1.0

            for edge_index in edge_indices:
                edge = edge_index * self.config.step_depth
                alpha = np.clip(
                    (progress - (edge - half_width))
                    / self.config.body_transition_width,
                    0.0,
                    1.0,
                )
                smooth_alpha = alpha * alpha * (3.0 - 2.0 * alpha)
                levels += level_delta * smooth_alpha
        else:
            # Keep positions that lie numerically on a riser assigned to the
            # tread after that edge despite float32 round-off.
            step_coordinate = progress / self.config.step_depth + 1.0e-6
            if self.config.descending:
                levels = self.config.step_count - np.floor(step_coordinate)
            else:
                levels = np.floor(step_coordinate) + 1.0
            levels = np.clip(levels, 0.0, float(self.config.step_count))

        heights = self.base_height + levels * self.config.step_height
        heights = np.where(inside_width, heights, self.base_height)
        if heights.ndim == 0:
            return float(heights)
        return heights.astype(np.float32)

    def adjust_ik_targets(self, targets, joint_names: list[str]):
        """Offset body and foot IK positions using the staircase height under each target."""
        return _adjust_heightfield_ik_targets(self, targets, joint_names)

    def box_specs(self):
        """Return stair boxes as ``(name, center, half_extents, yaw)`` tuples."""
        visual_offset = np.asarray(self.config.visual_offset, dtype=np.float32)
        origin = np.asarray(self.config.origin, dtype=np.float32) + visual_offset
        yaw = math.atan2(float(self.direction[1]), float(self.direction[0]))
        boxes = []

        for step_index in range(self.config.step_count):
            if self.config.descending:
                top_height = (
                    self.config.step_count - step_index
                ) * self.config.step_height
            else:
                top_height = (step_index + 1) * self.config.step_height
            center_progress = (step_index + 0.5) * self.config.step_depth
            center_xy = origin[:2] + self.direction * center_progress
            boxes.append(
                (
                    f"stair_step_{step_index:02d}",
                    (
                        float(center_xy[0]),
                        float(center_xy[1]),
                        float(origin[2] + top_height * 0.5),
                    ),
                    (
                        self.config.step_depth * 0.5,
                        self.config.step_width * 0.5,
                        top_height * 0.5,
                    ),
                    yaw,
                )
            )

        if self.config.top_platform_depth > 0.0:
            total_depth = self.config.step_count * self.config.step_depth
            if self.config.descending:
                center_progress = -self.config.top_platform_depth * 0.5
            else:
                center_progress = total_depth + self.config.top_platform_depth * 0.5
            center_xy = origin[:2] + self.direction * center_progress
            total_height = self.config.step_count * self.config.step_height
            boxes.append(
                (
                    "stair_top_platform",
                    (
                        float(center_xy[0]),
                        float(center_xy[1]),
                        float(origin[2] + total_height * 0.5),
                    ),
                    (
                        self.config.top_platform_depth * 0.5,
                        self.config.step_width * 0.5,
                        total_height * 0.5,
                    ),
                    yaw,
                )
            )
        return boxes

    def mesh_specs(self):
        return []

    def add_to_builder(self, builder: newton.ModelBuilder) -> None:
        """Add a ground plane and tread boxes as static Newton geometry."""
        visual_offset = np.asarray(self.config.visual_offset, dtype=np.float32)
        origin = np.asarray(self.config.origin, dtype=np.float32) + visual_offset
        shape_config = newton.ModelBuilder.ShapeConfig(mu=self.config.friction)

        builder.add_ground_plane(
            height=float(origin[2]), cfg=shape_config, label="stair_ground"
        )
        for name, center, half_extents, yaw in self.box_specs():
            builder.add_shape_box(
                -1,
                xform=wp.transform(
                    wp.vec3(*center),
                    wp.quat_rpy(0.0, 0.0, yaw),
                ),
                hx=half_extents[0],
                hy=half_extents[1],
                hz=half_extents[2],
                cfg=shape_config,
                label=name,
            )


class SlopeTerrain:
    """Static ramp geometry plus causal, terrain-aware IK target projection."""

    def __init__(self, config: SlopeTerrainConfig):
        self.config = config
        direction = np.asarray(config.direction, dtype=np.float32)
        norm = float(np.linalg.norm(direction))
        if norm <= 1.0e-8:
            raise ValueError("[ERROR]: Slope terrain direction must be non-zero.")
        self.direction = direction / norm
        self.lateral_direction = np.asarray(
            [-self.direction[1], self.direction[0]], dtype=np.float32
        )
        if config.length <= 0.0 or config.width <= 0.0 or config.height <= 0.0:
            raise ValueError(
                "[ERROR]: Slope length, width, and height must be positive."
            )
        if config.top_platform_depth < 0.0:
            raise ValueError("[ERROR]: Slope top_platform_depth cannot be negative.")

    @property
    def base_height(self) -> float:
        return float(self.config.origin[2])

    @property
    def top_height(self) -> float:
        return self.base_height + self.config.height

    def _project_positions(
        self, positions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        xy = positions[..., :2]
        origin_xy = np.asarray(self.config.origin[:2], dtype=np.float32)
        relative_xy = xy - origin_xy
        progress = np.sum(relative_xy * self.direction, axis=-1)
        lateral = np.sum(relative_xy * self.lateral_direction, axis=-1)
        return progress, lateral

    def height_at(self, positions, *, smooth_transition: bool = False):
        """Return the ramp height using only the current x/y position."""
        del smooth_transition
        positions = np.asarray(positions, dtype=np.float32)
        if positions.shape[-1] < 2:
            raise ValueError(
                "[ERROR]: Terrain positions must have at least x/y coordinates."
            )
        progress, lateral = self._project_positions(positions)
        alpha = np.clip(progress / self.config.length, 0.0, 1.0)
        if self.config.descending:
            alpha = 1.0 - alpha
        heights = self.base_height + alpha * self.config.height
        heights = np.where(
            np.abs(lateral) <= self.config.width * 0.5,
            heights,
            self.base_height,
        )
        if heights.ndim == 0:
            return float(heights)
        return heights.astype(np.float32)

    def adjust_ik_targets(self, targets, joint_names: list[str]):
        """Offset body and foot IK positions using the ramp height at this frame."""
        return _adjust_heightfield_ik_targets(self, targets, joint_names)

    def box_specs(self):
        """Return the upper platform box, when configured."""
        if self.config.top_platform_depth <= 0.0:
            return []
        visual_offset = np.asarray(self.config.visual_offset, dtype=np.float32)
        origin = np.asarray(self.config.origin, dtype=np.float32) + visual_offset
        if self.config.descending:
            center_progress = -self.config.top_platform_depth * 0.5
        else:
            center_progress = self.config.length + self.config.top_platform_depth * 0.5
        center_xy = origin[:2] + self.direction * center_progress
        yaw = math.atan2(float(self.direction[1]), float(self.direction[0]))
        return [
            (
                "slope_top_platform",
                (
                    float(center_xy[0]),
                    float(center_xy[1]),
                    float(origin[2] + self.config.height * 0.5),
                ),
                (
                    self.config.top_platform_depth * 0.5,
                    self.config.width * 0.5,
                    self.config.height * 0.5,
                ),
                yaw,
            )
        ]

    def mesh_specs(self):
        """Return a solid triangular-prism ramp mesh in world coordinates."""
        visual_offset = np.asarray(self.config.visual_offset, dtype=np.float32)
        origin = np.asarray(self.config.origin, dtype=np.float32) + visual_offset
        if self.config.descending:
            low_xy = origin[:2] + self.direction * self.config.length
            high_xy = origin[:2]
        else:
            low_xy = origin[:2]
            high_xy = origin[:2] + self.direction * self.config.length
        lateral = self.lateral_direction * (self.config.width * 0.5)
        base_z = float(origin[2])
        top_z = base_z + self.config.height
        vertices = np.asarray(
            [
                [*(low_xy - lateral), base_z],
                [*(high_xy - lateral), base_z],
                [*(high_xy - lateral), top_z],
                [*(low_xy + lateral), base_z],
                [*(high_xy + lateral), base_z],
                [*(high_xy + lateral), top_z],
            ],
            dtype=np.float32,
        )
        indices = np.asarray(
            [
                0,
                1,
                2,
                3,
                5,
                4,
                0,
                3,
                4,
                0,
                4,
                1,
                1,
                4,
                5,
                1,
                5,
                2,
                0,
                2,
                5,
                0,
                5,
                3,
            ],
            dtype=np.int32,
        )
        return [("slope_ramp", vertices, indices)]

    def add_to_builder(self, builder: newton.ModelBuilder) -> None:
        """Add a ground plane, solid ramp mesh, and upper platform."""
        visual_offset = np.asarray(self.config.visual_offset, dtype=np.float32)
        origin = np.asarray(self.config.origin, dtype=np.float32) + visual_offset
        shape_config = newton.ModelBuilder.ShapeConfig(mu=self.config.friction)
        builder.add_ground_plane(
            height=float(origin[2]), cfg=shape_config, label="slope_ground"
        )
        for name, vertices, indices in self.mesh_specs():
            builder.add_shape_mesh(
                -1,
                mesh=newton.Mesh(vertices, indices, is_solid=True),
                cfg=shape_config,
                label=name,
            )
        for name, center, half_extents, yaw in self.box_specs():
            builder.add_shape_box(
                -1,
                xform=wp.transform(
                    wp.vec3(*center),
                    wp.quat_rpy(0.0, 0.0, yaw),
                ),
                hx=half_extents[0],
                hy=half_extents[1],
                hz=half_extents[2],
                cfg=shape_config,
                label=name,
            )


def terrain_from_config(
    config: dict, default_visual_offset=(0.0, 0.0, 0.0)
):
    """Build an optional terrain from an application config dictionary."""
    raw = config.get("terrain")
    if raw is None or raw is False:
        return None
    if not isinstance(raw, dict):
        raise ValueError("[ERROR]: terrain must be a JSON object or false.")
    if not bool(raw.get("enabled", True)):
        return None
    terrain_type = str(raw.get("type", "stairs")).strip().lower()
    if terrain_type in ("mujoco", "xml"):
        from soma_retargeter.xml_terrain import MujocoTerrain

        return MujocoTerrain(raw, visual_offset=raw.get("visual_offset", default_visual_offset))
    if terrain_type not in ("stairs", "slope", "ramp"):
        raise ValueError(
            f"[ERROR]: Unsupported terrain type '{terrain_type}'. Expected 'stairs', 'slope', or 'mujoco'."
        )

    visual_offset = raw.get("visual_offset", default_visual_offset)
    if terrain_type in ("slope", "ramp"):
        terrain_config = SlopeTerrainConfig(
            origin=tuple(float(value) for value in raw.get("origin", [0.0, 0.0, 0.0])),
            direction=tuple(float(value) for value in raw.get("direction", [1.0, 0.0])),
            length=float(raw.get("length", 3.0)),
            width=float(raw.get("width", 1.2)),
            height=float(raw.get("height", 1.0)),
            top_platform_depth=float(raw.get("top_platform_depth", 1.0)),
            descending=bool(raw.get("descending", False)),
            foot_clearance=float(raw.get("foot_clearance", 0.0)),
            body_height_scale=float(raw.get("body_height_scale", 1.0)),
            foot_height_scale=float(raw.get("foot_height_scale", 1.0)),
            friction=float(raw.get("friction", 1.0)),
            visual_offset=tuple(float(value) for value in visual_offset),
        )
        if len(terrain_config.origin) != 3:
            raise ValueError("[ERROR]: terrain.origin must contain [x, y, z].")
        if len(terrain_config.direction) != 2:
            raise ValueError("[ERROR]: terrain.direction must contain [x, y].")
        if len(terrain_config.visual_offset) != 3:
            raise ValueError("[ERROR]: terrain.visual_offset must contain [x, y, z].")
        return SlopeTerrain(terrain_config)

    terrain_config = StairTerrainConfig(
        origin=tuple(float(value) for value in raw.get("origin", [0.0, 0.0, 0.0])),
        direction=tuple(float(value) for value in raw.get("direction", [1.0, 0.0])),
        step_count=int(raw.get("step_count", 8)),
        step_width=float(raw.get("step_width", 1.2)),
        step_depth=float(raw.get("step_depth", 0.30)),
        step_height=float(raw.get("step_height", 0.16)),
        top_platform_depth=float(raw.get("top_platform_depth", 1.0)),
        descending=bool(raw.get("descending", False)),
        foot_clearance=float(raw.get("foot_clearance", 0.0)),
        body_height_scale=float(raw.get("body_height_scale", 1.0)),
        foot_height_scale=float(raw.get("foot_height_scale", 1.0)),
        body_transition_width=float(raw.get("body_transition_width", 0.15)),
        friction=float(raw.get("friction", 1.0)),
        visual_offset=tuple(float(value) for value in visual_offset),
    )
    if len(terrain_config.origin) != 3:
        raise ValueError("[ERROR]: terrain.origin must contain [x, y, z].")
    if len(terrain_config.direction) != 2:
        raise ValueError("[ERROR]: terrain.direction must contain [x, y].")
    if len(terrain_config.visual_offset) != 3:
        raise ValueError("[ERROR]: terrain.visual_offset must contain [x, y, z].")
    return StairTerrain(terrain_config)
