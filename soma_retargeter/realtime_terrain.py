# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Causal terrain placement for a single, currently observed IK target frame.

Only terrain corrections are filtered: the animation's vertical foot lift and
joint rotations are retained. This is target placement, not a balance controller
or a collision guarantee for the solved robot. Discontinuous upward surfaces
take priority over smoothing at the current sampled sole footprint.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class _Spring:
    value: float
    velocity: float = 0.0

    def step(self, target: float, dt: float, smooth_time: float) -> float:
        # Exact critically damped solution for a constant target over this dt.
        if smooth_time <= 0.0:
            self.value, self.velocity = target, 0.0
            return target
        omega = 2.0 / smooth_time
        error = self.value - target
        impulse = self.velocity + omega * error
        decay = math.exp(-omega * dt)
        self.value = target + (error + impulse * dt) * decay
        self.velocity = (self.velocity - omega * impulse * dt) * decay
        return self.value


@dataclass
class _FootState:
    offset: _Spring
    planted: bool = False
    speed: float = math.inf
    weight: float = 0.0
    anchor: np.ndarray | None = None
    correction: np.ndarray | None = None


def _multiply_quaternions(a, b):
    """Hamilton product, with both quaternions in xyzw order."""
    return np.r_[a[3] * b[:3] + b[3] * a[:3] + np.cross(a[:3], b[:3]),
                 a[3] * b[3] - np.dot(a[:3], b[:3])]


def _slerp(a, b, amount):
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b, dot = -b, -dot
    dot = min(1.0, dot)
    if dot > 0.9995:
        result = a + amount * (b - a)
    else:
        angle = math.acos(dot)
        result = (math.sin((1.0 - amount) * angle) * a
                  + math.sin(amount * angle) * b) / math.sin(angle)
    return result / np.linalg.norm(result)


class CausalTerrainAdapter:
    """Stateful, bounded-work adaptation; instantiate/reset for each live stream.

    ``adjust`` accepts exactly one ``(joints, 7)`` frame (xyz, xyzw), in
    retarget coordinates, and a positive elapsed time in seconds. There is no
    clip argument, animation prepass, pose prediction, or future-frame access.
    The terrain may expose ``normal_at`` as well as ``height_at``.

    When rendering faster than the source rate, pass ``new_sample=False`` for
    repeated held poses and ``sample_dt`` as the elapsed source time on new
    observations. Contact decisions use source time; springs use render ``dt``.
    ``swing_probe_margin`` expands the current spatial terrain neighborhood of
    a moving, unplanted foot to encourage clearance before a riser. It does not
    extrapolate the foot's next pose or change grounded stance targets.

    ``source_ground_height`` is the source foot target's height when grounded
    (usually an ankle marker, not the sole). If omitted, the lowest foot target
    observed so far is used. Starting with both feet airborne cannot establish
    this height reliably; supply the calibration in that case. Scene visual
    offsets must be handled outside this adapter.

    Foot tilts are world-space corrections relative to the source's flat-ground
    orientation, avoiding assumptions about BVH local ankle axes. Raw animated
    heel/toe rotations remain present. The tilt limit applies to the correction.
    """

    DEFAULTS = {
        "enabled": True,
        "body_smooth_time": 0.12,
        "foot_smooth_time": 0.07,
        "normal_smooth_time": 0.10,
        "contact_blend_time": 0.05,
        "contact_enter_height": 0.035,
        "contact_exit_height": 0.075,
        "contact_enter_speed": 0.18,
        "contact_exit_speed": 0.35,
        "max_foot_lock_distance": 0.12,
        "foot_probe_radius": 0.035,
        "swing_probe_margin": 0.10,
        "max_foot_tilt_degrees": 35.0,
        "reset_distance": 0.8,
        "max_dt": 0.2,
        "align_feet": True,
        "lock_feet": True,
        "source_ground_height": None,
    }

    def __init__(self, terrain, joint_names, config: dict | None = None):
        self.terrain = terrain
        self.joint_names = list(joint_names)
        self.config = dict(self.DEFAULTS)
        if config is not None:
            unknown = set(config) - set(self.DEFAULTS)
            if unknown:
                raise ValueError(f"Unknown realtime terrain settings: {sorted(unknown)}")
            self.config.update(config)
        for key, value in self.config.items():
            if key in ("enabled", "align_feet", "lock_feet"):
                if not isinstance(value, bool):
                    raise ValueError(f"{key} must be a boolean")
            elif key == "source_ground_height":
                if value is not None and not math.isfinite(float(value)):
                    raise ValueError("source_ground_height must be finite")
            elif not math.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"{key} must be finite and nonnegative")
        for key in ("reset_distance", "max_dt", "max_foot_lock_distance"):
            if self.config[key] <= 0.0:
                raise ValueError(f"{key} must be positive")
        for suffix in ("height", "speed"):
            if self.config[f"contact_enter_{suffix}"] > self.config[f"contact_exit_{suffix}"]:
                raise ValueError(f"contact_enter_{suffix} must not exceed contact_exit_{suffix}")
        if self.config["max_foot_tilt_degrees"] > 85.0:
            raise ValueError("max_foot_tilt_degrees must be at most 85")
        roots = ("Hips", "pelvis", "Pelvis", "root", "Root")
        self.root_index = next((self.joint_names.index(n) for n in roots if n in self.joint_names), 0)
        feet = ("LeftFoot", "RightFoot", "LEFT_FOOT", "RIGHT_FOOT", "left_foot", "right_foot")
        self.foot_indices = [i for i, name in enumerate(self.joint_names) if name in feet]
        self.reset()

    def reset(self):
        """Discard contact/filter history after a seek, loop, or stream change."""
        self._previous = None
        self._previous_output = None
        self._body = None
        self._feet = {}
        self._ground_height = self.config["source_ground_height"]

    def _height(self, position, *, smooth=False):
        height = float(self.terrain.height_at(position, smooth_transition=smooth))
        if not math.isfinite(height):
            raise ValueError("Terrain returned a non-finite support height")
        return height

    def _support_height(self, position, *, margin=0.0):
        # Five probes over the *current* footprint; no future source positions.
        radius = self.config["foot_probe_radius"] + margin
        offsets = np.array(((0, 0), (radius, 0), (-radius, 0), (0, radius), (0, -radius)))
        points = np.repeat(position[None, :], 5, axis=0)
        points[:, :2] += offsets
        heights = np.asarray(self.terrain.height_at(points), dtype=np.float64)
        if not np.all(np.isfinite(heights)):
            raise ValueError("Terrain returned a non-finite support height")
        return float(np.max(heights))

    def _normal_correction(self, position):
        if hasattr(self.terrain, "normal_at"):
            normal = np.asarray(self.terrain.normal_at(position), dtype=np.float64)
        else:
            radius = 0.02
            samples = np.repeat(position[None, :], 4, axis=0)
            samples[:, :2] += ((radius, 0), (-radius, 0), (0, radius), (0, -radius))
            heights = np.asarray(self.terrain.height_at(samples), dtype=np.float64)
            # A riser discontinuity is not a ramp to align a sole to.
            if np.ptp(heights) > 0.06:
                return np.array((0.0, 0.0, 0.0, 1.0))
            normal = np.array((-(heights[0] - heights[1]) / (2 * radius),
                               -(heights[2] - heights[3]) / (2 * radius), 1.0))
        if normal.shape != (3,) or not np.all(np.isfinite(normal)) or np.linalg.norm(normal) < 1e-8:
            return np.array((0.0, 0.0, 0.0, 1.0))
        normal = normal / np.linalg.norm(normal)
        if normal[2] <= 0.0:
            return np.array((0.0, 0.0, 0.0, 1.0))
        angle = min(math.acos(float(np.clip(normal[2], -1.0, 1.0))),
                    math.radians(self.config["max_foot_tilt_degrees"]))
        axis = np.array((-normal[1], normal[0], 0.0))
        length = np.linalg.norm(axis)
        if length < 1e-8:
            return np.array((0.0, 0.0, 0.0, 1.0))
        return np.r_[axis * (math.sin(angle / 2.0) / length), math.cos(angle / 2.0)]

    @staticmethod
    def _blend_amount(dt, smooth_time):
        return -math.expm1(-dt / smooth_time) if smooth_time > 0.0 else 1.0

    def adjust(self, targets, dt, *, new_sample=True, sample_dt=None):
        raw = np.asarray(targets, dtype=np.float64)
        if raw.shape != (len(self.joint_names), 7) or not len(self.joint_names):
            raise ValueError(f"Expected one IK target frame of shape ({len(self.joint_names)}, 7), got {raw.shape}")
        if not np.all(np.isfinite(raw)):
            raise ValueError("IK targets must be finite")
        dt = float(dt)
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        sample_dt = dt if sample_dt is None else float(sample_dt)
        if not math.isfinite(sample_dt) or sample_dt <= 0.0:
            raise ValueError("sample_dt must be finite and positive")
        if not self.config["enabled"]:
            return self.terrain.adjust_ik_targets(raw, self.joint_names)
        if dt > self.config["max_dt"] or (
            self._previous is not None
            and np.linalg.norm(raw[self.root_index, :3] - self._previous[self.root_index, :3])
            > self.config["reset_distance"]
        ):
            self.reset()
        # A fresh adapter always consumes its first available pose as an
        # observation, including when reset during a held render frame.
        new_sample = bool(new_sample) or self._previous is None
        dt = min(dt, self.config["max_dt"])
        adjusted = raw.copy()
        if new_sample and self.foot_indices and self.config["source_ground_height"] is None:
            observed_minimum = float(np.min(raw[self.foot_indices, 2]))
            self._ground_height = (observed_minimum if self._ground_height is None
                                   else min(self._ground_height, observed_minimum))
        ground_height = float(self._ground_height or 0.0)
        base = float(self.terrain.base_height)
        body_target = ((self._height(raw[self.root_index, :3], smooth=True) - base)
                       * self.terrain.config.body_height_scale)
        if self._body is None:
            self._body = _Spring(body_target)
        body_delta = self._body.step(body_target, dt, self.config["body_smooth_time"])
        adjusted[:, 2] += body_delta
        for index in self.foot_indices:
            state = self._feet.get(index)
            if state is None:
                support = self._support_height(raw[index, :3])
                state = _FootState(_Spring((support - base) * self.terrain.config.foot_height_scale
                                          + self.terrain.config.foot_clearance))
                self._feet[index] = state
            lift = max(0.0, float(raw[index, 2]) - ground_height)
            if new_sample:
                state.speed = (float(np.linalg.norm(raw[index, :3] - self._previous[index, :3])) / sample_dt
                               if self._previous is not None else math.inf)
                distance = (float(np.linalg.norm(raw[index, :2] - state.anchor))
                            if state.anchor is not None else 0.0)
                if state.planted:
                    if (lift > self.config["contact_exit_height"]
                        or state.speed > self.config["contact_exit_speed"]
                        or distance > self.config["max_foot_lock_distance"]):
                        state.planted = False
                elif (lift <= self.config["contact_enter_height"]
                      and state.speed <= self.config["contact_enter_speed"]):
                    state.planted = True
                    state.anchor = self._previous_output[index, :2].copy()
            amount = self._blend_amount(dt, self.config["contact_blend_time"])
            state.weight += amount * (float(state.planted) - state.weight)
            if self.config["lock_feet"] and state.anchor is not None:
                correction = state.anchor - raw[index, :2]
                length = float(np.linalg.norm(correction))
                correction *= min(1.0, self.config["max_foot_lock_distance"] / max(length, 1e-8))
                adjusted[index, :2] += state.weight * correction
            support = self._support_height(adjusted[index, :3])
            desired_support = support
            swinging = not state.planted and (
                lift > self.config["contact_enter_height"]
                or (math.isfinite(state.speed) and state.speed > self.config["contact_enter_speed"])
            )
            if swinging and self.config["swing_probe_margin"] > 0.0:
                # A soft goal from nearby *current static geometry* starts the
                # upward spring early. Only the inner sole footprint is a hard
                # constraint: a nearby obstacle never instantly snaps the foot.
                desired_support = max(support, self._support_height(
                    adjusted[index, :3], margin=self.config["swing_probe_margin"]))
            clearance = float(self.terrain.config.foot_clearance)
            foot_target = (desired_support - base) * self.terrain.config.foot_height_scale + clearance
            foot_delta = state.offset.step(foot_target, dt, self.config["foot_smooth_time"])
            # Preserve the source ankle-to-sole calibration. A hard upward clamp
            # outranks the filter (and user height scale) to avoid sinking into
            # the current footprint's support surface. Downward settling smooths.
            minimum_z = ground_height + support - base + clearance
            minimum_delta = minimum_z - raw[index, 2]
            if foot_delta < minimum_delta:
                foot_delta = state.offset.value = float(minimum_delta)
                # The support constraint is an inelastic positional correction;
                # retaining spring velocity here creates a frame-rate-dependent
                # upward bounce immediately after a riser clamp.
                state.offset.velocity = 0.0
            adjusted[index, 2] = raw[index, 2] + foot_delta
            if self.config["align_feet"]:
                desired = self._normal_correction(adjusted[index, :3])
                # Swing animation is retained; terrain tilt fades out with lift.
                lift_weight = max(0.0, 1.0 - lift / max(self.config["contact_exit_height"], 1e-8))
                desired = _slerp(np.array((0.0, 0.0, 0.0, 1.0)), desired, lift_weight)
                if state.correction is None:
                    state.correction = desired
                state.correction = _slerp(state.correction, desired,
                                          self._blend_amount(dt, self.config["normal_smooth_time"]))
                rotation = _multiply_quaternions(state.correction, raw[index, 3:7])
                length = float(np.linalg.norm(rotation))
                if length > 1e-8:
                    adjusted[index, 3:7] = rotation / length
        if new_sample:
            self._previous = raw.copy()
        self._previous_output = adjusted.copy()
        return adjusted.astype(np.float32)
