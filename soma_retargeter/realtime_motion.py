# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Place a live IK target stream in scene coordinates using its first pose."""

import math

import numpy as np


class CausalMotionPlacement:
    def __init__(self, joint_names, config=None):
        self.enabled = bool(config)
        config = config or {}
        yaw = math.radians(float(config.get("yaw_degrees", 0.0)))
        self.origin = np.asarray(config.get("origin", [0.0, 0.0, 0.0]), dtype=np.float32)
        if self.origin.shape != (3,) or not np.isfinite(self.origin).all() or not math.isfinite(yaw):
            raise ValueError("realtime_motion requires finite yaw_degrees and origin [x, y, z].")
        self.rotation = np.asarray(
            [[math.cos(yaw), -math.sin(yaw), 0.0],
             [math.sin(yaw), math.cos(yaw), 0.0],
             [0.0, 0.0, 1.0]], dtype=np.float32,
        )
        self.sin_half_yaw = math.sin(yaw * 0.5)
        self.cos_half_yaw = math.cos(yaw * 0.5)
        self.recenter_xy = bool(config.get("recenter_xy", True))
        self.root_index = next(
            (joint_names.index(name) for name in ("Hips", "pelvis", "Pelvis", "root", "Root")
             if name in joint_names), 0,
        )
        self.reset()

    def reset(self):
        self.initial_xy = None

    def adjust(self, targets):
        if not self.enabled:
            return targets
        result = np.asarray(targets, dtype=np.float32).copy()
        result[:, :3] = result[:, :3] @ self.rotation.T
        if self.initial_xy is None:
            self.initial_xy = result[self.root_index, :2].copy()
        if self.recenter_xy:
            result[:, :2] -= self.initial_xy
        result[:, :3] += self.origin
        # Left-multiply xyzw target rotations by the scene yaw quaternion.
        x, y, z, w = result[:, 3:7].T.copy()
        s, c = self.sin_half_yaw, self.cos_half_yaw
        result[:, 3:7] = np.stack((c*x - s*y, c*y + s*x, c*z + s*w, c*w - s*z), axis=1)
        return result
