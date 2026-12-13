# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import pathlib
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import newton
import newton.ik as ik
import numpy as np
import warp as wp

import soma_retargeter.assets.bvh as bvh_utils
import soma_retargeter.utils.io_utils as io_utils
from soma_retargeter.realtime_motion import CausalMotionPlacement
from soma_retargeter.realtime_terrain import CausalTerrainAdapter
from soma_retargeter.robot_terrain import RobotTerrainAdapter, RobotTerrainReceiver
from soma_retargeter.animation.skeleton import SkeletonInstance
from soma_retargeter.renderers.coordinate_renderer import CoordinateRenderer

_DEFAULT_SOURCE_COLOR = (0.20, 0.72, 1.00)
_DEFAULT_POINT_COLOR = (1.00, 0.72, 0.20)
_DEFAULT_SOCKET_PATH = "/tmp/mocap_skeletons.sock"
_DEFAULT_SOURCE_SKELETON = "soma_retargeter/configs/ours/g1_set_zero.bvh"
_DEFAULT_VIEWER_ROBOT_OFFSET = [1.0, 0.0, 0.0]
_DEFAULT_RETARGET_UDP_HOST = "127.0.0.1"
_DEFAULT_RETARGET_UDP_PORT = 5005
_DEFAULT_RETARGET_QUEUE_SIZE = 10
_DEFAULT_LOOP_OVERRUN_WARNING_SECONDS = 0.02
_DEFAULT_LOOP_OVERRUN_WARNING_INTERVAL_SECONDS = 1.0


def _transform_from_array(values) -> wp.transform:
    return wp.transform(
        wp.vec3(float(values[0]), float(values[1]), float(values[2])),
        wp.quat(float(values[3]), float(values[4]), float(values[5]), float(values[6])),
    )


def _transform_to_array(transform: wp.transform) -> np.ndarray:
    return np.asarray(transform, dtype=np.float32)


def _quat_normalize(q: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(q))
    if norm <= 1.0e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    return (q / norm).astype(np.float32)


def _quat_mul(q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    x0, y0, z0, w0 = q0
    x1, y1, z1, w1 = q1
    return np.array(
        [
            w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
            w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
            w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
            w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
        ],
        dtype=np.float32,
    )


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q_vec = q[:3]
    uv = np.cross(q_vec, v)
    uuv = np.cross(q_vec, uv)
    return (v + 2.0 * (q[3] * uv + uuv)).astype(np.float32)


def _quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float32)


def _transform_mul(tx0: np.ndarray, tx1: np.ndarray) -> np.ndarray:
    out = np.empty(7, dtype=np.float32)
    out[:3] = tx0[:3] + _quat_rotate(tx0[3:7], tx1[:3])
    out[3:7] = _quat_normalize(_quat_mul(tx0[3:7], tx1[3:7]))
    return out


def _transform_inverse(tx: np.ndarray) -> np.ndarray:
    out = np.empty(7, dtype=np.float32)
    out[3:7] = _quat_conjugate(_quat_normalize(tx[3:7]))
    out[:3] = _quat_rotate(out[3:7], -tx[:3])
    return out


def _compute_global_transforms_cpu(
    parent_indices: np.ndarray,
    local_transforms: np.ndarray,
    root_xform: np.ndarray,
    out_global_transforms: np.ndarray,
) -> np.ndarray:
    out_global_transforms[0] = _transform_mul(root_xform, local_transforms[0])
    for joint_idx in range(1, len(parent_indices)):
        parent_idx = parent_indices[joint_idx]
        out_global_transforms[joint_idx] = _transform_mul(out_global_transforms[parent_idx], local_transforms[joint_idx])
    return out_global_transforms


def _compute_local_transforms_cpu(
    parent_indices: np.ndarray,
    global_transforms: np.ndarray,
    root_xform: np.ndarray,
    out_local_transforms: np.ndarray,
) -> np.ndarray:
    out_local_transforms[0] = _transform_mul(_transform_inverse(root_xform), global_transforms[0])
    for joint_idx in range(1, len(parent_indices)):
        parent_idx = parent_indices[joint_idx]
        out_local_transforms[joint_idx] = _transform_mul(
            _transform_inverse(global_transforms[parent_idx]),
            global_transforms[joint_idx],
        )
    return out_local_transforms


def _resolve_viewer_robot_offset(config: dict) -> list[float]:
    raw = config.get("viewer_robot_offset", _DEFAULT_VIEWER_ROBOT_OFFSET)
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        print(
            f"[WARNING]: Invalid viewer_robot_offset={raw}. "
            f"Expected [x, y, z], fallback to {_DEFAULT_VIEWER_ROBOT_OFFSET}."
        )
        raw = _DEFAULT_VIEWER_ROBOT_OFFSET
    try:
        return [float(raw[0]), float(raw[1]), float(raw[2])]
    except (TypeError, ValueError):
        print(
            f"[WARNING]: Invalid viewer_robot_offset={raw}. "
            f"Expected numeric [x, y, z], fallback to {_DEFAULT_VIEWER_ROBOT_OFFSET}."
        )
        return list(_DEFAULT_VIEWER_ROBOT_OFFSET)


@dataclass
class MocapFrame:
    body_names: list[str]
    body_pos: list[list[float]]
    body_xyzw: list[list[float]]
    stamp: dict | None = None


def _source_stamp_ns(stamp: dict | None) -> int | None:
    """Read a ROS acquisition stamp; unset/unsupported stamps use arrival time."""
    if not isinstance(stamp, dict):
        return None
    sec, nanosec = stamp.get("sec"), stamp.get("nanosec")
    if (type(sec) is not int or type(nanosec) is not int
            or sec < 0 or not 0 <= nanosec < 1_000_000_000):
        return None
    value = sec * 1_000_000_000 + nanosec
    return value if value > 0 else None


class UnixJsonFrameReceiver:
    """Read JSON-line mocap frames from the ROS2 Python 3.10 UDS bridge."""

    def __init__(self, socket_path: str, reconnect_delay: float = 0.2) -> None:
        self.socket_path = pathlib.Path(socket_path).expanduser()
        self.reconnect_delay = reconnect_delay
        self._lock = threading.Lock()
        self._latest_frame: Optional[MocapFrame] = None
        self._latest_time = 0.0
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._socket: socket.socket | None = None

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        with self._lock:
            sock = self._socket
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def latest(self) -> tuple[Optional[MocapFrame], float]:
        with self._lock:
            return self._latest_frame, self._latest_time

    def _run(self) -> None:
        while self._running:
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                    sock.connect(str(self.socket_path))
                    with self._lock:
                        self._socket = sock
                    if not self._running:
                        return
                    with sock.makefile("r", encoding="utf-8") as stream:
                        for line in stream:
                            if not self._running:
                                return
                            if not line.strip():
                                continue
                            payload = json.loads(line)
                            frame = MocapFrame(
                                body_names=payload["body_names"],
                                body_pos=payload["body_pos"],
                                body_xyzw=payload["body_xyzw"],
                                stamp=payload.get("stamp"),
                            )
                            with self._lock:
                                self._latest_frame = frame
                                self._latest_time = time.monotonic()
            except (FileNotFoundError, ConnectionRefusedError, ConnectionResetError, OSError, json.JSONDecodeError):
                time.sleep(self.reconnect_delay)
            finally:
                with self._lock:
                    self._socket = None


@dataclass
class RetargetFrame:
    frame_index: int
    time: float
    wall_time: float
    source_stamp: dict | None
    root_pos: np.ndarray
    root_rot: np.ndarray
    dof_pos: np.ndarray
    dof_vel: np.ndarray

    def to_payload(self) -> dict:
        root_rot_xyzw = self.root_rot.tolist()
        return {
            "frame_index": self.frame_index,
            "time": self.time,
            "wall_time": self.wall_time,
            "source_stamp": self.source_stamp,
            "root_pos": self.root_pos.tolist(),
            "root_rot": root_rot_xyzw,
            "root_rot_xyzw": root_rot_xyzw,
            "root_rot_wxyz": [
                float(self.root_rot[3]),
                float(self.root_rot[0]),
                float(self.root_rot[1]),
                float(self.root_rot[2]),
            ],
            "dof_pos": self.dof_pos.tolist(),
            "dof_vel": self.dof_vel.tolist(),
        }


def _joint_leaf_name(label: str) -> str:
    return str(label).split("/")[-1]


def _build_retarget_joint_names(model) -> tuple[list[str], list[str], list[str], list[str], str]:
    root_label = _joint_leaf_name(model.joint_label[0]) if getattr(model, "joint_label", None) else "floating_base"
    root_pos_names = [f"{root_label}.x", f"{root_label}.y", f"{root_label}.z"]
    root_rot_names = [f"{root_label}.qx", f"{root_label}.qy", f"{root_label}.qz", f"{root_label}.qw"]

    dof_names: list[str] = []
    joint_labels = list(getattr(model, "joint_label", []))
    joint_dof_dim = getattr(model, "joint_dof_dim", None)
    if joint_labels and joint_dof_dim is not None:
        joint_dof_dim_np = joint_dof_dim.numpy()
        for joint_idx, label in enumerate(joint_labels[1:], start=1):
            dof_count = int(sum(joint_dof_dim_np[joint_idx]))
            if dof_count <= 0:
                continue
            name = _joint_leaf_name(label)
            if dof_count == 1:
                dof_names.append(name)
            else:
                dof_names.extend(f"{name}.{axis}" for axis in range(dof_count))

    expected_dof_count = int(model.joint_coord_count) - 7
    if len(dof_names) != expected_dof_count:
        dof_names = [f"dof_{idx}" for idx in range(expected_dof_count)]

    joint_q_names = root_pos_names + root_rot_names + dof_names
    return root_pos_names, root_rot_names, dof_names, joint_q_names, root_label


class RetargetUdpPublisher:
    """Keep the latest retargeted frames and publish them over UDP as JSON."""

    def __init__(
        self,
        host: str,
        port: int,
        queue_size: int = _DEFAULT_RETARGET_QUEUE_SIZE,
        fps: float = 50.0,
        root_name: str = "floating_base",
        root_pos_names: list[str] | None = None,
        root_rot_names: list[str] | None = None,
        dof_names: list[str] | None = None,
        joint_q_names: list[str] | None = None,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.queue_size = max(1, int(queue_size))
        self.fps = float(fps)
        self.root_name = str(root_name)
        self.root_pos_names = list(root_pos_names or ["root.x", "root.y", "root.z"])
        self.root_rot_names = list(root_rot_names or ["root.qx", "root.qy", "root.qz", "root.qw"])
        self.dof_names = list(dof_names or [])
        self.joint_q_names = list(joint_q_names or (self.root_pos_names + self.root_rot_names + self.dof_names))
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._frames = deque(maxlen=self.queue_size)
        self._last_dof_pos: np.ndarray | None = None
        self._last_sample_time: float | None = None
        self._last_send_error = ""

    def close(self) -> None:
        self._sock.close()

    def has_frames(self) -> bool:
        return len(self._frames) > 0

    def reset(self) -> None:
        """Start a new motion without deriving velocities across a clip boundary."""
        self._frames.clear()
        self._last_dof_pos = None
        self._last_sample_time = None

    def update(
        self,
        retarget_q: np.ndarray,
        frame_index: int,
        motion_time: float,
        sample_time: float,
        source_stamp: dict | None,
    ) -> None:
        retarget_q = np.asarray(retarget_q, dtype=np.float32).reshape(-1)
        if retarget_q.shape[0] < 7:
            return

        root_pos = retarget_q[0:3].copy()
        root_rot = retarget_q[3:7].copy()
        dof_pos = retarget_q[7:].copy()

        if self._last_dof_pos is None or self._last_sample_time is None:
            dof_vel = np.zeros_like(dof_pos, dtype=np.float32)
        else:
            dt = max(float(sample_time - self._last_sample_time), 1.0e-6)
            dof_vel = ((dof_pos - self._last_dof_pos) / dt).astype(np.float32)

        self._last_dof_pos = dof_pos.copy()
        self._last_sample_time = float(sample_time)
        self._frames.append(
            RetargetFrame(
                frame_index=int(frame_index),
                time=float(motion_time),
                wall_time=float(time.time()),
                source_stamp=source_stamp,
                root_pos=root_pos,
                root_rot=root_rot,
                dof_pos=dof_pos,
                dof_vel=dof_vel,
            )
        )

    def send(self, sequence: int, retarget_source: str, retarget_target: str) -> None:
        if not self._frames:
            return

        frames = list(self._frames)
        if len(frames) < self.queue_size:
            frames = [frames[0]] * (self.queue_size - len(frames)) + frames

        payload = {
            "schema": "soma_retargeter.retarget_udp.v1",
            "sequence": int(sequence),
            "fps": self.fps,
            "queue_size": self.queue_size,
            "retarget_source": retarget_source,
            "retarget_target": retarget_target,
            "joint_q_layout": "root_pos_xyz + root_rot_xyzw + dof_pos",
            "root_name": self.root_name,
            "root_pos_names": self.root_pos_names,
            "root_rot_names": self.root_rot_names,
            "joint_names": self.dof_names,
            "dof_names": self.dof_names,
            "joint_q_names": self.joint_q_names,
            "frames": [frame.to_payload() for frame in frames],
        }
        data = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        try:
            self._sock.sendto(data, (self.host, self.port))
            self._last_send_error = ""
        except OSError as exc:
            message = str(exc)
            if message != self._last_send_error:
                print(f"[WARNING]: Failed to send retarget UDP packet to {self.host}:{self.port}: {exc}")
                self._last_send_error = message


class LoopRateLimiter:
    def __init__(self, rate_hz: float) -> None:
        rate_hz = max(float(rate_hz), 1.0e-6)
        self.period = 1.0 / rate_hz
        self._next_time = time.perf_counter()

    def sleep(self) -> None:
        self._next_time += self.period
        now = time.perf_counter()
        sleep_time = self._next_time - now
        if sleep_time > 0.0:
            time.sleep(sleep_time)
        else:
            self._next_time = now


class OptiTrackPoseAdapter:
    """Convert OptiTrack global bone poses into local transforms on the 'ours' skeleton."""

    def __init__(self, skeleton, root_xform=wp.transform_identity()) -> None:
        self.skeleton = skeleton
        self.root_xform = _transform_to_array(root_xform)
        self.parent_indices = np.asarray(skeleton.parent_indices, dtype=np.int32)
        self.reference_local = np.asarray(skeleton.reference_local_transforms, dtype=np.float32)
        self.reference_global = _compute_global_transforms_cpu(
            self.parent_indices,
            self.reference_local,
            self.root_xform,
            np.empty_like(self.reference_local),
        )
        self.global_transforms = np.empty_like(self.reference_global)
        self.local_transforms = np.empty_like(self.reference_local)
        self.is_end_joint = [True] * skeleton.num_joints
        for joint_idx in range(1, skeleton.num_joints):
            parent_idx = skeleton.joint_parent(joint_idx)
            if parent_idx >= 0:
                self.is_end_joint[parent_idx] = False
        self.name_to_index = {name: idx for idx, name in enumerate(skeleton.joint_names)}
        self.instance = SkeletonInstance(skeleton, _DEFAULT_SOURCE_COLOR, root_xform)

    def update(self, frame: MocapFrame) -> SkeletonInstance:
        np.copyto(self.global_transforms, self.reference_global)
        seen = set()

        for body_name, pos, xyzw in zip(frame.body_names, frame.body_pos, frame.body_xyzw):
            joint_idx = self.name_to_index.get(body_name)
            if joint_idx is None:
                continue
            self.global_transforms[joint_idx, :3] = np.asarray(pos, dtype=np.float32)
            self.global_transforms[joint_idx, 3:7] = _quat_normalize(np.asarray(xyzw, dtype=np.float32))
            seen.add(joint_idx)

        # Keep missing end joints unsynthesized; only backfill non-leaf joints for retarget stability.
        for joint_idx in range(1, self.skeleton.num_joints):
            if joint_idx in seen or self.is_end_joint[joint_idx]:
                continue
            parent_idx = self.skeleton.joint_parent(joint_idx)
            if parent_idx >= 0:
                self.global_transforms[joint_idx] = _transform_mul(
                    self.global_transforms[parent_idx],
                    self.reference_local[joint_idx],
                )

        _compute_local_transforms_cpu(
            self.parent_indices,
            self.global_transforms,
            self.root_xform,
            self.local_transforms,
        )
        self.instance.set_local_transforms(self.local_transforms)
        return self.instance


class KeypointSkeletonRenderer:
    """Render raw socket mocap data without synthesizing missing end joints."""

    def __init__(self, skeleton, point_radius: float = 0.025, axis_scale: float = 0.08) -> None:
        self.skeleton = skeleton
        self.point_radius = point_radius
        self.axis_scale = axis_scale
        self.coordinate_renderer = CoordinateRenderer()
        self.name_to_index = {name: idx for idx, name in enumerate(skeleton.joint_names)}
        self.point_radii = wp.zeros(0, dtype=wp.float32)
        self.point_colors = wp.zeros(0, dtype=wp.vec3)
        self._bones_path = "/optitrack/source_bones"
        self._joints_path = "/optitrack/source_joints"

    def draw(self, viewer, frame: MocapFrame) -> None:
        point_count = len(frame.body_names)
        if point_count == 0:
            return

        points_np = np.asarray(frame.body_pos, dtype=np.float32)
        transforms = [
            wp.transform(
                wp.vec3(float(pos[0]), float(pos[1]), float(pos[2])),
                wp.normalize(wp.quat(float(xyzw[0]), float(xyzw[1]), float(xyzw[2]), float(xyzw[3]))),
            )
            for pos, xyzw in zip(frame.body_pos, frame.body_xyzw)
        ]

        if self.point_radii.size != point_count:
            self.point_radii = wp.full(point_count, self.point_radius, dtype=wp.float32)
            self.point_colors = wp.full(point_count, wp.vec3(*_DEFAULT_POINT_COLOR), dtype=wp.vec3)

        tracked_points = {
            body_name: points_np[idx]
            for idx, body_name in enumerate(frame.body_names)
        }
        starts = []
        ends = []
        for body_name in frame.body_names:
            joint_idx = self.name_to_index.get(body_name)
            if joint_idx is None:
                continue
            parent_idx = self.skeleton.joint_parent(joint_idx)
            if parent_idx < 0:
                continue
            parent_name = self.skeleton.joint_name(parent_idx)
            if parent_name not in tracked_points:
                continue
            starts.append(tracked_points[parent_name])
            ends.append(tracked_points[body_name])

        if starts:
            viewer.log_lines(
                self._bones_path,
                wp.array(np.asarray(starts, dtype=np.float32), dtype=wp.vec3),
                wp.array(np.asarray(ends, dtype=np.float32), dtype=wp.vec3),
                _DEFAULT_SOURCE_COLOR,
                width=0.01,
            )
        elif self._bones_path in viewer.lines:
            viewer.lines[self._bones_path].destroy()
            del viewer.lines[self._bones_path]
        viewer.log_points(
            self._joints_path,
            wp.array(points_np, dtype=wp.vec3),
            radii=self.point_radii,
            colors=self.point_colors,
        )
        self.coordinate_renderer.draw(viewer, transforms, self.axis_scale, 0)


class RealtimeCpuHumanToRobotScaler:
    """Small CPU scaler for realtime single-frame OptiTrack retargeting."""

    def __init__(self, scaler, skeleton) -> None:
        self.skeleton = skeleton
        self.parent_indices = np.asarray(skeleton.parent_indices, dtype=np.int32)
        self.mapped_joint_indices = np.asarray(scaler.mapped_joint_indices.numpy(), dtype=np.int32)
        self.mapped_joint_scales = np.asarray(scaler.mapped_joint_scales.numpy(), dtype=np.float32)
        self.mapped_joint_offsets = np.asarray(scaler.mapped_joint_offsets.numpy(), dtype=np.float32)
        self.mapped_joint_scale_modes = np.asarray(scaler.mapped_joint_scale_modes.numpy(), dtype=np.int32)
        self.mapped_joint_arm_roles = np.asarray(scaler.mapped_joint_arm_roles.numpy(), dtype=np.int32)
        self.global_transforms = np.empty((skeleton.num_joints, 7), dtype=np.float32)
        self.effectors = np.empty((len(self.mapped_joint_indices), 7), dtype=np.float32)
        self.root_xform = _transform_to_array(wp.transform_identity())

    def compute_effectors_from_skeleton(
        self,
        skeleton_instance: SkeletonInstance,
        scale_animation: bool,
    ) -> np.ndarray:
        if skeleton_instance.skeleton != self.skeleton:
            raise ValueError("[ERROR]: SkeletonInstance.skeleton is not equal to self.skeleton.")

        local_transforms = np.asarray(skeleton_instance.local_transforms, dtype=np.float32)
        root_xform = _transform_to_array(skeleton_instance.xform)
        self.global_transforms[0] = _transform_mul(root_xform, local_transforms[0])
        for joint_idx in range(1, self.skeleton.num_joints):
            parent_idx = self.parent_indices[joint_idx]
            self.global_transforms[joint_idx] = _transform_mul(
                self.global_transforms[parent_idx],
                local_transforms[joint_idx],
            )

        root_idx = self.mapped_joint_indices[0]
        root_t = self.global_transforms[root_idx, :3]
        root_body_q = _quat_normalize(
            _quat_mul(self.global_transforms[root_idx, 3:7], self.mapped_joint_offsets[0, 3:7])
        )
        if scale_animation:
            root_scale = np.full(3, self.mapped_joint_scales[0], dtype=np.float32)
        else:
            root_scale = np.array([1.0, 1.0, self.mapped_joint_scales[0]], dtype=np.float32)
        scaled_root_t = root_t * root_scale
        left_arm_t = root_t
        right_arm_t = root_t
        scaled_left_arm_t = scaled_root_t
        scaled_right_arm_t = scaled_root_t

        for effector_idx, joint_idx in enumerate(self.mapped_joint_indices):
            pose_tx = self.global_transforms[joint_idx]
            offset_tx = self.mapped_joint_offsets[effector_idx]
            if scale_animation:
                scale = np.full(3, self.mapped_joint_scales[effector_idx], dtype=np.float32)
            else:
                scale = np.array([1.0, 1.0, self.mapped_joint_scales[effector_idx]], dtype=np.float32)

            anchor_t = root_t
            scaled_anchor_t = scaled_root_t
            scale_mode = self.mapped_joint_scale_modes[effector_idx]
            if scale_mode == 1:
                anchor_t = left_arm_t
                scaled_anchor_t = scaled_left_arm_t
            elif scale_mode == 2:
                anchor_t = right_arm_t
                scaled_anchor_t = scaled_right_arm_t

            scaled_joint_t = scaled_anchor_t + (pose_tx[:3] - anchor_t) * scale
            arm_role = self.mapped_joint_arm_roles[effector_idx]
            if arm_role == 1:
                left_arm_t = pose_tx[:3]
                scaled_left_arm_t = scaled_joint_t
            elif arm_role == 2:
                right_arm_t = pose_tx[:3]
                scaled_right_arm_t = scaled_joint_t

            self.effectors[effector_idx, :3] = scaled_joint_t + _quat_rotate(root_body_q, offset_tx[:3])
            self.effectors[effector_idx, 3:7] = _quat_mul(pose_tx[3:7], offset_tx[3:7])

        return self.effectors


class RealtimeCpuJointLimitClamper:
    """CPU joint limit clamp for realtime single-environment output."""

    def __init__(self, model) -> None:
        self.n_dofs = model.joint_dof_count
        self.n_coords = model.joint_coord_count
        self.joint_limit_lower = np.asarray(model.joint_limit_lower.numpy(), dtype=np.float32)
        self.joint_limit_upper = np.asarray(model.joint_limit_upper.numpy(), dtype=np.float32)

        dof_to_coord = np.full(self.n_dofs, -1, dtype=np.int32)
        q_start = model.joint_q_start.numpy()
        qd_start = model.joint_qd_start.numpy()
        joint_dof_dim = model.joint_dof_dim.numpy()
        for joint_idx in range(model.joint_count):
            dof0 = qd_start[joint_idx]
            coord0 = q_start[joint_idx]
            lin, ang = joint_dof_dim[joint_idx]
            for dof_offset in range(lin + ang):
                dof_to_coord[dof0 + dof_offset] = coord0 + dof_offset

        self.dof_to_coord = dof_to_coord
        self.valid_dofs = np.nonzero(self.dof_to_coord >= 0)[0]
        self.valid_coords = self.dof_to_coord[self.valid_dofs]

    def apply(self, joint_q: np.ndarray) -> np.ndarray:
        joint_q = np.asarray(joint_q, dtype=np.float32)
        if joint_q.shape[-1] != self.n_coords:
            raise ValueError(
                f"[ERROR]: joint_q size mismatch. Expected last dim {self.n_coords} but received {joint_q.shape}."
            )

        clamped = np.array(joint_q, dtype=np.float32, copy=True)
        clamped[..., self.valid_coords] = np.clip(
            clamped[..., self.valid_coords],
            self.joint_limit_lower[self.valid_dofs],
            self.joint_limit_upper[self.valid_dofs],
        )
        return clamped


class RealtimeNewtonRetargeter:
    """Persistent one-environment Newton IK retargeter for realtime mocap."""

    def __init__(
        self,
        skeleton,
        source_type: str,
        target_type: str,
        robot_offset: list[float] | tuple[float, float, float],
        enable_post_processing: bool | None = None,
        terrain=None,
        terrain_adaptation: dict | None = None,
        motion_config: dict | None = None,
        frame_dt: float = 1.0 / 60.0,
        include_ground_plane: bool = True,
    ) -> None:
        import soma_retargeter.pipelines.newton_pipeline as newton_pipeline

        self.pipeline = newton_pipeline.NewtonPipeline(
            skeleton,
            source_type,
            target_type,
            terrain=terrain,
        )
        self.frame_dt = float(frame_dt)
        if not np.isfinite(self.frame_dt) or self.frame_dt <= 0.0:
            raise ValueError("Realtime retarget frame_dt must be finite and positive.")
        self.motion_placement = CausalMotionPlacement(self.pipeline.mapped_joints, motion_config)
        self.terrain_adapter = (
            CausalTerrainAdapter(terrain, self.pipeline.mapped_joints, terrain_adaptation)
            if terrain is not None else None
        )
        if enable_post_processing is not None:
            self.pipeline.post_processing_enabled = bool(enable_post_processing)
        else:
            self.pipeline.post_processing_enabled = bool(self.pipeline.post_processing_enabled)
        if self.pipeline.post_processing_enabled:
            print(
                "[WARNING]: Realtime CPU post-processing supports joint-limit clamp only; "
                "feet stabilizer is disabled for realtime."
            )
            self.pipeline.post_processing_enabled = False
        self.realtime_scaler = RealtimeCpuHumanToRobotScaler(self.pipeline.human_robot_scaler, skeleton)
        self.realtime_joint_clamper = RealtimeCpuJointLimitClamper(self.pipeline.ik_model)
        self.model = self.pipeline._build_model(1, include_ground_plane=include_ground_plane)
        self.state = self.model.state()
        self.robot_offset = wp.transform(
            wp.vec3(float(robot_offset[0]), float(robot_offset[1]), float(robot_offset[2])),
            wp.quat_identity(),
        )
        self.joint_q = wp.empty(shape=(1, self.pipeline.ik_model.joint_coord_count), dtype=wp.float32)
        wp.copy(self.joint_q, self.model.joint_q)
        self.initial_joint_q = self.joint_q.numpy().copy()

        (
            self.position_objectives,
            self.rotation_objectives,
            self.joint_limit_objective,
            self.smooth_joint_filter_objective,
        ) = self.pipeline._create_ik_objectives(1, self.model, self.state)

        self.smooth_joint_filter_objective.set_weight(self.pipeline.smooth_joint_filter_weight)
        active_objectives = [*self.position_objectives, *self.rotation_objectives]
        if self.pipeline.joint_limit_weight > 0.0:
            active_objectives.append(self.joint_limit_objective)
        if self.pipeline.smooth_joint_filter_weight > 0.0:
            active_objectives.append(self.smooth_joint_filter_objective)

        self.ik_solver = ik.IKSolver(
            model=self.pipeline.ik_model,
            n_problems=1,
            objectives=active_objectives,
            lambda_initial=0.1,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )
        self.ik_solver.reset()

        self.graph_capture = None
        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as cap:
                self.ik_solver.step(self.joint_q, self.joint_q, iterations=self.pipeline.ik_iterations)
            self.graph_capture = cap.graph

        if self.pipeline.post_processing_enabled:
            self.pipeline.feet_stabilizer.setup_num_envs(1)
            self.env_feet_tx = np.empty((1, len(self.pipeline.feet_effector_indices), 7), dtype=np.float32)
        else:
            self.env_feet_tx = None
        self.last_solve_profile: dict[str, float] = {}

    def reset(self, *, reset_placement: bool = True) -> None:
        """Clear temporal state, optionally retaining the live stream's scene origin."""
        if reset_placement:
            self.motion_placement.reset()
        if self.terrain_adapter is not None:
            self.terrain_adapter.reset()
        self.joint_q.assign(self.initial_joint_q)
        self.ik_solver.reset()

    def solve(
        self, skeleton_instance: SkeletonInstance, update_visual_state: bool = True,
        *, dt: float | None = None, new_sample: bool = True, sample_dt: float | None = None,
    ) -> np.ndarray:
        solve_start = time.perf_counter()
        effectors = self.realtime_scaler.compute_effectors_from_skeleton(
            skeleton_instance,
            scale_animation=True,
        )
        frame_targets = self.motion_placement.adjust(effectors[self.pipeline.target_effector_indices])
        if self.terrain_adapter is not None:
            frame_targets = self.terrain_adapter.adjust(
                frame_targets, self.frame_dt if dt is None else dt,
                new_sample=new_sample, sample_dt=sample_dt,
            )
        self.last_frame_targets = frame_targets.copy()
        scale_elapsed = time.perf_counter() - solve_start

        target_start = time.perf_counter()
        for idx, target in enumerate(frame_targets):
            self.position_objectives[idx].set_target_position(0, wp.vec3(*target[0:3]))
            self.rotation_objectives[idx].set_target_rotation(0, wp.quat(*target[3:7]))
        target_elapsed = time.perf_counter() - target_start

        ik_start = time.perf_counter()
        if self.graph_capture is not None:
            wp.capture_launch(self.graph_capture)
        else:
            self.ik_solver.step(self.joint_q, self.joint_q, iterations=self.pipeline.ik_iterations)
        ik_elapsed = time.perf_counter() - ik_start

        post_start = time.perf_counter()
        solved_q = self.realtime_joint_clamper.apply(self.joint_q.numpy())
        post_elapsed = time.perf_counter() - post_start

        sync_fk_start = time.perf_counter()
        retarget_q = np.asarray(solved_q, dtype=np.float32).reshape(-1)
        if update_visual_state:
            self.update_visual_state(retarget_q)
        sync_fk_elapsed = time.perf_counter() - sync_fk_start
        self.last_solve_profile = {
            "scale": scale_elapsed,
            "targets": target_elapsed,
            "ik": ik_elapsed,
            "post": post_elapsed,
            "sync_fk": sync_fk_elapsed,
        }
        return retarget_q

    def update_visual_state(self, retarget_q: np.ndarray) -> None:
        visual_joint_q = np.asarray(retarget_q, dtype=np.float32).reshape(-1).copy()
        visual_joint_q[:7] = np.asarray(
            wp.mul(self.robot_offset, wp.transform(*visual_joint_q[:7]))[0:7],
            dtype=np.float32,
        )
        wp.copy(self.model.joint_q, wp.array(visual_joint_q, dtype=wp.float32))
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state, None)


class OptiTrackConverterApp:
    def __init__(self, viewer, config: dict) -> None:
        self.viewer = viewer
        self.config = config
        self.retarget_source = config.get("retarget_source", "optitrack")
        self.retarget_target = config.get("retarget_target", "unitree_g1")
        self.fps = float(config.get("viewer_fps", 50))
        if self.fps <= 0.0:
            self.fps = 50.0
        self.frame_dt = 1.0 / self.fps
        self.loop_overrun_warning_seconds = float(
            config.get("loop_overrun_warning_seconds", _DEFAULT_LOOP_OVERRUN_WARNING_SECONDS)
        )
        self.loop_overrun_warning_interval_seconds = float(
            config.get(
                "loop_overrun_warning_interval_seconds",
                _DEFAULT_LOOP_OVERRUN_WARNING_INTERVAL_SECONDS,
            )
        )
        self.last_loop_overrun_warning_time = 0.0
        self.last_retarget_overrun_warning_time = 0.0
        self.time = 0.0
        self.runtime_device = wp.get_device()

        self.socket_path = config.get("optitrack_socket", _DEFAULT_SOCKET_PATH)
        self.receiver = UnixJsonFrameReceiver(self.socket_path)
        self.latest_source_frame: Optional[MocapFrame] = None

        source_skeleton_path = config.get("source_skeleton", _DEFAULT_SOURCE_SKELETON)
        self.skeleton, _ = bvh_utils.load_bvh(source_skeleton_path, source_type=self.retarget_source)
        self.pose_adapter = OptiTrackPoseAdapter(self.skeleton)
        self.source_renderer = KeypointSkeletonRenderer(
            self.skeleton,
            point_radius=float(config.get("source_point_radius", 0.025)),
            axis_scale=float(config.get("source_axis_scale", 0.08)),
        )
        self.world_coordinate_renderer = CoordinateRenderer()
        self.world_coordinate_scale = float(config.get("world_axis_scale", 0.2))
        self.world_origin_transform = [wp.transform_identity()]

        self.robot_base_offset = _resolve_viewer_robot_offset(config)
        # A live policy robot need not follow the reference's world trajectory.
        # Only feedback sampled around the actual robot supplies live terrain.
        self.terrain = None
        robot_terrain_config = config.get("robot_terrain", {})
        adaptation = dict(config.get("realtime_terrain_adaptation") or {})
        adaptation.update(robot_terrain_config.get("adaptation") or {})
        self.robot_terrain_receiver = None
        if robot_terrain_config.get("enabled", False):
            self.robot_terrain_receiver = RobotTerrainReceiver(
                robot_terrain_config.get("socket", "/tmp/soma_terrain.sock"),
                map_max_age=adaptation.get("map_max_age", 0.3),
                heading_max_age=adaptation.get("heading_max_age", 0.5),
                state_max_age=adaptation.get("state_max_age", 0.15),
            )
        self.show_terrain = bool(robot_terrain_config.get("show", True))
        self._terrain_points = np.empty((0, 3), dtype=np.float32)
        self._terrain_point_radii = None
        self._terrain_point_colors = None
        self._terrain_status = {"state": "waiting for robot feedback"}
        self._robot_source_instance = None
        self._last_robot_solve_time = None
        self._last_terrain_status = None
        self.retargeter = RealtimeNewtonRetargeter(
            self.skeleton,
            self.retarget_source,
            self.retarget_target,
            self.robot_base_offset,
            enable_post_processing=config.get("realtime_enable_post_processing", False),
            terrain=self.terrain,
            terrain_adaptation=config.get("realtime_terrain_adaptation"),
            motion_config=config.get("realtime_motion"),
            frame_dt=self.frame_dt,
            include_ground_plane=self.robot_terrain_receiver is None,
        )
        if self.robot_terrain_receiver is not None:
            self.retargeter.terrain_adapter = RobotTerrainAdapter(
                self.retargeter.pipeline.mapped_joints, adaptation,
            )
            print(
                "[INFO]: Robot-local terrain feedback enabled: "
                f"{robot_terrain_config.get('socket', '/tmp/soma_terrain.sock')}"
            )

        self.viewer.vsync = bool(config.get("viewer_vsync", False))
        self.viewer.renderer.set_title("OptiTrack Realtime Converter")
        self.viewer.set_model(self.retargeter.model)
        self.viewer.set_world_offsets([0, 0, 0])
        self.viewer.register_ui_callback(lambda ui: self.gui(ui), position="free")
        if "viewer_camera_position" in config:
            camera_position = np.asarray(config["viewer_camera_position"], dtype=np.float32)
            if camera_position.shape != (3,) or not np.isfinite(camera_position).all():
                raise ValueError("viewer_camera_position must contain finite [x, y, z].")
            self.viewer.set_camera(
                wp.vec3(*camera_position),
                float(config.get("viewer_camera_pitch", -18.0)),
                float(config.get("viewer_camera_yaw", 140.0)),
            )

        self.show_source = bool(config.get("show_source", True))
        self.show_robot = bool(config.get("show_robot", True))
        self.last_frame_time = 0.0
        self.last_source_stamp_ns: int | None = None
        self.source_sample_time = 0.0
        self.stream_reset_gap = float(config.get("realtime_stream_reset_gap", 1.0))
        if not np.isfinite(self.stream_reset_gap) or self.stream_reset_gap <= 0.0:
            raise ValueError("realtime_stream_reset_gap must be finite and positive.")
        self.frame_count = 0
        self.last_step_profile: dict[str, float] = {}
        self.last_render_profile: dict[str, float] = {}
        self.threaded_retargeting = bool(config.get("threaded_retargeting", True))
        self._shared_lock = threading.Lock()
        self._latest_retarget_q: np.ndarray | None = None
        self._latest_retarget_frame_count = 0
        self._visual_frame_count = 0
        self._retarget_running = False
        self._retarget_thread: threading.Thread | None = None
        self._retarget_exception: BaseException | None = None

        self.retarget_udp_enabled = bool(config.get("retarget_udp_enabled", True))
        self.retarget_udp: RetargetUdpPublisher | None = None
        if self.retarget_udp_enabled:
            udp_host = config.get("retarget_udp_host", config.get("udp_host", _DEFAULT_RETARGET_UDP_HOST))
            udp_port = int(config.get("retarget_udp_port", config.get("udp_port", _DEFAULT_RETARGET_UDP_PORT)))
            udp_queue_size = int(config.get("retarget_udp_queue_size", _DEFAULT_RETARGET_QUEUE_SIZE))
            root_pos_names, root_rot_names, dof_names, joint_q_names, root_name = _build_retarget_joint_names(
                self.retargeter.pipeline.ik_model
            )
            self.retarget_udp = RetargetUdpPublisher(
                udp_host,
                udp_port,
                queue_size=udp_queue_size,
                fps=self.fps,
                root_name=root_name,
                root_pos_names=root_pos_names,
                root_rot_names=root_rot_names,
                dof_names=dof_names,
                joint_q_names=joint_q_names,
            )
            print(
                f"[INFO]: Retarget UDP enabled: {udp_host}:{udp_port}, "
                f"queue_size={self.retarget_udp.queue_size}"
            )

        if self.robot_terrain_receiver is not None:
            self.robot_terrain_receiver.start()
        self.receiver.start()

    def close(self) -> None:
        self._stop_retarget_thread()
        self.receiver.stop()
        if self.robot_terrain_receiver is not None:
            self.robot_terrain_receiver.close()
        if self.retarget_udp is not None:
            self.retarget_udp.close()
        self.viewer.close()

    def _start_retarget_thread(self) -> None:
        if not self.threaded_retargeting or self._retarget_thread is not None:
            return
        self._retarget_running = True
        self._retarget_thread = threading.Thread(target=self._retarget_loop, name="optitrack-retarget", daemon=True)
        self._retarget_thread.start()
        print("[INFO]: Threaded retargeting enabled: retarget/UDP loop runs separately from GL rendering.")

    def _stop_retarget_thread(self) -> None:
        self._retarget_running = False
        if self._retarget_thread is not None and self._retarget_thread is not threading.current_thread():
            self._retarget_thread.join(timeout=1.0)
        self._retarget_thread = None

    def step(self, update_visual_state: bool = True) -> None:
        step_start = time.perf_counter()
        self.time += self.frame_dt
        frame, frame_time = self.receiver.latest()
        receive_elapsed = time.perf_counter() - step_start
        if getattr(self, "robot_terrain_receiver", None) is not None:
            self._step_with_robot_terrain(frame, frame_time, step_start, update_visual_state)
            return
        if frame is None or frame_time <= self.last_frame_time:
            self.last_step_profile = {"receive": receive_elapsed, "idle": 0.0}
            return

        stamp_ns = _source_stamp_ns(frame.stamp)
        if stamp_ns is not None and stamp_ns == self.last_source_stamp_ns:
            self.last_step_profile = {"receive": receive_elapsed, "duplicate": 0.0}
            return
        arrival_dt = frame_time - self.last_frame_time if self.last_frame_time > 0.0 else self.frame_dt
        source_dt = arrival_dt
        clock_restarted = False
        if stamp_ns is not None and self.last_source_stamp_ns is not None:
            source_dt = (stamp_ns - self.last_source_stamp_ns) * 1.0e-9
            clock_restarted = source_dt <= 0.0
        if (clock_restarted or arrival_dt > self.stream_reset_gap
                or source_dt > self.stream_reset_gap):
            # Keep the original mocap-to-scene alignment across a live-stream
            # interruption. Clear contact/IK and UDP derivative history together,
            # on the retarget worker, before consuming the resumed observation.
            self.retargeter.reset(reset_placement=False)
            if self.retarget_udp is not None:
                self.retarget_udp.reset()
            source_dt = self.frame_dt
            print("[INFO]: Live stream resumed/reset; cleared terrain and UDP history.")

        self.latest_source_frame = frame
        adapter_start = time.perf_counter()
        source_instance = self.pose_adapter.update(frame)
        adapter_elapsed = time.perf_counter() - adapter_start
        solve_start = time.perf_counter()
        retarget_q = self.retargeter.solve(
            source_instance, update_visual_state=update_visual_state, dt=source_dt,
        )
        solve_elapsed = time.perf_counter() - solve_start
        self.last_frame_time = frame_time
        self.last_source_stamp_ns = stamp_ns
        self.source_sample_time += source_dt
        self.frame_count += 1
        if not update_visual_state:
            with self._shared_lock:
                self._latest_retarget_q = retarget_q.copy()
                self._latest_retarget_frame_count = self.frame_count
        queue_start = time.perf_counter()
        if self.retarget_udp is not None:
            self.retarget_udp.update(
                retarget_q,
                frame_index=self.frame_count,
                motion_time=self.time,
                sample_time=self.source_sample_time,
                source_stamp=frame.stamp,
            )
        queue_elapsed = time.perf_counter() - queue_start
        self.last_step_profile = {
            "receive": receive_elapsed,
            "adapter": adapter_elapsed,
            "solve": solve_elapsed,
            "queue": queue_elapsed,
        }

    def _step_with_robot_terrain(self, frame, frame_time, step_start, update_visual_state):
        """Consume current observations on an independent, causal solve clock."""
        now = time.monotonic()
        adapter = self.retargeter.terrain_adapter
        adapter.set_snapshot(self.robot_terrain_receiver.latest())
        new_sample = frame is not None and frame_time > self.last_frame_time
        stamp_ns = _source_stamp_ns(frame.stamp) if frame is not None else None
        if stamp_ns is not None and stamp_ns == self.last_source_stamp_ns:
            new_sample = False
        source_dt = self.frame_dt
        if new_sample:
            arrival_dt = frame_time - self.last_frame_time if self.last_frame_time > 0 else self.frame_dt
            source_dt = arrival_dt
            if stamp_ns is not None and self.last_source_stamp_ns is not None:
                source_dt = (stamp_ns - self.last_source_stamp_ns) * 1e-9
            if source_dt <= 0 or source_dt > self.stream_reset_gap or arrival_dt > self.stream_reset_gap:
                self.retargeter.reset(reset_placement=False)
                if self.retarget_udp is not None:
                    self.retarget_udp.reset()
                self._last_robot_solve_time = None
                source_dt = self.frame_dt
                # reset() clears temporal state, so install the current snapshot again.
                adapter.set_snapshot(self.robot_terrain_receiver.latest())
            self._robot_source_instance = self.pose_adapter.update(frame)
            self.latest_source_frame = frame
            self.last_frame_time = frame_time
            self.last_source_stamp_ns = stamp_ns
            self.source_sample_time += source_dt
        if self._robot_source_instance is None:
            self.last_step_profile = {"idle": time.perf_counter() - step_start}
            return

        solve_dt = self.frame_dt if self._last_robot_solve_time is None else max(now - self._last_robot_solve_time, 1e-6)
        retarget_q = self.retargeter.solve(
            self._robot_source_instance, update_visual_state=update_visual_state,
            dt=solve_dt, new_sample=new_sample, sample_dt=source_dt,
        )
        self._last_robot_solve_time = now
        self.frame_count += 1
        points = adapter.debug_points()
        terrain_state = adapter.status.get("state", "unknown")
        if terrain_state != getattr(self, "_last_terrain_status", None):
            self._last_terrain_status = terrain_state
            print(f"[INFO]: Robot terrain: {terrain_state}")
        with self._shared_lock:
            self._terrain_points = points.copy()
            self._terrain_status = dict(adapter.status)
            if not update_visual_state:
                self._latest_retarget_q = retarget_q.copy()
                self._latest_retarget_frame_count = self.frame_count
        if self.retarget_udp is not None:
            # Map-only updates change q too. Never differentiate these results
            # using a repeated mocap timestamp, or number them as duplicate poses.
            self.retarget_udp.update(
                retarget_q, frame_index=self.frame_count, motion_time=self.time,
                sample_time=now, source_stamp=self.latest_source_frame.stamp,
            )
        self.last_step_profile = {"robot_terrain_solve": time.perf_counter() - step_start}

    def _retarget_loop(self) -> None:
        rate_limiter = LoopRateLimiter(self.fps)
        try:
            with wp.ScopedDevice(self.runtime_device):
                while self._retarget_running:
                    loop_start = time.perf_counter()
                    step_start = loop_start
                    self.step(update_visual_state=False)
                    step_elapsed = time.perf_counter() - step_start
                    udp_start = time.perf_counter()
                    if self.retarget_udp is not None and self.retarget_udp.has_frames():
                        self.retarget_udp.send(self.frame_count, self.retarget_source, self.retarget_target)
                    udp_elapsed = time.perf_counter() - udp_start
                    loop_end = time.perf_counter()
                    elapsed = loop_end - loop_start
                    if elapsed > self.loop_overrun_warning_seconds:
                        warning_due = (
                            loop_end - self.last_retarget_overrun_warning_time
                            >= self.loop_overrun_warning_interval_seconds
                        )
                        if warning_due:
                            print(
                                f"[WARNING]: OptiTrack retarget loop overrun: "
                                f"total={elapsed:.4f}s > {self.loop_overrun_warning_seconds:.4f}s "
                                f"(step={step_elapsed:.4f}s, udp={udp_elapsed:.4f}s)"
                            )
                            if self.last_step_profile:
                                step_profile = ", ".join(
                                    f"{name}={value:.4f}s"
                                    for name, value in self.last_step_profile.items()
                                )
                                print(f"[WARNING]: Step breakdown: {step_profile}")
                            if self.retargeter.last_solve_profile:
                                solve_profile = ", ".join(
                                    f"{name}={value:.4f}s"
                                    for name, value in self.retargeter.last_solve_profile.items()
                                )
                                print(f"[WARNING]: Solve breakdown: {solve_profile}")
                            self.last_retarget_overrun_warning_time = loop_end
                    rate_limiter.sleep()
        except BaseException as exc:
            self._retarget_exception = exc
            self._retarget_running = False

    def _consume_latest_retarget_q(self) -> np.ndarray | None:
        with self._shared_lock:
            if self._latest_retarget_q is None or self._latest_retarget_frame_count <= self._visual_frame_count:
                return None
            retarget_q = self._latest_retarget_q.copy()
            self._visual_frame_count = self._latest_retarget_frame_count
            return retarget_q

    def render(self) -> None:
        begin_start = time.perf_counter()
        self.viewer.begin_frame(self.time)
        begin_elapsed = time.perf_counter() - begin_start

        visual_start = time.perf_counter()
        if self.threaded_retargeting:
            retarget_q = self._consume_latest_retarget_q()
            if retarget_q is not None:
                self.retargeter.update_visual_state(retarget_q)
        visual_elapsed = time.perf_counter() - visual_start

        world_start = time.perf_counter()
        self.world_coordinate_renderer.draw(self.viewer, self.world_origin_transform, self.world_coordinate_scale, 1)
        world_elapsed = time.perf_counter() - world_start

        source_elapsed = 0.0
        if self.show_source and self.latest_source_frame is not None:
            source_start = time.perf_counter()
            self.source_renderer.draw(self.viewer, self.latest_source_frame)
            source_elapsed = time.perf_counter() - source_start

        robot_elapsed = 0.0
        if self.show_robot:
            robot_start = time.perf_counter()
            self.viewer.log_state(self.retargeter.state)
            robot_elapsed = time.perf_counter() - robot_start

        if self.robot_terrain_receiver is not None:
            with self._shared_lock:
                terrain_points = self._terrain_points.copy()
            if self.show_terrain and len(terrain_points):
                if self._terrain_point_radii is None or self._terrain_point_radii.size != len(terrain_points):
                    self._terrain_point_radii = wp.full(len(terrain_points), 0.016, dtype=wp.float32)
                    self._terrain_point_colors = wp.full(
                        len(terrain_points), wp.vec3(0.38, 0.65, 0.52), dtype=wp.vec3,
                    )
                self.viewer.log_points(
                    "/optitrack/robot_terrain",
                    wp.array(terrain_points + self.robot_base_offset, dtype=wp.vec3),
                    radii=self._terrain_point_radii, colors=self._terrain_point_colors,
                )
            else:
                self.viewer.log_points("/optitrack/robot_terrain", None)

        end_start = time.perf_counter()
        self.viewer.end_frame()
        end_elapsed = time.perf_counter() - end_start
        self.last_render_profile = {
            "begin": begin_elapsed,
            "visual": visual_elapsed,
            "world": world_elapsed,
            "source": source_elapsed,
            "robot": robot_elapsed,
            "end": end_elapsed,
        }

    def run(self) -> None:
        rate_limiter = LoopRateLimiter(self.fps)
        try:
            self._start_retarget_thread()
            while self.viewer.is_running():
                if self._retarget_exception is not None:
                    raise RuntimeError("OptiTrack retarget thread failed.") from self._retarget_exception
                loop_start = time.perf_counter()
                step_elapsed = 0.0
                udp_elapsed = 0.0
                if not self.threaded_retargeting:
                    step_start = loop_start
                    self.step()
                    step_elapsed = time.perf_counter() - step_start
                    udp_start = time.perf_counter()
                    if self.retarget_udp is not None and self.retarget_udp.has_frames():
                        self.retarget_udp.send(self.frame_count, self.retarget_source, self.retarget_target)
                    udp_elapsed = time.perf_counter() - udp_start
                render_start = time.perf_counter()
                self.render()
                render_elapsed = time.perf_counter() - render_start
                loop_end = time.perf_counter()
                elapsed = loop_end - loop_start
                if elapsed > self.loop_overrun_warning_seconds:
                    warning_due = (
                        loop_end - self.last_loop_overrun_warning_time
                        >= self.loop_overrun_warning_interval_seconds
                    )
                    if warning_due:
                        print(
                            f"[WARNING]: OptiTrack render loop overrun: "
                            f"total={elapsed:.4f}s > {self.loop_overrun_warning_seconds:.4f}s "
                            f"(step={step_elapsed:.4f}s, udp={udp_elapsed:.4f}s, "
                            f"render={render_elapsed:.4f}s)"
                        )
                        if not self.threaded_retargeting and self.last_step_profile:
                            step_profile = ", ".join(
                                f"{name}={value:.4f}s"
                                for name, value in self.last_step_profile.items()
                            )
                            print(f"[WARNING]: Step breakdown: {step_profile}")
                        if not self.threaded_retargeting and self.retargeter.last_solve_profile:
                            solve_profile = ", ".join(
                                f"{name}={value:.4f}s"
                                for name, value in self.retargeter.last_solve_profile.items()
                            )
                            print(f"[WARNING]: Solve breakdown: {solve_profile}")
                        if self.last_render_profile:
                            render_profile = ", ".join(
                                f"{name}={value:.4f}s"
                                for name, value in self.last_render_profile.items()
                            )
                            print(f"[WARNING]: Render breakdown: {render_profile}")
                        self.last_loop_overrun_warning_time = loop_end
                rate_limiter.sleep()
        finally:
            self.close()

    def gui(self, ui) -> None:
        viewport = ui.get_main_viewport()
        panel_size = ui.ImVec2(360, 245)
        ui.set_next_window_pos(ui.ImVec2(viewport.size.x - 370, 10))
        ui.set_next_window_size(panel_size)
        ui.set_next_window_bg_alpha(0.9)
        ui.begin("OptiTrack", flags=(ui.WindowFlags_.no_collapse | ui.WindowFlags_.no_resize))
        _, self.show_source = ui.checkbox("Show Raw Socket Data", self.show_source)
        _, self.show_robot = ui.checkbox("Show Robot", self.show_robot)
        ui.text(f"Socket: {self.socket_path}")
        ui.text(f"Frames: {self.frame_count}")
        ui.text(f"Retarget: {self.retarget_source} -> {self.retarget_target}")
        if self.retarget_udp is not None:
            ui.text(f"UDP: {self.retarget_udp.host}:{self.retarget_udp.port}")
        ui.text(f"Threaded Retarget: {self.threaded_retargeting}")
        if self.robot_terrain_receiver is not None:
            _, self.show_terrain = ui.checkbox("Show Robot Heightmap", self.show_terrain)
            with self._shared_lock:
                status = dict(self._terrain_status)
            ui.text(f"Terrain: {status.get('state', 'waiting')}")
        else:
            ui.text("Robot terrain feedback: disabled")
        ui.text("Source Display: raw socket frame")
        ui.text(
            "Robot Offset: "
            f"[{self.robot_base_offset[0]:.2f}, {self.robot_base_offset[1]:.2f}, {self.robot_base_offset[2]:.2f}]"
        )
        ui.end()


def _resolve_runtime_settings(config: dict, fallback_device: str) -> tuple[str, str]:
    execution_mode = str(config.get("execution_mode", "gpu_parallel")).strip().lower()
    runtime_device = str(config.get("runtime_device", fallback_device)).strip()
    if execution_mode == "cpu_serial":
        runtime_device = "cpu"
    elif execution_mode not in ("gpu_parallel", "cpu_serial"):
        execution_mode = "gpu_parallel"
    return runtime_device, execution_mode


def _require_runtime_device(runtime_device: str) -> None:
    """Explain unavailable CUDA before entering the requested device scope."""
    if (runtime_device == "cuda" or runtime_device.startswith("cuda:")) and not wp.is_cuda_available():
        print(
            "[ERROR]: CUDA is unavailable: driver initialization failed or no CUDA device is accessible. "
            "Run nvidia-smi in the same host environment and retry with this project's .venv/bin/python. "
            "CPU execution does not guarantee OpenGL viewer support."
        )
        raise SystemExit(1)


def _apply_terrain_options(config: dict, args) -> dict:
    """Configure feedback terrain independently of the reference world frame."""
    config = dict(config)
    terrain = dict(config.get("robot_terrain") or {})
    if args.terrain_socket is not None:
        terrain.update(enabled=True, socket=args.terrain_socket)
    if args.no_terrain_adaptation:
        terrain["enabled"] = False
    if terrain:
        config["robot_terrain"] = terrain
    if (config.get("terrain") or {}).get("enabled", True) and config.get("terrain"):
        raise ValueError(
            "Live OptiTrack terrain now comes from robot_terrain feedback; "
            "remove the static 'terrain' config. XML terrain remains available in the BVH converter."
        )
    if terrain.get("enabled", False):
        config.setdefault("realtime_motion", {
            "yaw_degrees": 0.0, "origin": [0.0, 0.0, 0.0], "recenter_xy": True,
        })
    if args.motion_yaw is not None or args.motion_origin is not None:
        motion = dict(config.get("realtime_motion") or {})
        if args.motion_yaw is not None:
            motion["yaw_degrees"] = args.motion_yaw
        if args.motion_origin is not None:
            motion["origin"] = args.motion_origin
        config["realtime_motion"] = motion
    return config


def main() -> None:
    import newton.examples

    parser = newton.examples.create_parser()
    parser.set_defaults(viewer="null")
    parser.add_argument(
        "--config",
        type=lambda x: None if x == "None" else str(x),
        default="./assets/optitrack_to_csv_converter_config.json",
        help="Input json config file.",
    )
    parser.add_argument(
        "--terrain-socket", default=None,
        help="Receive robot-local terrain and SONIC heading feedback at this Unix datagram socket.",
    )
    parser.add_argument(
        "--no-terrain-adaptation", action="store_true",
        help="Disable robot terrain feedback and send the original flat-ground reference.",
    )
    parser.add_argument(
        "--motion-yaw", type=float, default=None,
        help="Rotate live reference IK targets around world Z in degrees.",
    )
    parser.add_argument(
        "--motion-origin", nargs=3, type=float, default=None, metavar=("X", "Y", "Z"),
        help="Place the first reference pelvis at X/Y and add Z to its source height.",
    )

    # Validate CUDA before Newton creates a viewer or applies its --device flag.
    args = parser.parse_args()
    if not pathlib.Path(args.config).exists():
        print(f"[ERROR]: Main config json file not found: {args.config}")
        raise SystemExit(1)

    config = _apply_terrain_options(io_utils.load_json(args.config), args)
    config.setdefault("retarget_source", "optitrack")
    config.setdefault("retarget_target", "unitree_g1")
    runtime_device, execution_mode = _resolve_runtime_settings(config, args.device)
    print(f"[INFO]: Runtime device = {runtime_device}, execution mode = {execution_mode}")
    print(f"[INFO]: Using OptiTrack socket = {config.get('optitrack_socket', _DEFAULT_SOCKET_PATH)}")

    _require_runtime_device(runtime_device)
    if args.device is not None and args.device != runtime_device:
        _require_runtime_device(args.device)

    viewer, args = newton.examples.init(parser)
    if isinstance(viewer, newton.viewer.ViewerNull):
        print("[ERROR]: Realtime OptiTrack converter requires a viewer, for example --viewer gl.")
        raise SystemExit(1)

    with wp.ScopedDevice(runtime_device):
        app = OptiTrackConverterApp(viewer, config)
        app.run()


if __name__ == "__main__":
    main()
