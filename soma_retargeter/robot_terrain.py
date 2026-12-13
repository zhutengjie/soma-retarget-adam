"""Causal terrain correction from robot-local, ground-only height maps.

The simulator and SONIC publish independent messages to a Unix datagram socket.
Positions do not share the retargeter's world frame: SONIC's reference heading
maps reference offsets around the pelvis into the robot's observed world.
Only numpy and the Python standard library are required by this module.
"""

from __future__ import annotations

import errno
import json
import math
import os
import socket
import stat
import threading
import time
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from .realtime_terrain import CausalTerrainAdapter, _Spring, _multiply_quaternions, _slerp


HEIGHTMAP_SCHEMA = "soma_retargeter.robot_heightmap.v1"
HEADING_SCHEMA = "soma_retargeter.sonic_reference.v1"
STATE_SCHEMA = "soma_retargeter.robot_state.v1"
MAX_DATAGRAM_BYTES = 200_000


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite numeric data")
    return float(value)


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _vector(value, name, length):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{name} must have {length} components")
    return tuple(_number(x, name) for x in value)


def _quaternion(value, name):
    result = _vector(value, name, 4)
    norm = math.sqrt(sum(x * x for x in result))
    if not 0.99 <= norm <= 1.01:
        raise ValueError(f"{name} must be a unit xyzw quaternion")
    return tuple(x / norm for x in result)


def _header(message):
    session = message.get("session_id")
    if not isinstance(session, str) or not session or len(session) > 128:
        raise ValueError("session_id must be a nonempty string of at most 128 characters")
    return (_integer(message.get("sequence"), "sequence"),
            _integer(message.get("stamp_ns"), "stamp_ns", 1), session)


def _rotate_xy(xy, yaw):
    xy = np.asarray(xy, dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    return xy @ np.array(((c, s), (-s, c)))


def _quaternion_yaw(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


@dataclass(frozen=True)
class TerrainFoot:
    position_worldsole: tuple[float, float, float]
    contact: bool

    @property
    def position_world(self):
        """Observed sole center, in simulator world coordinates."""
        return self.position_worldsole


@dataclass(frozen=True)
class RobotHeightMap:
    sequence: int
    stamp_ns: int
    session_id: str
    sim_time: float
    resolution: float
    width: int
    height: int
    origin_xy: tuple[float, float]
    base_position_world: tuple[float, float, float]
    base_quaternion_xyzw: tuple[float, float, float, float]
    base_yaw: float
    heights: np.ndarray
    feet: object
    terrain_geom_names: tuple[str, ...]
    frame: str = "base_yaw"

    def world_to_map_xy(self, world_position):
        return _rotate_xy(np.asarray(world_position)[..., :2]
                          - np.asarray(self.base_position_world)[:2], -self.base_yaw)

    def sample(self, xy, *, step_height_threshold=0.06):
        """Return (base-relative height, map normal), or None for unknown space.

        Nodes lie at origin_xy + (column, row) * resolution. Smooth cells use
        bilinear interpolation. A discontinuous cell uses its highest vertex
        and an upright normal, never a fictional ramp across a stair riser.
        Unknown vertices with nonzero interpolation weight invalidate a query.
        """
        xy = np.asarray(xy, dtype=np.float64)
        if xy.shape != (2,) or not np.all(np.isfinite(xy)):
            return None
        p = (xy - self.origin_xy) / self.resolution
        if np.any(p < -1e-8) or p[0] > self.width - 1 + 1e-8 or p[1] > self.height - 1 + 1e-8:
            return None
        p = np.clip(p, (0, 0), (self.width - 1, self.height - 1))
        ix, iy = min(int(p[0]), self.width - 2), min(int(p[1]), self.height - 2)
        tx, ty = p[0] - ix, p[1] - iy
        cell = self.heights[iy:iy + 2, ix:ix + 2]
        weights = np.array((((1 - tx) * (1 - ty), tx * (1 - ty)),
                            ((1 - tx) * ty, tx * ty)))
        used = weights > 1e-8
        if not np.all(np.isfinite(cell[used])):
            return None
        # At an exact known node bordering unknown space height is usable,
        # but a slope cannot be inferred from its missing neighbors.
        if not np.all(np.isfinite(cell)):
            return float(np.sum(cell[used] * weights[used])), np.array((0.0, 0.0, 1.0))
        if float(np.ptp(cell)) > step_height_threshold:
            return float(np.max(cell[used])), np.array((0.0, 0.0, 1.0))
        value = float(np.sum(cell * weights))
        dx = ((cell[0, 1] - cell[0, 0]) * (1 - ty)
              + (cell[1, 1] - cell[1, 0]) * ty) / self.resolution
        dy = ((cell[1, 0] - cell[0, 0]) * (1 - tx)
              + (cell[1, 1] - cell[0, 1]) * tx) / self.resolution
        normal = np.array((-dx, -dy, 1.0))
        return value, normal / np.linalg.norm(normal)


@dataclass(frozen=True)
class SonicReferenceHeading:
    sequence: int
    stamp_ns: int
    session_id: str
    active: bool
    reference_to_world_quaternion_xyzw: tuple[float, float, float, float]
    reference_frame_index: int

    @property
    def yaw(self):
        return _quaternion_yaw(self.reference_to_world_quaternion_xyzw)


@dataclass(frozen=True)
class RobotTerrainState:
    sequence: int
    stamp_ns: int
    session_id: str
    sim_time: float
    base_position_world: tuple[float, float, float]
    base_quaternion_xyzw: tuple[float, float, float, float]
    base_yaw: float
    feet: object


@dataclass(frozen=True)
class RobotTerrainSnapshot:
    heightmap: RobotHeightMap | None = None
    heading: SonicReferenceHeading | None = None
    received_map_ns: int = 0
    received_heading_ns: int = 0
    robot_state: RobotTerrainState | None = None
    received_state_ns: int = 0


def _parse_robot_state(data):
    sequence, stamp_ns, session = _header(data)
    feet = data.get("feet")
    if not isinstance(feet, dict):
        raise ValueError("feet must contain left and right observations")
    parsed_feet = {}
    for name in ("left", "right"):
        foot = feet.get(name)
        if not isinstance(foot, dict) or not isinstance(foot.get("contact"), bool):
            raise ValueError(f"feet.{name}.contact must be boolean")
        position = foot.get("position_world", foot.get("position_worldsole"))
        parsed_feet[name] = TerrainFoot(_vector(position, f"feet.{name}.position_world", 3), foot["contact"])
    yaw = _number(data.get("base_yaw"), "base_yaw")
    quaternion = _quaternion(data.get("base_quaternion_xyzw"), "base_quaternion_xyzw")
    mismatch = math.atan2(math.sin(yaw - _quaternion_yaw(quaternion)),
                          math.cos(yaw - _quaternion_yaw(quaternion)))
    if abs(mismatch) > 0.002:
        raise ValueError("base_yaw disagrees with base_quaternion_xyzw")
    return RobotTerrainState(sequence, stamp_ns, session, _number(data.get("sim_time"), "sim_time"),
                             _vector(data.get("base_position_world"), "base_position_world", 3),
                             quaternion, yaw, MappingProxyType(parsed_feet))


def parse_terrain_message(data):
    """Validate one wire message without changing receiver state."""
    if isinstance(data, (bytes, bytearray, str)):
        if len(data) > MAX_DATAGRAM_BYTES:
            raise ValueError("terrain datagram exceeds size limit")
        try:
            data = json.loads(data)
        except (ValueError, UnicodeError) as exc:
            raise ValueError("invalid terrain JSON") from exc
    if not isinstance(data, dict):
        raise ValueError("terrain message must be a JSON object")
    sequence, stamp_ns, session = _header(data)
    if data.get("schema") == HEADING_SCHEMA:
        active = data.get("active")
        if not isinstance(active, bool):
            raise ValueError("active must be boolean")
        q = _quaternion(data.get("reference_to_world_quaternion_xyzw"),
                        "reference_to_world_quaternion_xyzw")
        # This mapping is a heading offset, not full base roll/pitch.
        if abs(q[0]) > 1e-4 or abs(q[1]) > 1e-4:
            raise ValueError("SONIC reference mapping must be yaw-only")
        return SonicReferenceHeading(sequence, stamp_ns, session, active, q,
                                     _integer(data.get("reference_frame_index"),
                                              "reference_frame_index", -1))
    if data.get("schema") == STATE_SCHEMA:
        return _parse_robot_state(data)
    if data.get("schema") != HEIGHTMAP_SCHEMA:
        raise ValueError("unrecognized terrain schema")
    if data.get("frame") != "base_yaw":
        raise ValueError("heightmap frame must be base_yaw")
    width, height = (_integer(data.get(n), n, 2) for n in ("width", "height"))
    if width > 257 or height > 257 or width * height > 16384:
        raise ValueError("heightmap dimensions exceed bounded-work limit")
    resolution = _number(data.get("resolution"), "resolution")
    if not 0.001 <= resolution <= 1.0:
        raise ValueError("resolution must be between 0.001 and 1 meter")
    raw = data.get("heights")
    if not isinstance(raw, list) or len(raw) != width * height:
        raise ValueError("heights must be a flat row-major array matching dimensions")
    values = [math.nan if v is None else _number(v, "heights") for v in raw]
    # An immutable bytes backing also prevents consumers from re-enabling writes.
    heights = np.frombuffer(np.asarray(values, dtype=np.float64).tobytes(), dtype=np.float64).reshape(height, width)
    state = _parse_robot_state(data)
    names = data.get("terrain_geom_names")
    if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names):
        raise ValueError("terrain_geom_names must be an array of geometry names")
    return RobotHeightMap(sequence, stamp_ns, session,
                          state.sim_time, resolution, width, height,
                          _vector(data.get("origin_xy"), "origin_xy", 2),
                          state.base_position_world, state.base_quaternion_xyzw, state.base_yaw,
                          heights, state.feet, tuple(names))


class RobotTerrainReceiver:
    """Latest-only bounded Unix datagram reader, with independently ordered topics.

    All timestamps are CLOCK_MONOTONIC nanoseconds on the same host. A new
    publisher session may reset sequence/sim_time, but cannot move the clock
    backward. Stale/duplicate packets never replace the latest valid snapshot.
    """

    def __init__(self, socket_path="/tmp/soma_terrain.sock", *, map_max_age=0.3, heading_max_age=0.5,
                 state_max_age=0.15):
        self.socket_path = os.fspath(socket_path)
        self.map_max_age = float(map_max_age)
        self.heading_max_age = float(heading_max_age)
        self.state_max_age = float(state_max_age)
        if not all(math.isfinite(x) and x > 0 for x in (self.map_max_age, self.heading_max_age, self.state_max_age)):
            raise ValueError("map and heading maximum ages must be finite and positive")
        self._lock = threading.Lock()
        self._snapshot = RobotTerrainSnapshot()
        self._stop = threading.Event()
        self._thread = None
        self._socket = None
        self._socket_identity = None
        self._retired_sessions = {name: [] for name in ("heightmap", "heading", "robot_state")}
        self.accepted = 0
        self.rejected = 0
        self.last_error = ""

    def latest(self):
        with self._lock:
            return self._snapshot

    def ingest(self, data, *, received_ns=None):
        """Accept a datagram; exposed for deterministic transport-free tests."""
        now = time.monotonic_ns() if received_ns is None else int(received_ns)
        try:
            message = parse_terrain_message(data)
            is_map = isinstance(message, RobotHeightMap)
            is_state = isinstance(message, RobotTerrainState)
            field = "heightmap" if is_map else "robot_state" if is_state else "heading"
            receipt_field = "received_map_ns" if is_map else "received_state_ns" if is_state else "received_heading_ns"
            maximum_age = self.map_max_age if is_map else self.state_max_age if is_state else self.heading_max_age
            age = (now - message.stamp_ns) * 1e-9
            if age < -0.05 or age > maximum_age:
                raise ValueError("message clock is future-dated or stale (requires same-host CLOCK_MONOTONIC)")
            with self._lock:
                old = getattr(self._snapshot, field)
                retired = self._retired_sessions[field]
                if message.session_id in retired:
                    raise ValueError("message belongs to a retired publisher session")
                if old is not None:
                    if message.stamp_ns <= old.stamp_ns:
                        raise ValueError("duplicate or out-of-order message timestamp")
                    if message.session_id == old.session_id and message.sequence <= old.sequence:
                        raise ValueError("duplicate or out-of-order message sequence")
                    if message.session_id != old.session_id:
                        retired.append(old.session_id)
                        del retired[:-64]
                self._snapshot = replace(self._snapshot, **{field: message, receipt_field: now})
                self.accepted += 1
                self.last_error = ""
            return True
        except (ValueError, TypeError, OverflowError) as exc:
            with self._lock:
                self.rejected += 1
                self.last_error = str(exc)
            return False

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return self
        if len(os.fsencode(self.socket_path)) > 107:
            raise ValueError("Unix socket path exceeds 107 bytes")
        try:
            previous = os.lstat(self.socket_path)
        except FileNotFoundError:
            previous = None
        if previous is not None:
            if not stat.S_ISSOCK(previous.st_mode):
                raise RuntimeError(f"Refusing to replace non-socket path: {self.socket_path}")
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as probe:
                try:
                    probe.connect(self.socket_path)
                except OSError as exc:
                    if exc.errno not in (errno.ECONNREFUSED, errno.ENOENT):
                        raise
                else:
                    raise RuntimeError(f"Terrain socket is already in use: {self.socket_path}")
            try:
                current = os.lstat(self.socket_path)
                if (current.st_dev, current.st_ino) != (previous.st_dev, previous.st_ino):
                    raise RuntimeError("Terrain socket changed during stale-socket cleanup")
                os.unlink(self.socket_path)
            except FileNotFoundError:
                pass
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            sock.bind(self.socket_path)
            identity = os.lstat(self.socket_path)
            self._socket_identity = (identity.st_dev, identity.st_ino)
            sock.settimeout(0.1)
            self._socket = sock
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="robot-terrain", daemon=True)
            self._thread.start()
        except BaseException:
            sock.close()
            self._unlink_owned_socket()
            raise
        return self

    def _run(self):
        while not self._stop.is_set():
            try:
                data, _, flags, _ = self._socket.recvmsg(MAX_DATAGRAM_BYTES)
                if flags & socket.MSG_TRUNC:
                    with self._lock:
                        self.rejected += 1
                        self.last_error = "truncated oversized terrain datagram"
                    continue
                self.ingest(data)
            except socket.timeout:
                continue
            except OSError as exc:
                if not self._stop.is_set():
                    with self._lock:
                        self.last_error = f"terrain receive error: {exc}"
                break

    def _unlink_owned_socket(self):
        if self._socket_identity is None:
            return
        try:
            current = os.lstat(self.socket_path)
            if stat.S_ISSOCK(current.st_mode) and (current.st_dev, current.st_ino) == self._socket_identity:
                os.unlink(self.socket_path)
        except FileNotFoundError:
            pass
        self._socket_identity = None

    def close(self):
        self._stop.set()
        if self._socket is not None:
            self._socket.close()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._thread = None
        self._socket = None
        self._unlink_owned_socket()

    stop = close


class RobotTerrainAdapter:
    """Soft foot placement in a robot-local map; no moving-frame foot locks.

    Correction heights are relative to observed support terrain. Raising or
    lowering the robot's base therefore cannot create a fictitious terrain
    offset. Missing/stale maps or heading freeze the last correction, while the
    current raw motion keeps flowing. No future source frames are inspected.
    """

    DEFAULTS = {
        **CausalTerrainAdapter.DEFAULTS,
        "lock_feet": False,
        "map_max_age": 0.3,
        "heading_max_age": 0.5,
        "state_max_age": 0.15,
        "max_foot_offset": 0.35,
        "max_body_offset": 0.12,
        "body_height_scale": 0.35,
        "step_height_threshold": 0.06,
        "max_correction_speed": 2.0,
    }

    def __init__(self, joint_names, config=None):
        self.joint_names = list(joint_names)
        self.config = dict(self.DEFAULTS)
        if config:
            unknown = set(config) - set(self.DEFAULTS)
            if unknown:
                raise ValueError(f"Unknown robot terrain settings: {sorted(unknown)}")
            self.config.update(config)
        for name, value in self.config.items():
            if name in ("enabled", "align_feet", "lock_feet"):
                if not isinstance(value, bool):
                    raise ValueError(f"{name} must be boolean")
            elif name == "source_ground_height":
                if value is not None and not math.isfinite(float(value)):
                    raise ValueError("source_ground_height must be finite")
            elif not math.isfinite(float(value)) or float(value) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("map_max_age", "heading_max_age", "state_max_age", "max_dt", "max_correction_speed"):
            if self.config[name] <= 0:
                raise ValueError(f"{name} must be positive")
        if self.config["max_foot_tilt_degrees"] > 85:
            raise ValueError("max_foot_tilt_degrees must be <= 85")
        roots = ("Hips", "pelvis", "Pelvis", "root", "Root")
        self.root_index = next((self.joint_names.index(n) for n in roots if n in self.joint_names), 0)
        aliases = {"left": ("LeftFoot", "LEFT_FOOT", "left_foot"),
                   "right": ("RightFoot", "RIGHT_FOOT", "right_foot")}
        self.foot_indices = {side: next((self.joint_names.index(n) for n in names if n in self.joint_names), None)
                             for side, names in aliases.items()}
        self.foot_indices = {side: index for side, index in self.foot_indices.items() if index is not None}
        if not self.joint_names or len(self.foot_indices) != 2:
            raise ValueError("Robot terrain adaptation needs a root and left/right foot targets")
        self._snapshot = RobotTerrainSnapshot()
        self.reset()

    def set_snapshot(self, snapshot):
        if not isinstance(snapshot, RobotTerrainSnapshot):
            raise TypeError("snapshot must be RobotTerrainSnapshot")
        self._snapshot = snapshot

    def reset(self):
        self._body = _Spring(0.0)
        self._feet = {side: _Spring(0.0) for side in self.foot_indices}
        self._normals = {side: np.array((0.0, 0.0, 0.0, 1.0)) for side in self.foot_indices}
        self._ground_height = self.config["source_ground_height"]
        self._previous = None
        self._source_speeds = {side: math.inf for side in self.foot_indices}
        self._debug = np.empty((0, 3), dtype=np.float32)
        self.status = {"state": "waiting_heightmap", "valid": False}

    def debug_points(self):
        """Copy finite map nodes in the continuous reference frame, before display offsets."""
        return self._debug.copy()

    def _availability(self, now):
        snapshot = self._snapshot
        terrain, heading = snapshot.heightmap, snapshot.heading
        if terrain is None:
            return "waiting_heightmap"
        age = (now - terrain.stamp_ns) * 1e-9
        if age < -0.05 or age > self.config["map_max_age"]:
            return "stale_heightmap"
        if heading is None:
            return "waiting_heading"
        age = (now - heading.stamp_ns) * 1e-9
        if age < -0.05 or age > self.config["heading_max_age"]:
            return "stale_heading"
        if not heading.active:
            return "reference_inactive"
        state = snapshot.robot_state
        if state is not None and state.stamp_ns >= terrain.stamp_ns:
            if state.session_id != terrain.session_id:
                return "map_state_session_mismatch"
            age = (now - state.stamp_ns) * 1e-9
            if age < -0.05 or age > self.config["state_max_age"]:
                return "stale_robot_state"
        return None

    def _output(self, raw):
        output = raw.copy()
        output[:, 2] += self._body.value
        for side, index in self.foot_indices.items():
            output[index, 2] = raw[index, 2] + self._feet[side].value
            output[index, 3:] = _multiply_quaternions(self._normals[side], raw[index, 3:])
        return output.astype(np.float32)

    def _sample_footprint(self, terrain, xy, radius, *, required=True):
        offsets = np.array(((0, 0), (radius, 0), (-radius, 0), (0, radius), (0, -radius)))
        samples = [terrain.sample(xy + offset, step_height_threshold=self.config["step_height_threshold"])
                   for offset in offsets]
        if required and any(sample is None for sample in samples):
            return None
        known = [sample for sample in samples if sample is not None]
        return max(known, key=lambda sample: sample[0]) if known else None

    def _normal_target(self, normal, yaw):
        xy = _rotate_xy(normal[:2], yaw)
        normal = np.r_[xy, normal[2]]
        tilt = min(math.acos(float(np.clip(normal[2], -1, 1))),
                   math.radians(self.config["max_foot_tilt_degrees"]))
        axis = np.array((-normal[1], normal[0], 0.0))
        length = float(np.linalg.norm(axis))
        return (np.r_[axis / length * math.sin(tilt / 2), math.cos(tilt / 2)]
                if length > 1e-8 else np.array((0.0, 0.0, 0.0, 1.0)))

    def _bounded_step(self, spring, target, dt, smooth_time):
        old = spring.value
        value = spring.step(target, dt, smooth_time)
        limit = self.config["max_correction_speed"] * dt
        spring.value = float(np.clip(value, old - limit, old + limit))
        if spring.value != value:
            spring.velocity = float(np.clip(spring.velocity, -self.config["max_correction_speed"],
                                             self.config["max_correction_speed"]))

    def adjust(self, targets, dt, *, new_sample=True, sample_dt=None, now_ns=None):
        raw = np.asarray(targets, dtype=np.float64)
        if raw.shape != (len(self.joint_names), 7) or not np.all(np.isfinite(raw)):
            raise ValueError(f"Expected finite IK targets of shape ({len(self.joint_names)}, 7)")
        dt = float(dt)
        sample_dt = dt if sample_dt is None else float(sample_dt)
        if not all(math.isfinite(x) and x > 0 for x in (dt, sample_dt)):
            raise ValueError("dt and sample_dt must be finite and positive")
        if np.any(np.linalg.norm(raw[:, 3:], axis=1) < 1e-8):
            raise ValueError("IK target quaternions must be nonzero")
        raw = raw.copy()
        raw[:, 3:] /= np.linalg.norm(raw[:, 3:], axis=1)[:, None]
        if not self.config["enabled"]:
            self.status = {"state": "disabled", "valid": False}
            return raw.astype(np.float32)
        dt = min(dt, self.config["max_dt"])
        if new_sample or self._previous is None:
            observed = min(raw[i, 2] for i in self.foot_indices.values())
            if self.config["source_ground_height"] is None:
                self._ground_height = observed if self._ground_height is None else min(self._ground_height, observed)
            if self._previous is not None:
                for side, index in self.foot_indices.items():
                    # Pelvis-relative speed ignores source-world translation.
                    current = raw[index, :3] - raw[self.root_index, :3]
                    previous = self._previous[index, :3] - self._previous[self.root_index, :3]
                    self._source_speeds[side] = float(np.linalg.norm(current - previous)) / sample_dt
            self._previous = raw.copy()
        now = time.monotonic_ns() if now_ns is None else int(now_ns)
        reason = self._availability(now)
        if reason:
            self.status = {"state": reason, "valid": False}
            return self._output(raw)
        terrain, heading = self._snapshot.heightmap, self._snapshot.heading
        state = self._snapshot.robot_state
        if state is None or state.stamp_ns < terrain.stamp_ns:
            state = terrain
        sampled_support = []
        fallback_support = []
        for foot in state.feet.values():
            sampled = terrain.sample(terrain.world_to_map_xy(foot.position_worldsole),
                                     step_height_threshold=self.config["step_height_threshold"])
            if sampled is not None:
                fallback_support.append(sampled[0])
                if foot.contact:
                    sampled_support.append(sampled[0])
        # Contact terrain is the datum. During flight, use the lowest known
        # terrain below the observed feet, never a zero-filled unknown cell.
        support = (float(np.mean(sampled_support)) if sampled_support else
                   min(fallback_support) if fallback_support else None)
        if support is None:
            self.status = {"state": "unknown_support", "valid": False}
            return self._output(raw)
        queries, corrections, normals, current_heights = {}, {}, {}, {}
        for side, index in self.foot_indices.items():
            offset = raw[index, :2] - raw[self.root_index, :2]
            target_world_xy = np.asarray(state.base_position_world)[:2] + _rotate_xy(offset, heading.yaw)
            xy = terrain.world_to_map_xy(target_world_xy)
            queries[side] = xy
            current = self._sample_footprint(terrain, xy, self.config["foot_probe_radius"])
            if current is None:
                self.status = {"state": "unknown_footprint", "valid": False, "foot": side}
                return self._output(raw)
            height, normal = current
            current_heights[side] = height - support
            lift = max(0.0, raw[index, 2] - float(self._ground_height))
            actual_contact = state.feet[side].contact
            moving = (lift > self.config["contact_exit_height"]
                      or (not actual_contact and math.isfinite(self._source_speeds[side])
                          and self._source_speeds[side] > self.config["contact_exit_speed"]))
            if moving and self.config["swing_probe_margin"] > 0:
                expanded = self._sample_footprint(terrain, xy,
                                                self.config["foot_probe_radius"] + self.config["swing_probe_margin"],
                                                required=False)
                if expanded is not None:
                    height = max(height, expanded[0])
            corrections[side] = height - support
            normals[side] = normal
        body_target = float(np.clip(np.mean(list(corrections.values())) * self.config["body_height_scale"],
                                    -self.config["max_body_offset"], self.config["max_body_offset"]))
        self._bounded_step(self._body, body_target, dt, self.config["body_smooth_time"])
        limited = False
        for side, index in self.foot_indices.items():
            desired = float(np.clip(corrections[side], -self.config["max_foot_offset"], self.config["max_foot_offset"]))
            limited |= not math.isclose(desired, corrections[side], abs_tol=1e-8)
            spring = self._feet[side]
            self._bounded_step(spring, desired, dt, self.config["foot_smooth_time"])
            # Preserve current source lift. For a newly encountered upward
            # surface only the remaining penetration takes priority over the
            # smoothing bound; spatial swing probes normally reduce this jump.
            lift = max(0.0, raw[index, 2] - float(self._ground_height))
            minimum = min(current_heights[side] - lift, self.config["max_foot_offset"])
            if spring.value < minimum:
                spring.value = minimum
                spring.velocity = 0.0
            if self.config["align_feet"]:
                target = self._normal_target(normals[side], terrain.base_yaw - heading.yaw)
                lift_weight = max(0.0, 1.0 - lift / max(self.config["contact_exit_height"], 1e-8))
                target = _slerp(np.array((0.0, 0.0, 0.0, 1.0)), target, lift_weight)
                smooth = self.config["normal_smooth_time"]
                amount = -math.expm1(-dt / smooth) if smooth > 0 else 1.0
                self._normals[side] = _slerp(self._normals[side], target, amount)
        self.status = {"state": "terrain_limit" if limited else "adapting", "valid": not limited,
                       "map_sequence": terrain.sequence, "reference_frame_index": heading.reference_frame_index,
                       "map_age": (now - terrain.stamp_ns) * 1e-9,
                       "support_height_world": support + terrain.base_position_world[2],
                       "queries_xy": {side: tuple(xy) for side, xy in queries.items()},
                       "foot_offsets": {side: spring.value for side, spring in self._feet.items()}}
        self._update_debug(terrain, heading, raw, support, state)
        return self._output(raw)

    def _update_debug(self, terrain, heading, raw, support, state):
        rows, columns = np.nonzero(np.isfinite(terrain.heights))
        xy = np.column_stack((columns, rows)) * terrain.resolution + terrain.origin_xy
        world_xy = _rotate_xy(xy, terrain.base_yaw) + np.asarray(terrain.base_position_world)[:2]
        xy = (_rotate_xy(world_xy - np.asarray(state.base_position_world)[:2], -heading.yaw)
              + raw[self.root_index, :2])
        z = terrain.heights[rows, columns] - support + float(self._ground_height)
        self._debug = np.column_stack((xy, z)).astype(np.float32)
