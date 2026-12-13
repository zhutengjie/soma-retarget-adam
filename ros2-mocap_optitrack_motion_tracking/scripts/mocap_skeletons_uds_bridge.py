#!/usr/bin/env python3
"""Bridge /mocap_skeletons to Unix domain socket clients as JSON lines."""

from __future__ import annotations

import argparse
import json
import selectors
import socket
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

FINGER_BONE_KEYWORDS = (
    "HandThumb",
    "HandIndex",
    "HandMiddle",
    "HandRing",
    "HandPinky",
)
try:
    from mocap_optitrack_interfaces.msg import SkeletonArray
except ImportError as exc:  # pragma: no cover - runtime environment dependent
    print(
        "Failed to import mocap_optitrack_interfaces.msg.SkeletonArray.\n"
        "Please build the workspace and source the ROS2 environment first, for example:\n"
        "  cd ros2-mocap_optitrack_motion_tracking\n"
        "  source /opt/ros/<distro>/setup.zsh\n"
        "  source install/setup.zsh",
        file=sys.stderr,
    )
    raise SystemExit(1) from exc


class UnixJsonLineServer:
    """Small non-blocking Unix socket server for fan-out JSON-line frames."""

    def __init__(self, socket_path: Path) -> None:
        self.socket_path = socket_path
        self._selector = selectors.DefaultSelector()
        self._clients: List[socket.socket] = []
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server.setblocking(False)

        if socket_path.exists():
            socket_path.unlink()
        socket_path.parent.mkdir(parents=True, exist_ok=True)

        self._server.bind(str(socket_path))
        self._server.listen()
        self._selector.register(self._server, selectors.EVENT_READ)

    def accept_pending(self) -> None:
        for key, _ in self._selector.select(timeout=0):
            if key.fileobj is not self._server:
                continue
            while True:
                try:
                    client, _ = self._server.accept()
                except BlockingIOError:
                    break
                client.setblocking(False)
                self._clients.append(client)

    def send_json(self, payload: Dict[str, Any]) -> None:
        self.accept_pending()
        if not self._clients:
            return

        data = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        alive_clients: List[socket.socket] = []
        for client in self._clients:
            try:
                client.sendall(data)
                alive_clients.append(client)
            except (BrokenPipeError, ConnectionResetError, BlockingIOError, OSError):
                client.close()
        self._clients = alive_clients

    def close(self) -> None:
        for client in self._clients:
            client.close()
        self._clients.clear()
        self._selector.close()
        self._server.close()
        if self.socket_path.exists():
            self.socket_path.unlink()


class MocapSkeletonsUdsBridge(Node):
    """Subscribe to /mocap_skeletons and publish the latest parsed frame over UDS."""

    def __init__(
        self,
        topic: str,
        socket_path: Path,
        hz: float,
        skeleton_id: Optional[int],
        include_fingers: bool,
    ) -> None:
        super().__init__("mocap_skeletons_uds_bridge")
        self._skeleton_id = skeleton_id
        self._include_fingers = include_fingers
        self._server = UnixJsonLineServer(socket_path)
        self._latest_payload: Optional[Dict[str, Any]] = None

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self._subscription = self.create_subscription(
            SkeletonArray,
            topic,
            self._skeleton_callback,
            qos,
        )
        self._timer = self.create_timer(1.0 / hz, self._send_latest_payload)

        filter_text = "first skeleton" if skeleton_id is None else f"skeleton_id={skeleton_id}"
        finger_text = "including fingers" if include_fingers else "excluding fingers"
        self.get_logger().info(
            f"Bridging {topic} to {socket_path} at {hz:.1f} Hz, {filter_text}, {finger_text}"
        )

    def _skeleton_callback(self, msg: SkeletonArray) -> None:
        body_names, body_pos, body_xyzw = self._parse_message(msg)
        if not body_names:
            return

        self._latest_payload = {
            "stamp": {
                "sec": msg.header.stamp.sec,
                "nanosec": msg.header.stamp.nanosec,
            },
            "body_names": body_names,
            "body_pos": body_pos,
            "body_xyzw": body_xyzw,
        }

    def _send_latest_payload(self) -> None:
        self._server.accept_pending()
        if self._latest_payload is not None:
            self._server.send_json(self._latest_payload)

    def _parse_message(self, msg: SkeletonArray) -> Tuple[List[str], List[List[float]], List[List[float]]]:
        body_names: List[str] = []
        body_pos: List[List[float]] = []
        body_xyzw: List[List[float]] = []

        skeletons = list(msg.skeletons)
        if self._skeleton_id is not None:
            skeletons = [skeleton for skeleton in skeletons if skeleton.skeleton_id == self._skeleton_id]
        elif skeletons:
            skeletons = [skeletons[0]]

        for skeleton in skeletons:
            for index, bone in enumerate(skeleton.bones):
                bone_name = (
                    skeleton.bone_names[index]
                    if index < len(skeleton.bone_names)
                    else f"bone_{index}"
                )
                if not self._include_fingers and is_finger_bone(bone_name):
                    continue

                position = bone.pose_stamped.pose.position
                orientation = bone.pose_stamped.pose.orientation

                body_names.append(strip_skeleton_prefix(bone_name))
                body_pos.append([position.x, position.y, position.z])
                body_xyzw.append([orientation.x, orientation.y, orientation.z, orientation.w])

        return body_names, body_pos, body_xyzw

    def close(self) -> None:
        self._server.close()


def is_finger_bone(bone_name: str) -> bool:
    return any(keyword in bone_name for keyword in FINGER_BONE_KEYWORDS)


def strip_skeleton_prefix(bone_name: str) -> str:
    return bone_name.split("_")[-1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bridge /mocap_skeletons to Unix domain socket clients as JSON lines.",
    )
    parser.add_argument(
        "--topic",
        default="/mocap_skeletons",
        help="ROS2 topic name to subscribe to.",
    )
    parser.add_argument(
        "--socket",
        default="/tmp/mocap_skeletons.sock",
        help="Unix domain socket path.",
    )
    parser.add_argument(
        "--hz",
        type=float,
        default=50.0,
        help="Socket publish frequency in Hz. Default: 50.",
    )
    parser.add_argument(
        "--skeleton-id",
        type=int,
        default=None,
        help="Only bridge one skeleton_id. Default: bridge the first skeleton.",
    )
    parser.add_argument(
        "--include-fingers",
        action="store_true",
        help="Keep finger joints. Default: remove Thumb/Index/Middle/Ring/Pinky bones.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    socket_path = Path(args.socket).expanduser()

    rclpy.init()
    node = MocapSkeletonsUdsBridge(
        topic=args.topic,
        socket_path=socket_path,
        hz=args.hz,
        skeleton_id=args.skeleton_id,
        include_fingers=args.include_fingers,
    )

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
