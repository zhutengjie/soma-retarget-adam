#!/usr/bin/env python3
"""Listen to /mocap_skeletons and print one skeleton's bone poses at 50 Hz."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional, Tuple

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile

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
        "  source /opt/ros/<distro>/setup.bash\n"
        "  source install/setup.bash",
        file=sys.stderr,
    )
    raise SystemExit(1) from exc


class MocapSkeletonsListener(Node):
    """Subscribe to /mocap_skeletons and print the latest parsed skeleton at a fixed rate."""

    def __init__(
        self,
        topic: str,
        hz: float,
        skeleton_id: Optional[int],
        all_skeletons: bool,
        include_fingers: bool,
    ) -> None:
        super().__init__("mocap_skeletons_listener")
        self._skeleton_id = skeleton_id
        self._all_skeletons = all_skeletons
        self._include_fingers = include_fingers
        self._latest_message: Optional[SkeletonArray] = None
        self._waiting_log_counter = 0
        self._empty_frame_log_counter = 0

        qos = QoSProfile(depth=10)
        self._subscription = self.create_subscription(
            SkeletonArray,
            topic,
            self._skeleton_callback,
            qos,
        )
        self._timer = self.create_timer(1.0 / hz, self._print_latest_frame)

        if all_skeletons:
            filter_text = "all skeletons"
        elif skeleton_id is None:
            filter_text = "first skeleton"
        else:
            filter_text = f"skeleton_id={skeleton_id}"
        finger_text = "including fingers" if include_fingers else "excluding fingers"
        self.get_logger().info(
            f"Listening on {topic} at {hz:.1f} Hz, filter: {filter_text}, {finger_text}"
        )

    def _skeleton_callback(self, msg: SkeletonArray) -> None:
        self._latest_message = msg

    def _print_latest_frame(self) -> None:
        if self._latest_message is None:
            self._waiting_log_counter += 1
            if self._waiting_log_counter >= 50:
                print("Waiting for /mocap_skeletons ...", flush=True)
                self._waiting_log_counter = 0
            return

        body_names, body_pos, body_xyzw = self._parse_message(self._latest_message)

        if not body_names:
            self._empty_frame_log_counter += 1
            if self._empty_frame_log_counter >= 50:
                print(self._describe_empty_frame(self._latest_message), flush=True)
                self._empty_frame_log_counter = 0
            return

        self._empty_frame_log_counter = 0
        print(f"body_names = {body_names}")
        print(f"body_pos   = {body_pos}")
        print(f"body_xyzw  = {body_xyzw}")
        print("-" * 80, flush=True)

    def _parse_message(self, msg: SkeletonArray) -> Tuple[List[str], List[List[float]], List[List[float]]]:
        body_names: List[str] = []
        body_pos: List[List[float]] = []
        body_xyzw: List[List[float]] = []

        skeletons = list(msg.skeletons)
        if self._skeleton_id is not None:
            skeletons = [skeleton for skeleton in skeletons if skeleton.skeleton_id == self._skeleton_id]
        elif not self._all_skeletons and skeletons:
            skeletons = [skeletons[0]]

        show_skeleton_prefix = self._all_skeletons and len(skeletons) > 1

        for skeleton in skeletons:
            for index, bone in enumerate(skeleton.bones):
                bone_name = (
                    skeleton.bone_names[index]
                    if index < len(skeleton.bone_names)
                    else f"bone_{index}"
                )
                if not self._include_fingers and self._is_finger_bone(bone_name):
                    continue

                display_name = self._strip_skeleton_prefix(bone_name)
                if show_skeleton_prefix:
                    display_name = f"{skeleton.skeleton_name}/{display_name}"

                position = bone.pose_stamped.pose.position
                orientation = bone.pose_stamped.pose.orientation

                body_names.append(display_name)
                body_pos.append([position.x, position.y, position.z])
                body_xyzw.append([orientation.x, orientation.y, orientation.z, orientation.w])

        return body_names, body_pos, body_xyzw

    @staticmethod
    def _is_finger_bone(bone_name: str) -> bool:
        return any(keyword in bone_name for keyword in FINGER_BONE_KEYWORDS)

    @staticmethod
    def _strip_skeleton_prefix(bone_name: str) -> str:
        return bone_name.split("_")[-1]

    def _describe_empty_frame(self, msg: SkeletonArray) -> str:
        lines = [
            "Received /mocap_skeletons, but no bone poses were available.",
            f"msg.num_skeletons = {msg.num_skeletons}",
            f"len(msg.skeletons) = {len(msg.skeletons)}",
        ]
        for index, skeleton in enumerate(msg.skeletons):
            lines.append(
                "skeleton[{idx}]: id={sid}, name={name}, num_bones={num_bones}, "
                "len(bones)={bones}, len(bone_names)={names}, valid={valid}".format(
                    idx=index,
                    sid=skeleton.skeleton_id,
                    name=skeleton.skeleton_name,
                    num_bones=skeleton.num_bones,
                    bones=len(skeleton.bones),
                    names=len(skeleton.bone_names),
                    valid=skeleton.valid,
                )
            )
        return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Subscribe to /mocap_skeletons and print one skeleton's body names, positions, and quaternions.",
    )
    parser.add_argument(
        "--topic",
        default="/mocap_skeletons",
        help="ROS2 topic name to subscribe to.",
    )
    parser.add_argument(
        "--hz",
        type=float,
        default=50.0,
        help="Print frequency in Hz. Default: 50.",
    )
    parser.add_argument(
        "--skeleton-id",
        type=int,
        default=None,
        help="Only print one skeleton_id. Default: print the first skeleton.",
    )
    parser.add_argument(
        "--all-skeletons",
        action="store_true",
        help="Print every skeleton. Default: print the first skeleton only.",
    )
    parser.add_argument(
        "--include-fingers",
        action="store_true",
        help="Keep finger joints. Default: remove Thumb/Index/Middle/Ring/Pinky bones.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rclpy.init()
    node = MocapSkeletonsListener(
        topic=args.topic,
        hz=args.hz,
        skeleton_id=args.skeleton_id,
        all_skeletons=args.all_skeletons,
        include_fingers=args.include_fingers,
    )

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
