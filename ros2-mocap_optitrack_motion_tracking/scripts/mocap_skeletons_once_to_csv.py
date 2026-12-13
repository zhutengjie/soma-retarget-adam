#!/usr/bin/env python3
"""Save one /mocap_skeletons frame to a CSV file in the current directory."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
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
        "  source /opt/ros/<distro>/setup.zsh\n"
        "  source install/setup.zsh",
        file=sys.stderr,
    )
    raise SystemExit(1) from exc


class MocapSkeletonOnceToCsv(Node):
    """Subscribe once, write the first non-empty parsed skeleton frame, then exit."""

    def __init__(
        self,
        topic: str,
        output_path: Path,
        skeleton_id: Optional[int],
        include_fingers: bool,
        timeout_sec: float,
    ) -> None:
        super().__init__("mocap_skeletons_once_to_csv")
        self._output_path = output_path
        self._skeleton_id = skeleton_id
        self._include_fingers = include_fingers
        self._done = False

        qos = QoSProfile(depth=10)
        self._subscription = self.create_subscription(
            SkeletonArray,
            topic,
            self._skeleton_callback,
            qos,
        )
        self._timeout_timer = self.create_timer(timeout_sec, self._timeout_callback)

        filter_text = "first skeleton" if skeleton_id is None else f"skeleton_id={skeleton_id}"
        finger_text = "including fingers" if include_fingers else "excluding fingers"
        self.get_logger().info(
            f"Waiting for one message on {topic}, filter: {filter_text}, {finger_text}"
        )

    def _skeleton_callback(self, msg: SkeletonArray) -> None:
        if self._done:
            return

        rows = self._parse_message(msg)
        if not rows:
            self.get_logger().warn(self._describe_empty_frame(msg))
            return

        self._write_csv(rows)
        self._done = True
        self.get_logger().info(f"Saved {len(rows)} bodies to {self._output_path}")

    def _timeout_callback(self) -> None:
        if self._done:
            return
        self.get_logger().error("Timed out before receiving a non-empty /mocap_skeletons frame.")
        self._done = True

    @property
    def done(self) -> bool:
        return self._done

    def _parse_message(self, msg: SkeletonArray) -> List[Tuple[str, float, float, float, float, float, float, float]]:
        rows: List[Tuple[str, float, float, float, float, float, float, float]] = []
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
                rows.append(
                    (
                        strip_skeleton_prefix(bone_name),
                        position.x,
                        position.y,
                        position.z,
                        orientation.x,
                        orientation.y,
                        orientation.z,
                        orientation.w,
                    )
                )

        return rows

    def _write_csv(
        self,
        rows: List[Tuple[str, float, float, float, float, float, float, float]],
    ) -> None:
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        with self._output_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(("body_name", "x", "y", "z", "qx", "qy", "qz", "qw"))
            writer.writerows(rows)

    def _describe_empty_frame(self, msg: SkeletonArray) -> str:
        lines = [
            "Received /mocap_skeletons, but no usable bone poses were available.",
            f"msg.num_skeletons={msg.num_skeletons}",
            f"len(msg.skeletons)={len(msg.skeletons)}",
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
        return "; ".join(lines)


def is_finger_bone(bone_name: str) -> bool:
    return any(keyword in bone_name for keyword in FINGER_BONE_KEYWORDS)


def strip_skeleton_prefix(bone_name: str) -> str:
    return bone_name.split("_")[-1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Save one /mocap_skeletons frame as CSV in the current directory.",
    )
    parser.add_argument(
        "--topic",
        default="/mocap_skeletons",
        help="ROS2 topic name to subscribe to.",
    )
    parser.add_argument(
        "--output",
        default="mocap_skeletons_once.csv",
        help="Output CSV path. Relative paths are written under the current terminal directory.",
    )
    parser.add_argument(
        "--skeleton-id",
        type=int,
        default=None,
        help="Only save one skeleton_id. Default: save the first skeleton.",
    )
    parser.add_argument(
        "--include-fingers",
        action="store_true",
        help="Keep finger joints. Default: remove Thumb/Index/Middle/Ring/Pinky bones.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="Seconds to wait for a non-empty frame before exiting. Default: 10.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output).expanduser()
    if not output_path.is_absolute():
        output_path = Path.cwd() / output_path

    rclpy.init()
    node = MocapSkeletonOnceToCsv(
        topic=args.topic,
        output_path=output_path,
        skeleton_id=args.skeleton_id,
        include_fingers=args.include_fingers,
        timeout_sec=args.timeout,
    )

    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()
        node.destroy_node()


if __name__ == "__main__":
    main()
