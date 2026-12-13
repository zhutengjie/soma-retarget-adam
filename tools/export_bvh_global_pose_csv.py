#!/usr/bin/env python3
"""Export every BVH joint's world-space pose for all frames to CSV."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import pathlib

from scipy.spatial.transform import Rotation

ROOT = pathlib.Path(__file__).resolve().parent.parent
PARSER_PATH = ROOT / "soma_retargeter" / "assets" / "bvh_parser.py"
SPEC = importlib.util.spec_from_file_location("bvh_parser", PARSER_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Cannot load BVH parser from {PARSER_PATH}")
BVH_PARSER_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BVH_PARSER_MODULE)
BVHParser = BVH_PARSER_MODULE.BVHParser


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bvh", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument(
        "--include-end-sites",
        action="store_true",
        help="Include leaf End Site points in addition to named joints.",
    )
    parser.add_argument(
        "--exclude-finger-joints",
        action="store_true",
        help="Exclude finger joints while retaining the LeftHand/RightHand joints.",
    )
    args = parser.parse_args()

    bvh = BVHParser(bvh_file_path=str(args.bvh))
    bvh.parse()

    # In this project's BVH dialect, a position channel supplies the complete
    # local translation on that axis (the OFFSET is its reference/default value).
    # BVHParser normally adds the two, so clear the replaced OFFSET components.
    axis_index = {"X": 0, "Y": 1, "Z": 2}
    for joint in bvh.joints:
        for channel in joint.channels:
            if channel.upper().endswith("POSITION"):
                joint.offset[axis_index[channel[0].upper()]] = 0.0

    positions, rotation_matrices = bvh.all_frame_poses()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(
            [
                "frame",
                "time_seconds",
                "joint_name",
                "global_x",
                "global_y",
                "global_z",
                "global_rot_z_deg",
                "global_rot_x_deg",
                "global_rot_y_deg",
                "global_qx",
                "global_qy",
                "global_qz",
                "global_qw",
            ]
        )

        row_count = 0
        for frame in range(bvh.nframes):
            for joint_index, joint in enumerate(bvh.joints):
                if joint.is_end_site and not args.include_end_sites:
                    continue
                if args.exclude_finger_joints and any(
                    finger in joint.name
                    for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky")
                ):
                    continue
                x, y, z = positions[frame, joint_index]
                rotation = Rotation.from_matrix(rotation_matrices[frame, joint_index])
                rz, rx, ry = rotation.as_euler("ZXY", degrees=True)
                qx, qy, qz, qw = rotation.as_quat()
                writer.writerow(
                    [
                        frame,
                        frame * bvh.frame_time,
                        joint.name,
                        x,
                        y,
                        z,
                        rz,
                        rx,
                        ry,
                        qx,
                        qy,
                        qz,
                        qw,
                    ]
                )
                row_count += 1

    print(
        f"Wrote {args.output}: {row_count} rows, "
        f"{bvh.nframes} frame(s), {bvh.fps:g} fps"
    )


if __name__ == "__main__":
    main()
