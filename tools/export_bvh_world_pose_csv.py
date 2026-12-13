#!/usr/bin/env python3
"""Export one BVH frame's world-space joint pose to a CSV file."""

from __future__ import annotations

import argparse
import csv
import os
import pathlib
import sys

import numpy as np
import warp as wp

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import soma_retargeter.assets.bvh as bvh_utils
from soma_retargeter.utils.pose_utils import compute_global_pose
from soma_retargeter.utils.space_conversion_utils import (
    FacingDirectionType,
    SpaceConverter,
)


DEFAULT_BVH = pathlib.Path(
    "zhutengjie_exported/Take 2026-06-18 04.26.31 PM_Skeleton 002.bvh"
)
DEFAULT_OUTPUT = pathlib.Path("zero_set/zhutengjie_default_pose_bone_data.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bvh", type=pathlib.Path, default=DEFAULT_BVH)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument(
        "--source-type",
        choices=("ours", "optitrack", "soma"),
        default="ours",
        help="'ours' keeps this OptiTrack BVH in meter units.",
    )
    parser.add_argument(
        "--y-up-to-z-up",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply +90 deg rotation around X, mapping +Y up to +Z up.",
    )
    parser.add_argument(
        "--include-end-sites",
        action="store_true",
        help="Also export BVH End Site rows. Disabled by default to match bone_data.csv.",
    )
    return parser.parse_args()


def export_pose_csv(
    bvh_path: pathlib.Path,
    output_path: pathlib.Path,
    frame_idx: int,
    source_type: str,
    y_up_to_z_up: bool,
    include_end_sites: bool,
) -> tuple[int, float, int]:
    if not bvh_path.exists():
        raise FileNotFoundError(f"BVH file not found: {bvh_path}")

    skeleton, animation = bvh_utils.load_bvh(str(bvh_path), source_type=source_type)
    if frame_idx < 0 or frame_idx >= animation.num_frames:
        raise ValueError(
            f"frame {frame_idx} out of range [0, {animation.num_frames}) for {bvh_path}"
        )

    root_tx = wp.transform_identity()
    if y_up_to_z_up:
        root_tx = SpaceConverter(FacingDirectionType.MUJOCO).transform(root_tx)

    local_transforms = animation.get_local_transforms(frame_idx)
    global_transforms = compute_global_pose(skeleton, local_transforms, root_tx)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["bone", "x", "y", "z", "qw", "qx", "qy", "qz"])
        exported_joints = 0
        for joint_idx, joint_name in enumerate(skeleton.joint_names):
            if not include_end_sites and joint_name.endswith("_End"):
                continue
            tx = np.asarray(global_transforms[joint_idx], dtype=np.float64)
            x, y, z = tx[:3]
            qx, qy, qz, qw = tx[3:7]
            writer.writerow([joint_name, x, y, z, qw, qx, qy, qz])
            exported_joints += 1

    return exported_joints, float(animation.sample_rate), int(animation.num_frames)


def main() -> None:
    args = parse_args()
    os.chdir(ROOT)
    wp.init()

    num_joints, fps, num_frames = export_pose_csv(
        bvh_path=args.bvh,
        output_path=args.output,
        frame_idx=args.frame,
        source_type=args.source_type,
        y_up_to_z_up=args.y_up_to_z_up,
        include_end_sites=args.include_end_sites,
    )
    print(
        f"wrote {args.output} | joints={num_joints} "
        f"frame={args.frame}/{num_frames - 1} fps={fps:g}"
    )


if __name__ == "__main__":
    main()
