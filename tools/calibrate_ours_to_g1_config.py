#!/usr/bin/env python3
"""Calibrate ours -> Unitree G1 configs from one default-pose CSV.

The input must contain one world-space pose per joint.  The native ``ours``
CSV layout produced by ``tools/export_bvh_world_pose_csv.py`` is:

    bone,x,y,z,qw,qx,qy,qz

For convenience, ``body_name`` may be used instead of ``bone``.  Quaternion
values are always read by column name and converted to the runtime ``xyzw``
order internally.

The script calibrates ``joint_scales`` and both translation/quaternion parts
of ``joint_offsets``.  It writes a scaler config and a companion retargeter
config that points to that scaler.  Defaults use ``*_new.json`` paths so the
checked-in ``ours_to_g1`` configs are not overwritten.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys

import numpy as np
import warp as wp


ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.calibrate_optitrack_to_g1_config import (  # noqa: E402
    build_calibrated_scaler_config,
    build_joint_body_map,
    load_json,
    load_robot_body_pose,
    print_report,
    quat_normalize,
    write_json,
)


DEFAULT_MJCF = ROOT / "assets/robot/unitree_g1/g1_mocap_29dof.xml"
DEFAULT_SCALER_CONFIG = (
    ROOT / "soma_retargeter/configs/unitree_g1/ours_to_g1_scaler_config.json"
)
DEFAULT_RETARGET_CONFIG = (
    ROOT / "soma_retargeter/configs/unitree_g1/ours_to_g1_retargeter_config.json"
)
DEFAULT_OUTPUT_SCALER_CONFIG = (
    ROOT / "soma_retargeter/configs/unitree_g1/ours_to_g1_scaler_config_new.json"
)
DEFAULT_OUTPUT_RETARGET_CONFIG = (
    ROOT / "soma_retargeter/configs/unitree_g1/ours_to_g1_retargeter_config_new.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate ours_to_g1 scaler and retargeter configs from a "
            "single-frame world-pose CSV."
        )
    )
    parser.add_argument(
        "--mocap-csv",
        type=pathlib.Path,
        required=True,
        help="Single-frame ours world-pose CSV to calibrate from.",
    )
    parser.add_argument("--mjcf", type=pathlib.Path, default=DEFAULT_MJCF)
    parser.add_argument(
        "--scaler-config", type=pathlib.Path, default=DEFAULT_SCALER_CONFIG
    )
    parser.add_argument(
        "--retarget-config", type=pathlib.Path, default=DEFAULT_RETARGET_CONFIG
    )
    parser.add_argument(
        "--output-scaler-config",
        type=pathlib.Path,
        default=DEFAULT_OUTPUT_SCALER_CONFIG,
    )
    parser.add_argument(
        "--output-retarget-config",
        type=pathlib.Path,
        default=DEFAULT_OUTPUT_RETARGET_CONFIG,
    )
    parser.add_argument(
        "--keep-translation-offsets",
        action="store_true",
        help=(
            "Only update joint_scales and quaternion offsets; leave "
            "joint_offsets[*][0] unchanged."
        ),
    )
    parser.add_argument(
        "--no-retarget-output",
        action="store_true",
        help="Write only the scaler config.",
    )
    parser.add_argument("--scale-precision", type=int, default=6)
    parser.add_argument("--offset-precision", type=int, default=12)
    return parser.parse_args()


def load_ours_pose(path: pathlib.Path) -> dict[str, dict[str, np.ndarray]]:
    """Load one world-space joint pose from an ours-style CSV."""

    pose: dict[str, dict[str, np.ndarray]] = {}
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        name_column = "bone" if "bone" in fields else "body_name" if "body_name" in fields else None
        if name_column is None:
            raise ValueError(f"{path} must contain a 'bone' or 'body_name' column")

        required = {"x", "y", "z", "qx", "qy", "qz", "qw"}
        missing = required.difference(fields)
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

        for row_number, row in enumerate(reader, start=2):
            joint_name = row[name_column].strip()
            if not joint_name:
                raise ValueError(f"{path}:{row_number} has an empty joint name")
            if joint_name in pose:
                raise ValueError(
                    f"{path} contains more than one row for {joint_name!r}; "
                    "provide a single-frame CSV"
                )

            pose[joint_name] = {
                "p": np.array(
                    [float(row[axis]) for axis in ("x", "y", "z")],
                    dtype=np.float64,
                ),
                "q": quat_normalize(
                    [float(row[axis]) for axis in ("qx", "qy", "qz", "qw")]
                ),
            }

    if not pose:
        raise ValueError(f"{path} does not contain any pose rows")
    return pose


def validate_inputs(args: argparse.Namespace) -> None:
    for path in (
        args.mocap_csv,
        args.mjcf,
        args.scaler_config,
        args.retarget_config,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)


def scaler_reference_path(output_scaler_config: pathlib.Path) -> str:
    """Return the config-relative scaler path expected by the runtime."""

    config_root = (ROOT / "soma_retargeter/configs").resolve()
    resolved_output = output_scaler_config.resolve()
    try:
        return str(resolved_output.relative_to(config_root))
    except ValueError:
        return str(resolved_output)


def main() -> None:
    args = parse_args()
    validate_inputs(args)
    wp.init()

    scaler_config = load_json(args.scaler_config)
    retarget_config = load_json(args.retarget_config)
    human_pose = load_ours_pose(args.mocap_csv)
    robot_pose = load_robot_body_pose(args.mjcf)
    joint_body_map = build_joint_body_map(retarget_config)

    calibrated_scaler_config, residuals = build_calibrated_scaler_config(
        scaler_config=scaler_config,
        human_pose=human_pose,
        robot_pose=robot_pose,
        joint_body_map=joint_body_map,
        keep_translation_offsets=args.keep_translation_offsets,
        scale_precision=args.scale_precision,
        offset_precision=args.offset_precision,
    )
    write_json(args.output_scaler_config, calibrated_scaler_config, indent=2)

    output_retarget_config = None
    if not args.no_retarget_output:
        calibrated_retarget_config = dict(retarget_config)
        calibrated_retarget_config["human_robot_scaler_config"] = (
            scaler_reference_path(args.output_scaler_config)
        )
        write_json(args.output_retarget_config, calibrated_retarget_config, indent=2)
        output_retarget_config = args.output_retarget_config

    print(f"[INFO]: Loaded ours pose: {args.mocap_csv} ({len(human_pose)} joints)")
    print_report(
        output_scaler_config=args.output_scaler_config,
        output_retarget_config=output_retarget_config,
        scaler_config=calibrated_scaler_config,
        residuals=residuals,
    )


if __name__ == "__main__":
    main()
