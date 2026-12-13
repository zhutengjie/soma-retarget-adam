#!/usr/bin/env python3
"""
Calibrate OptiTrack -> Unitree G1 scaler config from one default-pose CSV.

The input CSV is expected to contain the OptiTrack global body transforms of a
human standing in the robot default pose:

    body_name,x,y,z,qx,qy,qz,qw

The script updates:
  - joint_scales
  - joint_offsets[*][1] quaternion offsets
  - joint_offsets[*][0] translation offsets, unless --keep-translation-offsets

By default it writes *_new.json files so the original config remains untouched.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys

import newton
import numpy as np
import warp as wp

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import soma_retargeter.utils.newton_utils as newton_utils


DEFAULT_MOCAP_CSV = ROOT / "ros2-mocap_optitrack_motion_tracking/mocap_skeletons_once.csv"
DEFAULT_MJCF = ROOT / "assets/robot/unitree_g1/g1_mocap_29dof.xml"
DEFAULT_SCALER_CONFIG = ROOT / "soma_retargeter/configs/unitree_g1/optitrack_to_g1_scaler_config.json"
DEFAULT_RETARGET_CONFIG = ROOT / "soma_retargeter/configs/unitree_g1/optitrack_to_g1_retargeter_config.json"
DEFAULT_OUTPUT_SCALER_CONFIG = ROOT / "soma_retargeter/configs/unitree_g1/optitrack_to_g1_scaler_config_new.json"
DEFAULT_OUTPUT_RETARGET_CONFIG = ROOT / "soma_retargeter/configs/unitree_g1/optitrack_to_g1_retargeter_config_new.json"

# These toe effectors are present in the scaler but not in ik_map.
EXTRA_BODY_MAP = {
    "LeftToeBase": "left_toe_link",
    "RightToeBase": "right_toe_link",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate optitrack_to_g1 scaler scale/quaternion parameters from a default-pose CSV."
    )
    parser.add_argument("--mocap-csv", type=pathlib.Path, default=DEFAULT_MOCAP_CSV)
    parser.add_argument("--mjcf", type=pathlib.Path, default=DEFAULT_MJCF)
    parser.add_argument("--scaler-config", type=pathlib.Path, default=DEFAULT_SCALER_CONFIG)
    parser.add_argument("--retarget-config", type=pathlib.Path, default=DEFAULT_RETARGET_CONFIG)
    parser.add_argument("--output-scaler-config", type=pathlib.Path, default=DEFAULT_OUTPUT_SCALER_CONFIG)
    parser.add_argument("--output-retarget-config", type=pathlib.Path, default=DEFAULT_OUTPUT_RETARGET_CONFIG)
    parser.add_argument(
        "--keep-translation-offsets",
        action="store_true",
        help="Only update joint_scales and quaternion offsets; leave joint_offsets[*][0] unchanged.",
    )
    parser.add_argument(
        "--no-retarget-output",
        action="store_true",
        help="Do not write the companion retargeter config that points at the output scaler config.",
    )
    parser.add_argument("--scale-precision", type=int, default=6)
    parser.add_argument("--offset-precision", type=int, default=12)
    return parser.parse_args()


def quat_normalize(q: np.ndarray | list[float]) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm <= 1.0e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / norm


def quat_conj(q: np.ndarray) -> np.ndarray:
    q = quat_normalize(q)
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def quat_mul(q0: np.ndarray | list[float], q1: np.ndarray | list[float]) -> np.ndarray:
    x0, y0, z0, w0 = quat_normalize(q0)
    x1, y1, z1, w1 = quat_normalize(q1)
    return quat_normalize(
        np.array(
            [
                w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
                w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
                w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
                w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
            ],
            dtype=np.float64,
        )
    )


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = quat_normalize(q)
    v = np.asarray(v, dtype=np.float64)
    q_vec = q[:3]
    uv = np.cross(q_vec, v)
    uuv = np.cross(q_vec, uv)
    return v + 2.0 * (q[3] * uv + uuv)


def quat_rotate_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return quat_rotate(quat_conj(q), v)


def quat_error_deg(q0: np.ndarray, q1: np.ndarray) -> float:
    delta = quat_mul(quat_conj(q0), q1)
    w = min(1.0, max(-1.0, abs(float(delta[3]))))
    return math.degrees(2.0 * math.acos(w))


def solve_positive_scalar(source_vector: np.ndarray, target_vector: np.ndarray, fallback: float) -> float:
    denominator = float(np.dot(source_vector, source_vector))
    if denominator <= 1.0e-12:
        return float(fallback)
    scale = float(np.dot(source_vector, target_vector) / denominator)
    if not math.isfinite(scale) or scale <= 0.0:
        return float(fallback)
    return scale


def load_json(path: pathlib.Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path: pathlib.Path, data: dict, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=indent)
        stream.write("\n")


def load_mocap_pose(path: pathlib.Path) -> dict[str, dict[str, np.ndarray]]:
    pose: dict[str, dict[str, np.ndarray]] = {}
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"body_name", "x", "y", "z", "qx", "qy", "qz", "qw"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

        for row in reader:
            name = row["body_name"]
            pose[name] = {
                "p": np.array([float(row[axis]) for axis in ("x", "y", "z")], dtype=np.float64),
                "q": quat_normalize([float(row[axis]) for axis in ("qx", "qy", "qz", "qw")]),
            }
    return pose


def load_robot_body_pose(mjcf_path: pathlib.Path) -> dict[str, dict[str, np.ndarray]]:
    builder = newton.ModelBuilder()
    builder.add_mjcf(str(mjcf_path))
    model = builder.finalize()
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)

    body_q = state.body_q.numpy()
    pose: dict[str, dict[str, np.ndarray]] = {}
    for body_idx, label in enumerate(model.body_label):
        name = newton_utils.get_name_from_label(label)
        pose[name] = {
            "p": np.asarray(body_q[body_idx][:3], dtype=np.float64),
            "q": quat_normalize(body_q[body_idx][3:7]),
        }
    return pose


def build_joint_body_map(retarget_config: dict) -> dict[str, str]:
    joint_body_map = {}
    for joint_name, entry in retarget_config["ik_map"].items():
        body_name = entry.get("r_body") or entry.get("t_body")
        if body_name:
            joint_body_map[joint_name] = body_name
    joint_body_map.update(EXTRA_BODY_MAP)
    return joint_body_map


def compute_calibrated_quaternion_offsets(
    scaler_config: dict,
    human_pose: dict[str, dict[str, np.ndarray]],
    robot_pose: dict[str, dict[str, np.ndarray]],
    joint_body_map: dict[str, str],
) -> dict[str, np.ndarray]:
    quaternion_offsets = {}
    for joint_name, current_offset in scaler_config["joint_offsets"].items():
        body_name = joint_body_map.get(joint_name)
        if joint_name in human_pose and body_name in robot_pose:
            # Runtime uses q_target = q_human * q_offset.
            quaternion_offsets[joint_name] = quat_mul(quat_conj(human_pose[joint_name]["q"]), robot_pose[body_name]["q"])
        else:
            quaternion_offsets[joint_name] = quat_normalize(current_offset[1])
    return quaternion_offsets


def compute_calibrated_scales(
    scaler_config: dict,
    human_pose: dict[str, dict[str, np.ndarray]],
    robot_pose: dict[str, dict[str, np.ndarray]],
    joint_body_map: dict[str, str],
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    root_name = scaler_config["human_root_name"]
    scales = {}
    scaled_positions = {}

    for joint_name, current_scale in scaler_config["joint_scales"].items():
        body_name = joint_body_map.get(joint_name)
        if joint_name not in human_pose or body_name not in robot_pose:
            scales[joint_name] = float(current_scale)
            continue

        if joint_name == root_name:
            scales[joint_name] = solve_positive_scalar(
                human_pose[joint_name]["p"],
                robot_pose[body_name]["p"],
                float(current_scale),
            )
            scaled_positions[joint_name] = human_pose[joint_name]["p"] * scales[joint_name]
            continue

        if joint_name in ("LeftForeArm", "LeftHand") and "LeftArm" in scaled_positions:
            anchor_name = "LeftArm"
        elif joint_name in ("RightForeArm", "RightHand") and "RightArm" in scaled_positions:
            anchor_name = "RightArm"
        else:
            anchor_name = root_name

        anchor_body = joint_body_map[anchor_name]
        scales[joint_name] = solve_positive_scalar(
            human_pose[joint_name]["p"] - human_pose[anchor_name]["p"],
            robot_pose[body_name]["p"] - robot_pose[anchor_body]["p"],
            float(current_scale),
        )
        scaled_positions[joint_name] = (
            scaled_positions[anchor_name]
            + (human_pose[joint_name]["p"] - human_pose[anchor_name]["p"]) * scales[joint_name]
        )

    return scales, scaled_positions


def compute_calibrated_translation_offsets(
    scaler_config: dict,
    scaled_positions: dict[str, np.ndarray],
    robot_pose: dict[str, dict[str, np.ndarray]],
    joint_body_map: dict[str, str],
) -> dict[str, np.ndarray]:
    root_name = scaler_config["human_root_name"]
    root_body = joint_body_map[root_name]
    root_body_q = robot_pose[root_body]["q"]

    translation_offsets = {}
    for joint_name, current_offset in scaler_config["joint_offsets"].items():
        body_name = joint_body_map.get(joint_name)
        if joint_name in scaled_positions and body_name in robot_pose:
            # Runtime uses t_target = scaled_joint_t + rotate(root_body_q, t_offset).
            translation_offsets[joint_name] = quat_rotate_inv(
                root_body_q,
                robot_pose[body_name]["p"] - scaled_positions[joint_name],
            )
        else:
            translation_offsets[joint_name] = np.asarray(current_offset[0], dtype=np.float64)
    return translation_offsets


def build_calibrated_scaler_config(
    scaler_config: dict,
    human_pose: dict[str, dict[str, np.ndarray]],
    robot_pose: dict[str, dict[str, np.ndarray]],
    joint_body_map: dict[str, str],
    keep_translation_offsets: bool,
    scale_precision: int,
    offset_precision: int,
) -> tuple[dict, list[tuple[str, float, float]]]:
    quaternion_offsets = compute_calibrated_quaternion_offsets(
        scaler_config,
        human_pose,
        robot_pose,
        joint_body_map,
    )
    scales, scaled_positions = compute_calibrated_scales(
        scaler_config,
        human_pose,
        robot_pose,
        joint_body_map,
    )

    if keep_translation_offsets:
        translation_offsets = {
            joint_name: np.asarray(offset[0], dtype=np.float64)
            for joint_name, offset in scaler_config["joint_offsets"].items()
        }
    else:
        translation_offsets = compute_calibrated_translation_offsets(
            scaler_config,
            scaled_positions,
            robot_pose,
            joint_body_map,
        )

    calibrated_config = dict(scaler_config)
    calibrated_config["joint_scales"] = {
        joint_name: round(float(scales[joint_name]), scale_precision)
        for joint_name in scaler_config["joint_scales"]
    }
    calibrated_config["joint_offsets"] = {
        joint_name: [
            [round(float(value), offset_precision) for value in translation_offsets[joint_name]],
            [round(float(value), offset_precision) for value in quaternion_offsets[joint_name]],
        ]
        for joint_name in scaler_config["joint_offsets"]
    }

    residuals = compute_residuals(
        calibrated_config,
        human_pose,
        robot_pose,
        joint_body_map,
    )
    return calibrated_config, residuals


def compute_residuals(
    scaler_config: dict,
    human_pose: dict[str, dict[str, np.ndarray]],
    robot_pose: dict[str, dict[str, np.ndarray]],
    joint_body_map: dict[str, str],
) -> list[tuple[str, float, float]]:
    root_name = scaler_config["human_root_name"]
    root_body = joint_body_map[root_name]
    root_body_q = robot_pose[root_body]["q"]
    root_pos = human_pose[root_name]["p"]
    scaled_root = root_pos * float(scaler_config["joint_scales"][root_name])
    scaled_positions = {root_name: scaled_root}
    residuals = []

    for joint_name, scale in scaler_config["joint_scales"].items():
        if joint_name == root_name:
            continue
        if joint_name not in human_pose:
            continue

        if joint_name in ("LeftForeArm", "LeftHand") and "LeftArm" in scaled_positions:
            anchor_name = "LeftArm"
        elif joint_name in ("RightForeArm", "RightHand") and "RightArm" in scaled_positions:
            anchor_name = "RightArm"
        else:
            anchor_name = root_name

        scaled_positions[joint_name] = (
            scaled_positions[anchor_name]
            + (human_pose[joint_name]["p"] - human_pose[anchor_name]["p"]) * float(scale)
        )

    for joint_name, offset in scaler_config["joint_offsets"].items():
        body_name = joint_body_map.get(joint_name)
        if joint_name not in human_pose or joint_name not in scaled_positions or body_name not in robot_pose:
            continue
        target_pos = scaled_positions[joint_name] + quat_rotate(root_body_q, np.asarray(offset[0], dtype=np.float64))
        target_rot = quat_mul(human_pose[joint_name]["q"], np.asarray(offset[1], dtype=np.float64))
        pos_error = float(np.linalg.norm(target_pos - robot_pose[body_name]["p"]))
        rot_error = quat_error_deg(target_rot, robot_pose[body_name]["q"])
        residuals.append((joint_name, pos_error, rot_error))

    return residuals


def validate_inputs(args: argparse.Namespace) -> None:
    for path in (args.mocap_csv, args.mjcf, args.scaler_config, args.retarget_config):
        if not path.exists():
            raise FileNotFoundError(path)


def print_report(
    output_scaler_config: pathlib.Path,
    output_retarget_config: pathlib.Path | None,
    scaler_config: dict,
    residuals: list[tuple[str, float, float]],
) -> None:
    print(f"[INFO]: Wrote scaler config: {output_scaler_config}")
    if output_retarget_config is not None:
        print(f"[INFO]: Wrote retargeter config: {output_retarget_config}")

    print("[INFO]: Calibrated joint_scales:")
    for joint_name, scale in scaler_config["joint_scales"].items():
        print(f"[INFO]:   {joint_name:<14} {float(scale):.6f}")

    if residuals:
        pos_errors = np.array([item[1] for item in residuals], dtype=np.float64)
        rot_errors = np.array([item[2] for item in residuals], dtype=np.float64)
        print(
            "[INFO]: Default-pose residuals: "
            f"pos_mean={float(np.mean(pos_errors)):.9f}m, "
            f"pos_max={float(np.max(pos_errors)):.9f}m, "
            f"rot_max={float(np.max(rot_errors)):.9f}deg"
        )


def main() -> None:
    args = parse_args()
    validate_inputs(args)
    wp.init()

    scaler_config = load_json(args.scaler_config)
    retarget_config = load_json(args.retarget_config)
    human_pose = load_mocap_pose(args.mocap_csv)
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
        rel_scaler_path = args.output_scaler_config
        try:
            rel_scaler_path = args.output_scaler_config.relative_to(ROOT / "soma_retargeter/configs")
        except ValueError:
            pass
        calibrated_retarget_config["human_robot_scaler_config"] = str(rel_scaler_path)
        write_json(args.output_retarget_config, calibrated_retarget_config, indent=2)
        output_retarget_config = args.output_retarget_config

    print_report(
        output_scaler_config=args.output_scaler_config,
        output_retarget_config=output_retarget_config,
        scaler_config=calibrated_scaler_config,
        residuals=residuals,
    )


if __name__ == "__main__":
    main()
