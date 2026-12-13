#!/usr/bin/env python3
"""
Calibrate a default-pose mocap CSV into a HumanToRobotScaler config.

The CSV may use either:
  - body_name,x,y,z,qx,qy,qz,qw
  - bone,x,y,z,qw,qx,qy,qz

The calibration mirrors HumanToRobotScaler.wp_compute_scaled_effectors():
  - runtime ratio: robot model_height / human_height_assumption
  - position: scaled_joint_t + rotate(root_body_q, t_offset)
  - rotation: q_human * q_offset
  - scale anchors follow joint_scale_modes / joint_arm_roles

A positive --human-height-extra-m adds to the measured Hips->foot height
before computing the runtime ratio. This is useful when the human foot/ankle
marker sits higher above the floor than the robot ankle target: the default
pose is still matched by recalculated translation offsets, but Hips motion is
scaled down.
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

from tools.calibrate_optitrack_to_g1_config import (  # noqa: E402
    quat_conj,
    quat_error_deg,
    quat_mul,
    quat_normalize,
    quat_rotate,
    quat_rotate_inv,
)
import soma_retargeter.utils.newton_utils as newton_utils  # noqa: E402


DEFAULT_MOCAP_CSV = ROOT / "zero_set/zhutengjie_default_pose_bone_data.csv"
DEFAULT_MJCF = ROOT / "assets/robot/adam_pro/adam_pro.xml"
DEFAULT_SCALER_CONFIG = ROOT / "soma_retargeter/configs/adam_pro/ours_to_adam_scaler_config.json"
DEFAULT_RETARGET_CONFIG = ROOT / "soma_retargeter/configs/adam_pro/ours_to_adam_retargeter_config.json"
DEFAULT_OUTPUT_SCALER_CONFIG = DEFAULT_SCALER_CONFIG
DEFAULT_OUTPUT_RETARGET_CONFIG = DEFAULT_RETARGET_CONFIG

# These effectors can be present in the scaler but absent from ik_map.
EXTRA_BODY_CANDIDATES = {
    "LeftToeBase": ("toeLeft",),
    "RightToeBase": ("toeRight",),
}

DEFAULT_JOINT_SCALE_MODES = {
    "LeftForeArm": "LeftArm",
    "LeftHand": "LeftArm",
    "RightForeArm": "RightArm",
    "RightHand": "RightArm",
}

DEFAULT_JOINT_ARM_ROLES = {
    "LeftArm": 1,
    "RightArm": 2,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate scaler scale/quaternion/translation parameters from a default-pose CSV.",
    )
    parser.add_argument("--mocap-csv", type=pathlib.Path, default=DEFAULT_MOCAP_CSV)
    parser.add_argument("--mjcf", type=pathlib.Path, default=DEFAULT_MJCF)
    parser.add_argument("--scaler-config", type=pathlib.Path, default=DEFAULT_SCALER_CONFIG)
    parser.add_argument("--retarget-config", type=pathlib.Path, default=DEFAULT_RETARGET_CONFIG)
    parser.add_argument("--output-scaler-config", type=pathlib.Path, default=DEFAULT_OUTPUT_SCALER_CONFIG)
    parser.add_argument("--output-retarget-config", type=pathlib.Path, default=DEFAULT_OUTPUT_RETARGET_CONFIG)
    parser.add_argument("--human-root", default="Hips")
    parser.add_argument("--human-feet", nargs=2, default=("LeftFoot", "RightFoot"))
    parser.add_argument("--robot-root-body", default="pelvis")
    parser.add_argument("--robot-ankle-bodies", nargs=2, default=("anklePitchLeft", "anklePitchRight"))
    parser.add_argument(
        "--human-height-extra-m",
        type=float,
        default=0.035,
        help=(
            "Meters added to the measured human Hips->feet height before "
            "computing the runtime ratio. Positive values lower Hips scaling."
        ),
    )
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


def load_json(path: pathlib.Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path: pathlib.Path, data: dict, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=indent)
        stream.write("\n")


def _fieldnames(reader: csv.DictReader) -> set[str]:
    return set(reader.fieldnames or [])


def load_default_pose_csv(path: pathlib.Path) -> dict[str, dict[str, np.ndarray]]:
    pose: dict[str, dict[str, np.ndarray]] = {}
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = _fieldnames(reader)
        name_column = "body_name" if "body_name" in fields else "bone" if "bone" in fields else None
        if name_column is None:
            raise ValueError(f"{path} must contain either a 'body_name' or 'bone' column")

        required_xyz = {"x", "y", "z"}
        if not required_xyz.issubset(fields):
            raise ValueError(f"{path} is missing required position columns: {sorted(required_xyz - fields)}")

        has_xyzw = {"qx", "qy", "qz", "qw"}.issubset(fields)
        has_wxyz = {"qw", "qx", "qy", "qz"}.issubset(fields)
        if not has_xyzw and not has_wxyz:
            raise ValueError(f"{path} must contain quaternion columns qx/qy/qz/qw")

        for row in reader:
            name = row[name_column]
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


def build_joint_body_map(retarget_config: dict, robot_pose: dict[str, dict[str, np.ndarray]] | None = None) -> dict[str, str]:
    joint_body_map = {}
    for joint_name, entry in retarget_config["ik_map"].items():
        body_name = entry.get("r_body") or entry.get("t_body")
        if body_name:
            joint_body_map[joint_name] = body_name

    available_bodies = set(robot_pose or {})
    for joint_name, candidates in EXTRA_BODY_CANDIDATES.items():
        if joint_name in joint_body_map:
            continue
        body_name = next((name for name in candidates if name in available_bodies), candidates[0])
        joint_body_map[joint_name] = body_name

    return joint_body_map


def mean_root_leaf_distance(
    pose: dict[str, dict[str, np.ndarray]],
    root_name: str,
    leaf_names: tuple[str, str] | list[str],
    label: str,
) -> float:
    if root_name not in pose:
        raise KeyError(f"missing {label} root: {root_name}")
    missing = [name for name in leaf_names if name not in pose]
    if missing:
        raise KeyError(f"missing {label} leaves: {missing}")

    root_p = pose[root_name]["p"]
    distances = [float(np.linalg.norm(root_p - pose[name]["p"])) for name in leaf_names]
    if any(distance <= 0.0 or not math.isfinite(distance) for distance in distances):
        raise ValueError(f"invalid {label} root-leaf distances: {distances}")
    return float(np.mean(distances))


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


def _default_scale_mode(joint_name: str) -> int:
    anchor_name = DEFAULT_JOINT_SCALE_MODES.get(joint_name)
    if anchor_name == "LeftArm":
        return 1
    if anchor_name == "RightArm":
        return 2
    return 0


def _scale_mode_for_joint(scaler_config: dict, joint_name: str) -> int:
    return int(scaler_config.get("joint_scale_modes", {}).get(joint_name, _default_scale_mode(joint_name)))


def _arm_role_for_joint(scaler_config: dict, joint_name: str) -> int:
    return int(scaler_config.get("joint_arm_roles", {}).get(joint_name, DEFAULT_JOINT_ARM_ROLES.get(joint_name, 0)))


def _runtime_joint_order(
    scaler_config: dict,
    human_pose: dict[str, dict[str, np.ndarray]],
) -> list[str]:
    joint_scales = scaler_config["joint_scales"]
    root_name = scaler_config["human_root_name"]

    # HumanToRobotScaler filters the source skeleton order. The CSV rows follow
    # that same hierarchy for this default-pose export, so preserve CSV order.
    ordered = [joint_name for joint_name in human_pose if joint_name in joint_scales]
    ordered.extend(joint_name for joint_name in joint_scales if joint_name not in ordered)

    if root_name in ordered:
        ordered.insert(0, ordered.pop(ordered.index(root_name)))
    return ordered


def _anchor_name_for_mode(
    scale_mode: int,
    root_name: str,
    left_arm_anchor: str,
    right_arm_anchor: str,
) -> str:
    if scale_mode == 1:
        return left_arm_anchor
    if scale_mode == 2:
        return right_arm_anchor
    return root_name


def _positive_distance_ratio(source_vector: np.ndarray, target_vector: np.ndarray, fallback: float) -> float:
    source_distance = float(np.linalg.norm(source_vector))
    target_distance = float(np.linalg.norm(target_vector))
    if source_distance <= 1.0e-12 or target_distance <= 1.0e-12:
        return float(fallback)
    scale = target_distance / source_distance
    if not math.isfinite(scale) or scale <= 0.0:
        return float(fallback)
    return scale


def compute_scaled_positions(
    scaler_config: dict,
    human_pose: dict[str, dict[str, np.ndarray]],
    effective_scales: dict[str, float],
) -> dict[str, np.ndarray]:
    root_name = scaler_config["human_root_name"]
    scaled_positions: dict[str, np.ndarray] = {}
    if root_name not in human_pose or root_name not in effective_scales:
        return scaled_positions

    root_t = human_pose[root_name]["p"]
    scaled_root_t = root_t * float(effective_scales[root_name])
    left_arm_t = root_t
    right_arm_t = root_t
    scaled_left_arm_t = scaled_root_t
    scaled_right_arm_t = scaled_root_t

    for joint_name in _runtime_joint_order(scaler_config, human_pose):
        if joint_name not in human_pose or joint_name not in effective_scales:
            continue

        pose_t = human_pose[joint_name]["p"]
        scale_mode = _scale_mode_for_joint(scaler_config, joint_name)
        if scale_mode == 1:
            anchor_t = left_arm_t
            scaled_anchor_t = scaled_left_arm_t
        elif scale_mode == 2:
            anchor_t = right_arm_t
            scaled_anchor_t = scaled_right_arm_t
        else:
            anchor_t = root_t
            scaled_anchor_t = scaled_root_t

        scaled_joint_t = scaled_anchor_t + (pose_t - anchor_t) * float(effective_scales[joint_name])
        scaled_positions[joint_name] = scaled_joint_t

        arm_role = _arm_role_for_joint(scaler_config, joint_name)
        if arm_role == 1:
            left_arm_t = pose_t
            scaled_left_arm_t = scaled_joint_t
        elif arm_role == 2:
            right_arm_t = pose_t
            scaled_right_arm_t = scaled_joint_t

    return scaled_positions


def compute_desired_effective_scales(
    scaler_config: dict,
    human_pose: dict[str, dict[str, np.ndarray]],
    robot_pose: dict[str, dict[str, np.ndarray]],
    joint_body_map: dict[str, str],
    runtime_ratio: float,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    root_name = scaler_config["human_root_name"]
    desired_effective_scales: dict[str, float] = {}
    left_arm_anchor = root_name
    right_arm_anchor = root_name

    for joint_name in _runtime_joint_order(scaler_config, human_pose):
        current_config_scale = scaler_config["joint_scales"][joint_name]
        body_name = joint_body_map.get(joint_name)
        current_effective_scale = float(current_config_scale) * runtime_ratio
        if joint_name not in human_pose or body_name not in robot_pose:
            desired_effective_scales[joint_name] = current_effective_scale
            continue

        if joint_name == root_name:
            desired_effective_scales[joint_name] = runtime_ratio
            arm_role = _arm_role_for_joint(scaler_config, joint_name)
            if arm_role == 1:
                left_arm_anchor = joint_name
            elif arm_role == 2:
                right_arm_anchor = joint_name
            continue

        anchor_name = _anchor_name_for_mode(
            _scale_mode_for_joint(scaler_config, joint_name),
            root_name,
            left_arm_anchor,
            right_arm_anchor,
        )
        anchor_body = joint_body_map.get(anchor_name)
        if anchor_name not in human_pose or anchor_body not in robot_pose:
            anchor_name = root_name
            anchor_body = joint_body_map[root_name]

        desired_effective_scales[joint_name] = _positive_distance_ratio(
            human_pose[joint_name]["p"] - human_pose[anchor_name]["p"],
            robot_pose[body_name]["p"] - robot_pose[anchor_body]["p"],
            current_effective_scale,
        )

        arm_role = _arm_role_for_joint(scaler_config, joint_name)
        if arm_role == 1:
            left_arm_anchor = joint_name
        elif arm_role == 2:
            right_arm_anchor = joint_name

    for joint_name, current_config_scale in scaler_config["joint_scales"].items():
        desired_effective_scales.setdefault(joint_name, float(current_config_scale) * runtime_ratio)

    scaled_positions = compute_scaled_positions(
        scaler_config,
        human_pose,
        desired_effective_scales,
    )
    return desired_effective_scales, scaled_positions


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


def compute_residuals(
    scaler_config: dict,
    human_pose: dict[str, dict[str, np.ndarray]],
    robot_pose: dict[str, dict[str, np.ndarray]],
    joint_body_map: dict[str, str],
    runtime_ratio: float,
) -> list[tuple[str, float, float]]:
    root_name = scaler_config["human_root_name"]
    root_body = joint_body_map[root_name]
    root_body_q = robot_pose[root_body]["q"]
    residuals = []

    effective_scales = {
        joint_name: float(config_scale) * runtime_ratio
        for joint_name, config_scale in scaler_config["joint_scales"].items()
    }
    scaled_positions = compute_scaled_positions(
        scaler_config,
        human_pose,
        effective_scales,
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


def build_calibrated_scaler_config(
    scaler_config: dict,
    human_pose: dict[str, dict[str, np.ndarray]],
    robot_pose: dict[str, dict[str, np.ndarray]],
    joint_body_map: dict[str, str],
    human_root_distance: float,
    human_root_distance_for_ratio: float,
    robot_root_distance: float,
    keep_translation_offsets: bool,
    scale_precision: int,
    offset_precision: int,
) -> tuple[dict, list[tuple[str, float, float]], float]:
    runtime_ratio = robot_root_distance / human_root_distance_for_ratio
    quaternion_offsets = compute_calibrated_quaternion_offsets(
        scaler_config,
        human_pose,
        robot_pose,
        joint_body_map,
    )
    desired_effective_scales, scaled_positions = compute_desired_effective_scales(
        scaler_config,
        human_pose,
        robot_pose,
        joint_body_map,
        runtime_ratio,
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
    calibrated_config["human_height_assumption"] = round(float(human_root_distance_for_ratio), scale_precision)
    calibrated_config["joint_scales"] = {
        joint_name: round(float(desired_effective_scales[joint_name] / runtime_ratio), scale_precision)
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
        runtime_ratio,
    )
    return calibrated_config, residuals, runtime_ratio


def validate_inputs(args: argparse.Namespace) -> None:
    for path in (args.mocap_csv, args.mjcf, args.scaler_config, args.retarget_config):
        if not path.exists():
            raise FileNotFoundError(path)


def print_report(
    output_scaler_config: pathlib.Path,
    output_retarget_config: pathlib.Path | None,
    scaler_config: dict,
    residuals: list[tuple[str, float, float]],
    human_root_distance: float,
    human_root_distance_for_ratio: float,
    robot_root_distance: float,
    runtime_ratio: float,
    human_height_extra_m: float,
    human_root: str,
    human_feet: tuple[str, str] | list[str],
    robot_root_body: str,
    robot_ankle_bodies: tuple[str, str] | list[str],
) -> None:
    print(f"[INFO]: Wrote scaler config: {output_scaler_config}")
    if output_retarget_config is not None:
        print(f"[INFO]: Wrote retargeter config: {output_retarget_config}")
    print(
        "[INFO]: Root-distance convention: "
        f"human {human_root}->{tuple(human_feet)}={human_root_distance:.9f}m, "
        f"height_extra={human_height_extra_m:.9f}m, "
        f"human_ratio_height={human_root_distance_for_ratio:.9f}m, "
        f"robot {robot_root_body}->{tuple(robot_ankle_bodies)}={robot_root_distance:.9f}m, "
        f"runtime_ratio={runtime_ratio:.9f}"
    )

    print("[INFO]: Calibrated joint_scales stored in config:")
    for joint_name, scale in scaler_config["joint_scales"].items():
        print(f"[INFO]:   {joint_name:<14} {float(scale):.6f}")

    if residuals:
        pos_errors = np.array([item[1] for item in residuals], dtype=np.float64)
        rot_errors = np.array([item[2] for item in residuals], dtype=np.float64)
        print(
            "[INFO]: Default-pose residuals after runtime height ratio: "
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
    human_pose = load_default_pose_csv(args.mocap_csv)
    robot_pose = load_robot_body_pose(args.mjcf)
    joint_body_map = build_joint_body_map(retarget_config, robot_pose)

    human_root_distance = mean_root_leaf_distance(
        human_pose,
        args.human_root,
        args.human_feet,
        "human",
    )
    robot_root_distance = mean_root_leaf_distance(
        robot_pose,
        args.robot_root_body,
        args.robot_ankle_bodies,
        "robot",
    )
    if args.human_height_extra_m < 0.0:
        raise ValueError("--human-height-extra-m must be non-negative")
    human_root_distance_for_ratio = human_root_distance + float(args.human_height_extra_m)

    calibrated_scaler_config, residuals, runtime_ratio = build_calibrated_scaler_config(
        scaler_config=scaler_config,
        human_pose=human_pose,
        robot_pose=robot_pose,
        joint_body_map=joint_body_map,
        human_root_distance=human_root_distance,
        human_root_distance_for_ratio=human_root_distance_for_ratio,
        robot_root_distance=robot_root_distance,
        keep_translation_offsets=args.keep_translation_offsets,
        scale_precision=args.scale_precision,
        offset_precision=args.offset_precision,
    )
    write_json(args.output_scaler_config, calibrated_scaler_config, indent=2)

    output_retarget_config = None
    if not args.no_retarget_output:
        calibrated_retarget_config = dict(retarget_config)
        calibrated_retarget_config["model_height"] = round(float(robot_root_distance), args.scale_precision)
        rel_scaler_path = args.output_scaler_config
        try:
            rel_scaler_path = args.output_scaler_config.resolve().relative_to(ROOT / "soma_retargeter/configs")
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
        human_root_distance=human_root_distance,
        human_root_distance_for_ratio=human_root_distance_for_ratio,
        robot_root_distance=robot_root_distance,
        runtime_ratio=runtime_ratio,
        human_height_extra_m=args.human_height_extra_m,
        human_root=args.human_root,
        human_feet=args.human_feet,
        robot_root_body=args.robot_root_body,
        robot_ankle_bodies=args.robot_ankle_bodies,
    )


if __name__ == "__main__":
    main()
