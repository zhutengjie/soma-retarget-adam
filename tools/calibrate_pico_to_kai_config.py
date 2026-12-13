#!/usr/bin/env python3
"""
Calibrate PICO default-pose JSON -> Kai scaler/retargeter configs.

The input JSON stores one upper-body default pose with world-space transforms:

    {
      "pelvis": {
        "world_position": [x, y, z],
        "world_rotation_wxyz": [w, x, y, z]
      },
      ...
    }

The generated scaler config follows the runtime formulas used by
HumanToRobotScaler:

    target_pos = scaled_joint_pos + rotate(root_body_q, t_offset)
    target_rot = human_q * q_offset
"""

from __future__ import annotations

import argparse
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


DEFAULT_POSE_JSON = ROOT / "TrackingData_v0.1_standardized_simple_forward_palms_solid.json"
DEFAULT_MJCF = ROOT / "assets/robot/kai/kai.xml"
DEFAULT_OUTPUT_SCALER_CONFIG = ROOT / "soma_retargeter/configs/kai/pico_to_kai_scaler_config.json"
DEFAULT_OUTPUT_RETARGET_CONFIG = ROOT / "soma_retargeter/configs/kai/pico_to_kai_retargeter_config.json"

PICO_TO_KAI_BODY_MAP = {
    "pelvis": "pelvis",
    "spine3": "waist_upper_yaw_link",
    "neck": "neck_upper_pitch_link",
    "left_shoulder": "left_arm_roll_link",
    "left_elbow": "left_elbow_link",
    "left_wrist": "left_wrist_pitch_link",
    "right_shoulder": "right_arm_roll_link",
    "right_elbow": "right_elbow_link",
    "right_wrist": "right_wrist_pitch_link",
}

PICO_JOINT_PARENTS = {
    "pelvis": "",
    "spine3": "pelvis",
    "neck": "spine3",
    "left_shoulder": "spine3",
    "left_elbow": "left_shoulder",
    "left_wrist": "left_elbow",
    "right_shoulder": "spine3",
    "right_elbow": "right_shoulder",
    "right_wrist": "right_elbow",
}

JOINT_SCALE_MODES = {
    "left_elbow": 1,
    "left_wrist": 1,
    "right_elbow": 2,
    "right_wrist": 2,
}

JOINT_ARM_ROLES = {
    "left_shoulder": 1,
    "right_shoulder": 2,
}

IK_WEIGHTS = {
    "pelvis": (30.0, 2.0),
    "spine3": (0.7, 0.7),
    "neck": (0.15, 1.0),
    "left_shoulder": (1.5, 0.15),
    "left_elbow": (1.0, 1.0),
    "left_wrist": (2.0, 1.2),
    "right_shoulder": (1.5, 0.15),
    "right_elbow": (1.0, 1.0),
    "right_wrist": (2.0, 1.2),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate pico_to_kai scaler/retargeter configs from one default-pose JSON."
    )
    parser.add_argument("--pose-json", type=pathlib.Path, default=DEFAULT_POSE_JSON)
    parser.add_argument("--mjcf", type=pathlib.Path, default=DEFAULT_MJCF)
    parser.add_argument("--output-scaler-config", type=pathlib.Path, default=DEFAULT_OUTPUT_SCALER_CONFIG)
    parser.add_argument("--output-retarget-config", type=pathlib.Path, default=DEFAULT_OUTPUT_RETARGET_CONFIG)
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


def write_json(path: pathlib.Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def wxyz_to_xyzw(q_wxyz: list[float]) -> np.ndarray:
    if len(q_wxyz) != 4:
        raise ValueError(f"Expected 4 quaternion values, got {q_wxyz}")
    return quat_normalize([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])


def load_pico_pose(path: pathlib.Path) -> dict[str, dict[str, np.ndarray]]:
    data = load_json(path)
    pose: dict[str, dict[str, np.ndarray]] = {}
    for joint_name in PICO_TO_KAI_BODY_MAP:
        if joint_name not in data:
            raise KeyError(f"{path} is missing required joint '{joint_name}'")
        entry = data[joint_name]
        pose[joint_name] = {
            "p": np.asarray(entry["world_position"], dtype=np.float64),
            "q": wxyz_to_xyzw(entry["world_rotation_wxyz"]),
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


def compute_scaled_positions(
    human_pose: dict[str, dict[str, np.ndarray]],
    robot_pose: dict[str, dict[str, np.ndarray]],
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    scales = {}
    scaled_positions = {}
    root_name = "pelvis"
    root_body = PICO_TO_KAI_BODY_MAP[root_name]
    root_t = human_pose[root_name]["p"]
    scaled_root_t = root_t.copy()
    left_arm_t = root_t
    scaled_left_arm_t = scaled_root_t
    right_arm_t = root_t
    scaled_right_arm_t = scaled_root_t

    for joint_name, body_name in PICO_TO_KAI_BODY_MAP.items():
        if joint_name == root_name:
            scale = solve_positive_scalar(root_t, robot_pose[body_name]["p"], 1.0)
            scales[joint_name] = scale
            scaled_root_t = root_t * scale
            scaled_positions[joint_name] = scaled_root_t
            continue

        scale_mode = JOINT_SCALE_MODES.get(joint_name, 0)
        if scale_mode == 1:
            anchor_joint = "left_shoulder"
            anchor_t = left_arm_t
            scaled_anchor_t = scaled_left_arm_t
        elif scale_mode == 2:
            anchor_joint = "right_shoulder"
            anchor_t = right_arm_t
            scaled_anchor_t = scaled_right_arm_t
        else:
            anchor_joint = root_name
            anchor_t = root_t
            scaled_anchor_t = scaled_root_t

        anchor_body = PICO_TO_KAI_BODY_MAP[anchor_joint]
        source_vector = human_pose[joint_name]["p"] - anchor_t
        target_vector = robot_pose[body_name]["p"] - robot_pose[anchor_body]["p"]
        scale = solve_positive_scalar(source_vector, target_vector, 1.0)
        scales[joint_name] = scale
        scaled_joint_t = scaled_anchor_t + source_vector * scale
        scaled_positions[joint_name] = scaled_joint_t

        if JOINT_ARM_ROLES.get(joint_name) == 1:
            left_arm_t = human_pose[joint_name]["p"]
            scaled_left_arm_t = scaled_joint_t
        elif JOINT_ARM_ROLES.get(joint_name) == 2:
            right_arm_t = human_pose[joint_name]["p"]
            scaled_right_arm_t = scaled_joint_t

    return scales, scaled_positions


def build_scaler_config(
    human_pose: dict[str, dict[str, np.ndarray]],
    robot_pose: dict[str, dict[str, np.ndarray]],
    scale_precision: int,
    offset_precision: int,
) -> tuple[dict, list[tuple[str, float, float]]]:
    scales, scaled_positions = compute_scaled_positions(human_pose, robot_pose)
    root_body_q = robot_pose[PICO_TO_KAI_BODY_MAP["pelvis"]]["q"]

    joint_offsets = {}
    residuals = []
    for joint_name, body_name in PICO_TO_KAI_BODY_MAP.items():
        t_offset = quat_rotate_inv(root_body_q, robot_pose[body_name]["p"] - scaled_positions[joint_name])
        q_offset = quat_mul(quat_conj(human_pose[joint_name]["q"]), robot_pose[body_name]["q"])
        joint_offsets[joint_name] = [
            [round(float(value), offset_precision) for value in t_offset],
            [round(float(value), offset_precision) for value in q_offset],
        ]

        target_pos = scaled_positions[joint_name] + quat_rotate(root_body_q, t_offset)
        target_rot = quat_mul(human_pose[joint_name]["q"], q_offset)
        residuals.append(
            (
                joint_name,
                float(np.linalg.norm(target_pos - robot_pose[body_name]["p"])),
                quat_error_deg(target_rot, robot_pose[body_name]["q"]),
            )
        )

    scaler_config = {
        "robot_type": "kai",
        "human_root_name": "pelvis",
        "human_height_assumption": 1.0,
        "joint_scales": {
            joint_name: round(float(scales[joint_name]), scale_precision)
            for joint_name in PICO_TO_KAI_BODY_MAP
        },
        "joint_parents": PICO_JOINT_PARENTS,
        "joint_scale_modes": JOINT_SCALE_MODES,
        "joint_arm_roles": JOINT_ARM_ROLES,
        "joint_offsets": joint_offsets,
    }
    return scaler_config, residuals


def build_retargeter_config() -> dict:
    ik_map = {}
    for joint_name, body_name in PICO_TO_KAI_BODY_MAP.items():
        t_weight, r_weight = IK_WEIGHTS[joint_name]
        ik_map[joint_name] = {
            "t_body": body_name,
            "r_body": body_name,
            "t_weight": t_weight,
            "r_weight": r_weight,
        }

    return {
        "initialization_pose": "",
        "num_initialization_frames": 0,
        "num_stabilization_frames": 0,
        "human_robot_scaler_config": "kai/pico_to_kai_scaler_config.json",
        "feet_stabilizer_config": "kai/kai_feet_stabilizer_config.json",
        "model_height": 1.0,
        "ik_iterations": 24,
        "ik_jacobian_mode": "analytic",
        "joint_limit_weight": 10.0,
        "enable_joint_limit_clamp": True,
        "smooth_joint_filter_weight": 0.0,
        "collision_weight": 0.0,
        "enable_post_processing": False,
        "ik_map": ik_map,
    }


def validate_inputs(args: argparse.Namespace) -> None:
    for path in (args.pose_json, args.mjcf):
        if not path.exists():
            raise FileNotFoundError(path)


def main() -> None:
    args = parse_args()
    validate_inputs(args)
    wp.init()

    human_pose = load_pico_pose(args.pose_json)
    robot_pose = load_robot_body_pose(args.mjcf)
    scaler_config, residuals = build_scaler_config(
        human_pose,
        robot_pose,
        args.scale_precision,
        args.offset_precision,
    )
    retargeter_config = build_retargeter_config()

    write_json(args.output_scaler_config, scaler_config)
    write_json(args.output_retarget_config, retargeter_config)

    print(f"[INFO]: Wrote scaler config: {args.output_scaler_config}")
    print(f"[INFO]: Wrote retargeter config: {args.output_retarget_config}")
    print("[INFO]: Calibrated joint_scales:")
    for joint_name, scale in scaler_config["joint_scales"].items():
        print(f"[INFO]:   {joint_name:<14} {float(scale):.6f}")
    pos_errors = np.array([item[1] for item in residuals], dtype=np.float64)
    rot_errors = np.array([item[2] for item in residuals], dtype=np.float64)
    print(
        "[INFO]: Default-pose residuals: "
        f"pos_mean={float(np.mean(pos_errors)):.9f}m, "
        f"pos_max={float(np.max(pos_errors)):.9f}m, "
        f"rot_max={float(np.max(rot_errors)):.9f}deg"
    )


if __name__ == "__main__":
    main()
