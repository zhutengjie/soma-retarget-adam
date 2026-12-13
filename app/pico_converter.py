# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import pathlib
from typing import Iterable

import newton
import numpy as np
import warp as wp

import soma_retargeter.assets.pkl as pkl_utils
import soma_retargeter.pipelines.newton_pipeline as newton_pipeline
import soma_retargeter.utils.io_utils as io_utils

from soma_retargeter.animation.animation_buffer import AnimationBuffer
from soma_retargeter.animation.skeleton import Skeleton


ROOT = pathlib.Path(__file__).resolve().parent.parent

DEFAULT_CONFIG = ROOT / "assets/pico_to_csv_converter_config.json"

PICO_PARENT_NAMES = {
    "pelvis": "",
    "spine1": "pelvis",
    "spine2": "spine1",
    "spine3": "spine2",
    "neck": "spine3",
    "head": "neck",
    "left_collar": "spine3",
    "left_shoulder": "left_collar",
    "left_elbow": "left_shoulder",
    "left_wrist": "left_elbow",
    "right_collar": "spine3",
    "right_shoulder": "right_collar",
    "right_elbow": "right_shoulder",
    "right_wrist": "right_elbow",
}

PICO_JOINT_ORDER = list(PICO_PARENT_NAMES)


def _quat_normalize(q: np.ndarray | list[float]) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    norm = float(np.linalg.norm(q))
    if norm <= 1.0e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    return (q / norm).astype(np.float32)


def _quat_mul(q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    x0, y0, z0, w0 = _quat_normalize(q0)
    x1, y1, z1, w1 = _quat_normalize(q1)
    return _quat_normalize(
        np.array(
            [
                w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
                w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
                w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
                w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
            ],
            dtype=np.float32,
        )
    )


def _quat_conjugate(q: np.ndarray) -> np.ndarray:
    q = _quat_normalize(q)
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float32)


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = _quat_normalize(q)
    v = np.asarray(v, dtype=np.float32)
    q_vec = q[:3]
    uv = np.cross(q_vec, v)
    uuv = np.cross(q_vec, uv)
    return (v + 2.0 * (q[3] * uv + uuv)).astype(np.float32)


def _transform_mul(tx0: np.ndarray, tx1: np.ndarray) -> np.ndarray:
    out = np.empty(7, dtype=np.float32)
    out[:3] = tx0[:3] + _quat_rotate(tx0[3:7], tx1[:3])
    out[3:7] = _quat_mul(tx0[3:7], tx1[3:7])
    return out


def _transform_inverse(tx: np.ndarray) -> np.ndarray:
    out = np.empty(7, dtype=np.float32)
    out[3:7] = _quat_conjugate(tx[3:7])
    out[:3] = _quat_rotate(out[3:7], -tx[:3])
    return out


def _resolve_runtime_settings(config: dict, fallback_device: str) -> tuple[str, str]:
    execution_mode = str(config.get("execution_mode", "gpu_parallel")).strip().lower()
    runtime_device = str(config.get("runtime_device", fallback_device)).strip()
    if execution_mode == "cpu_serial":
        runtime_device = "cpu"
    elif execution_mode not in ("gpu_parallel", "cpu_serial"):
        print(
            f"[WARNING]: Unknown execution_mode '{execution_mode}'. "
            "Falling back to 'gpu_parallel'."
        )
        execution_mode = "gpu_parallel"
    return runtime_device, execution_mode


def _resolve_repo_path(raw_path: str | pathlib.Path) -> pathlib.Path:
    path = pathlib.Path(raw_path).expanduser()
    if path.is_absolute():
        return path
    return ROOT / path


def _resolve_config_path(raw_path: str | pathlib.Path) -> pathlib.Path:
    path = pathlib.Path(raw_path).expanduser()
    if path.is_absolute():
        return path
    repo_path = ROOT / path
    if repo_path.exists():
        return repo_path
    return io_utils.get_config_file(str(path))


def _load_json(path: pathlib.Path):
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _extract_frames(payload) -> list[dict]:
    if isinstance(payload, list):
        frames = payload
    elif isinstance(payload, dict) and isinstance(payload.get("frames"), list):
        frames = payload["frames"]
    elif isinstance(payload, dict):
        frames = [payload]
    else:
        raise ValueError("[ERROR]: PICO JSON must be a joint dict, a frame list, or {'frames': [...]} payload.")

    if len(frames) == 0:
        raise ValueError("[ERROR]: PICO JSON contains no frames.")
    return frames


def _frame_keypoints(frame: dict) -> dict:
    keypoints = frame.get("keypoints", frame)
    if not isinstance(keypoints, dict):
        raise ValueError("[ERROR]: PICO frame keypoints must be a joint dictionary.")
    return keypoints


def _wxyz_to_xyzw(values: Iterable[float]) -> np.ndarray:
    values = list(values)
    if len(values) != 4:
        raise ValueError(f"[ERROR]: Expected 4 quaternion values, got {values}.")
    return _quat_normalize([values[1], values[2], values[3], values[0]])


def _xyzw_from_entry(entry: dict) -> np.ndarray:
    if "world_rotation_wxyz" in entry:
        return _wxyz_to_xyzw(entry["world_rotation_wxyz"])
    if "world_rotation_xyzw" in entry:
        return _quat_normalize(entry["world_rotation_xyzw"])
    if "rotation_xyzw" in entry:
        return _quat_normalize(entry["rotation_xyzw"])
    if "rotation_wxyz" in entry:
        return _wxyz_to_xyzw(entry["rotation_wxyz"])
    raise KeyError("[ERROR]: Joint entry is missing a rotation quaternion field.")


def _position_from_entry(entry: dict) -> np.ndarray:
    if "world_position" in entry:
        return np.asarray(entry["world_position"], dtype=np.float32)
    if "position" in entry:
        return np.asarray(entry["position"], dtype=np.float32)
    raise KeyError("[ERROR]: Joint entry is missing a position field.")


def _frame_to_global_transforms(
    frame: dict,
    joint_names: list[str],
    fallback_frame: dict,
) -> np.ndarray:
    keypoints = _frame_keypoints(frame)
    fallback_keypoints = _frame_keypoints(fallback_frame)
    transforms = np.empty((len(joint_names), 7), dtype=np.float32)
    for idx, joint_name in enumerate(joint_names):
        entry = keypoints.get(joint_name, fallback_keypoints.get(joint_name))
        if entry is None:
            raise KeyError(f"[ERROR]: Missing PICO joint '{joint_name}'.")
        transforms[idx, :3] = _position_from_entry(entry)
        transforms[idx, 3:7] = _xyzw_from_entry(entry)
    return transforms


def _global_to_local(
    global_transforms: np.ndarray,
    parent_indices: np.ndarray,
) -> np.ndarray:
    local = np.empty_like(global_transforms)
    for idx, parent_idx in enumerate(parent_indices):
        if parent_idx < 0:
            local[idx] = global_transforms[idx]
        else:
            local[idx] = _transform_mul(_transform_inverse(global_transforms[parent_idx]), global_transforms[idx])
    return local


def _joint_names_from_frames(frames: list[dict]) -> list[str]:
    first_frame = _frame_keypoints(frames[0])
    names = [name for name in PICO_JOINT_ORDER if name in first_frame]
    extras = sorted(name for name in first_frame if name not in PICO_PARENT_NAMES)
    names.extend(extras)
    if "pelvis" not in names:
        raise KeyError("[ERROR]: PICO JSON must contain root joint 'pelvis'.")
    return names


def _parent_indices_for(joint_names: list[str]) -> np.ndarray:
    name_to_index = {name: idx for idx, name in enumerate(joint_names)}
    parent_indices = []
    for joint_name in joint_names:
        parent_name = PICO_PARENT_NAMES.get(joint_name, "")
        parent_indices.append(name_to_index[parent_name] if parent_name in name_to_index else -1)
    return np.asarray(parent_indices, dtype=np.int32)


def load_pico_animation(path: pathlib.Path, sample_rate: float) -> tuple[Skeleton, AnimationBuffer]:
    frames = _extract_frames(_load_json(path))
    joint_names = _joint_names_from_frames(frames)
    parent_indices = _parent_indices_for(joint_names)

    global_transforms = np.stack(
        [
            _frame_to_global_transforms(frame, joint_names, frames[0])
            for frame in frames
        ],
        axis=0,
    )
    local_transforms = np.stack(
        [_global_to_local(frame_tx, parent_indices) for frame_tx in global_transforms],
        axis=0,
    ).astype(np.float32)

    skeleton = Skeleton(
        len(joint_names),
        joint_names,
        parent_indices,
        local_transforms[0],
    )
    animation = AnimationBuffer(
        skeleton,
        len(frames),
        sample_rate,
        local_transforms=local_transforms,
    )
    return skeleton, animation


def _joint_leaf_name(label: str) -> str:
    return str(label).split("/")[-1]


def _build_model_dof_names(model) -> list[str]:
    joint_labels = list(getattr(model, "joint_label", []))
    joint_dof_dim = getattr(model, "joint_dof_dim", None)
    if not joint_labels or joint_dof_dim is None:
        return [f"dof_{idx}" for idx in range(int(model.joint_coord_count) - 7)]

    names: list[str] = []
    joint_dof_dim_np = joint_dof_dim.numpy()
    for joint_idx, label in enumerate(joint_labels[1:], start=1):
        dof_count = int(sum(joint_dof_dim_np[joint_idx]))
        if dof_count <= 0:
            continue
        name = _joint_leaf_name(label)
        if dof_count == 1:
            names.append(name)
        else:
            names.extend(f"{name}.{axis}" for axis in range(dof_count))

    expected = int(model.joint_coord_count) - 7
    if len(names) != expected:
        return [f"dof_{idx}" for idx in range(expected)]
    return names


def _input_files_from_config(config: dict) -> list[pathlib.Path]:
    input_json = config.get("input_json") or config.get("input_file")
    if input_json:
        path = _resolve_repo_path(input_json)
        if not path.exists():
            raise FileNotFoundError(path)
        return [path]

    import_folder = config.get("import_folder")
    if not import_folder:
        raise ValueError("[ERROR]: Config must set input_json/input_file or import_folder.")
    folder = _resolve_repo_path(import_folder)
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    files = sorted(folder.rglob("*.json"))
    if not files:
        raise FileNotFoundError(f"[ERROR]: No .json files found under {folder}")
    return files


def convert_files(config: dict) -> None:
    input_files = _input_files_from_config(config)
    export_folder = _resolve_repo_path(config.get("export_folder", "kai_pkl"))
    export_folder.mkdir(parents=True, exist_ok=True)

    retarget_config_path = _resolve_config_path(
        config.get("retargeter_config", "kai/pico_to_kai_retargeter_config.json")
    )
    retarget_config = io_utils.load_json(retarget_config_path)
    if "enable_post_processing" in config:
        retarget_config["enable_post_processing"] = bool(config["enable_post_processing"])
    sample_rate = float(config.get("sample_rate", config.get("viewer_fps", 50)))
    retarget_target = config.get("retarget_target", "kai")
    pipeline_source_type = config.get("pipeline_source_type", "soma")

    for input_file in input_files:
        print(f"[INFO]: Loading PICO JSON [{input_file}]")
        skeleton, animation = load_pico_animation(input_file, sample_rate)
        pipeline = newton_pipeline.NewtonPipeline(
            skeleton,
            pipeline_source_type,
            retarget_target,
            retarget_config=retarget_config,
        )
        pipeline.add_input_motions([animation], [wp.transform_identity()], True)
        csv_buffers = pipeline.execute()
        ik_targets, ik_joint_names = pipeline.get_scaled_ik_targets(trim_initialization_frames=True)

        if not csv_buffers:
            print(f"[WARNING]: No retargeted motion produced for {input_file}")
            continue

        dst_pkl = export_folder / input_file.with_suffix(".pkl").name
        dof_names = _build_model_dof_names(pipeline.ik_model)
        pkl_utils.save_pkl(
            dst_pkl,
            csv_buffers[0],
            pipeline.robot_builder,
            dof_names,
            ik_targets=ik_targets[0],
            ik_joint_names=ik_joint_names,
        )


def main() -> None:
    import newton.examples

    parser = newton.examples.create_parser()
    parser.set_defaults(viewer="null")
    parser.add_argument(
        "--config",
        type=lambda x: None if x == "None" else str(x),
        default=str(DEFAULT_CONFIG),
        help="Input json config file.",
    )

    viewer, args = newton.examples.init(parser)
    if not pathlib.Path(args.config).exists():
        print(f"[ERROR]: Main config json file not found: {args.config}")
        raise SystemExit(1)

    config = io_utils.load_json(args.config)
    runtime_device, execution_mode = _resolve_runtime_settings(config, args.device)
    print(f"[INFO]: Runtime device = {runtime_device}, execution mode = {execution_mode}")

    with wp.ScopedDevice(runtime_device):
        convert_files(config)

    if not isinstance(viewer, newton.viewer.ViewerNull):
        viewer.close()


if __name__ == "__main__":
    main()
