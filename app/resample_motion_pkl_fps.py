#!/usr/bin/env python3
"""Resample joblib-backed motion PKLs to a target FPS."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def _target_frame_count(num_frames: int, source_fps: float, target_fps: float) -> int:
    return max(1, int(round(num_frames * target_fps / source_fps)))


def _linear_resample(array: np.ndarray, num_frames: int) -> np.ndarray:
    if array.shape[0] == num_frames:
        return array.copy()

    source_dtype = array.dtype
    old_x = np.linspace(0.0, 1.0, array.shape[0], dtype=np.float64)
    new_x = np.linspace(0.0, 1.0, num_frames, dtype=np.float64)
    flat = np.asarray(array, dtype=np.float64).reshape(array.shape[0], -1)
    out = np.empty((num_frames, flat.shape[1]), dtype=np.float64)

    for col in range(flat.shape[1]):
        out[:, col] = np.interp(new_x, old_x, flat[:, col])

    result = out.reshape((num_frames, *array.shape[1:]))
    if np.issubdtype(source_dtype, np.floating):
        result = result.astype(source_dtype, copy=False)
    return result


def _normalize_quaternions(quat_xyzw: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat_xyzw, dtype=np.float64).copy()
    norms = np.linalg.norm(quat, axis=1, keepdims=True)
    if np.any(norms <= 0.0):
        raise ValueError("root_rot contains a zero-length quaternion")
    quat /= norms

    for idx in range(1, quat.shape[0]):
        if float(np.dot(quat[idx - 1], quat[idx])) < 0.0:
            quat[idx] *= -1.0

    return quat


def _slerp_resample(quat_xyzw: np.ndarray, num_frames: int) -> np.ndarray:
    source_dtype = quat_xyzw.dtype
    if quat_xyzw.shape[0] == num_frames:
        result = _normalize_quaternions(quat_xyzw)
        return result.astype(source_dtype, copy=False)

    quat = _normalize_quaternions(quat_xyzw)
    if quat.shape[0] == 1:
        result = np.repeat(quat, num_frames, axis=0)
        return result.astype(source_dtype, copy=False)

    old_x = np.linspace(0.0, 1.0, quat.shape[0], dtype=np.float64)
    new_x = np.linspace(0.0, 1.0, num_frames, dtype=np.float64)
    resampled = Slerp(old_x, Rotation.from_quat(quat))(new_x).as_quat()
    result = _normalize_quaternions(resampled)
    return result.astype(source_dtype, copy=False)


def _resample_time_aligned_value(
    key: str,
    value: Any,
    source_frames: int,
    target_frames: int,
) -> Any:
    if isinstance(value, np.ndarray):
        if (
            value.ndim >= 1
            and value.shape[0] == source_frames
            and np.issubdtype(value.dtype, np.number)
        ):
            if key == "root_rot":
                if value.shape[1:] != (4,):
                    raise ValueError(f"root_rot must have shape (T, 4), got {value.shape}")
                return _slerp_resample(value, target_frames)
            return _linear_resample(value, target_frames)
        return value.copy()

    if isinstance(value, dict):
        return {
            child_key: _resample_time_aligned_value(
                child_key,
                child_value,
                source_frames,
                target_frames,
            )
            for child_key, child_value in value.items()
        }

    return value


def resample_motion(motion: dict[str, Any], target_fps: float) -> dict[str, Any]:
    if "fps" not in motion:
        raise KeyError("motion is missing required key: fps")
    if "dof_pos" not in motion:
        raise KeyError("motion is missing required key: dof_pos")

    source_fps = float(motion["fps"])
    if source_fps <= 0.0:
        raise ValueError(f"source fps must be positive, got {source_fps}")

    dof_pos = np.asarray(motion["dof_pos"])
    if dof_pos.ndim < 1:
        raise ValueError(f"dof_pos must be time-aligned, got shape {dof_pos.shape}")

    source_frames = int(dof_pos.shape[0])
    target_frames = _target_frame_count(source_frames, source_fps, target_fps)

    resampled = {
        key: _resample_time_aligned_value(key, value, source_frames, target_frames)
        for key, value in motion.items()
    }
    resampled["fps"] = float(target_fps)
    return resampled


def _dump_atomic(obj: Any, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}")
    try:
        joblib.dump(obj, tmp_path)
        tmp_path.replace(output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def resample_file(
    pkl_path: Path,
    input_dir: Path,
    output_dir: Path | None,
    target_fps: float,
    in_place: bool,
    overwrite: bool,
) -> tuple[Path, int, int]:
    motion = joblib.load(pkl_path)
    if not isinstance(motion, dict):
        raise TypeError(f"expected a motion dict, got {type(motion).__name__}")

    source_frames = int(np.asarray(motion["dof_pos"]).shape[0])
    resampled = resample_motion(motion, target_fps)
    target_frames = int(np.asarray(resampled["dof_pos"]).shape[0])

    if in_place:
        output_path = pkl_path
    else:
        if output_dir is None:
            raise ValueError("--output-dir is required unless --in-place is set")
        output_path = output_dir / pkl_path.relative_to(input_dir)

    if output_path.exists() and output_path != pkl_path and not overwrite:
        raise FileExistsError(f"output exists, pass --overwrite to replace: {output_path}")

    _dump_atomic(resampled, output_path)
    return output_path, source_frames, target_frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing motion PKL files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Required unless --in-place is set.",
    )
    parser.add_argument(
        "--target-fps",
        type=float,
        default=50.0,
        help="Target FPS for resampled motions.",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Rewrite input PKLs in place using an atomic temp-file replacement.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files when not using --in-place.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if args.target_fps <= 0.0:
        raise ValueError(f"--target-fps must be positive, got {args.target_fps}")
    if not args.in_place and args.output_dir is None:
        raise ValueError("--output-dir is required unless --in-place is set")

    pkl_files = sorted(input_dir.rglob("*.pkl"))
    if not pkl_files:
        print(f"[DONE] No PKL files found under {input_dir}")
        return

    for idx, pkl_path in enumerate(pkl_files, start=1):
        output_path, source_frames, target_frames = resample_file(
            pkl_path=pkl_path,
            input_dir=input_dir,
            output_dir=args.output_dir,
            target_fps=float(args.target_fps),
            in_place=bool(args.in_place),
            overwrite=bool(args.overwrite),
        )
        rel = pkl_path.relative_to(input_dir)
        print(
            f"[{idx}/{len(pkl_files)}] {rel}: "
            f"{source_frames} -> {target_frames} frames @ {args.target_fps:g}Hz "
            f"({output_path})"
        )

    print(f"[DONE] Resampled {len(pkl_files)} PKL files.")


if __name__ == "__main__":
    main()
