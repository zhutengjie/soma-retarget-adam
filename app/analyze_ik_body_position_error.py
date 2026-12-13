#!/usr/bin/env python3
"""Measure FK body-position error against saved IK targets in motion PKLs.

The PKL files store root pose, robot DOF positions, and world-space IK targets,
but ``local_body_pos`` may be absent.  This script reconstructs the actual body
positions with MuJoCo forward kinematics, then compares each mapped body origin
with its corresponding IK target position.

Example:
    python app/analyze_ik_body_position_error.py \
        assets/motions/g1_pkl/g1_pkl/ground_pickup \
        --json-output ground_pickup_ik_body_position_stats.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import mujoco
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MJCF = REPO_ROOT / "assets/robot/unitree_g1/g1_mocap_29dof.xml"
DEFAULT_IK_CONFIG = (
    REPO_ROOT
    / "soma_retargeter/configs/unitree_g1/soma_to_g1_retargeter_config.json"
)
DEFAULT_THRESHOLDS_M = (0.01, 0.02, 0.03, 0.05, 0.10, 0.20)


@dataclass
class TargetAccumulator:
    joint_name: str
    body_name: str
    error_sum: float = 0.0
    sample_count: int = 0
    max_error: float = 0.0
    above_counts: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare actual robot body positions (MuJoCo FK) with IK target "
            "positions in motion PKL files."
        )
    )
    parser.add_argument(
        "input",
        type=Path,
        help="A .pkl/.joblib file or a directory searched recursively.",
    )
    parser.add_argument(
        "--mjcf",
        type=Path,
        default=DEFAULT_MJCF,
        help=f"Robot MJCF path (default: {DEFAULT_MJCF.relative_to(REPO_ROOT)}).",
    )
    parser.add_argument(
        "--ik-config",
        type=Path,
        default=DEFAULT_IK_CONFIG,
        help=(
            "Retargeter JSON whose ik_map maps saved IK joint names to robot "
            f"bodies (default: {DEFAULT_IK_CONFIG.relative_to(REPO_ROOT)})."
        ),
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=list(DEFAULT_THRESHOLDS_M),
        metavar="METERS",
        help="Distance thresholds in meters (default: 0.01 0.02 0.03 0.05 0.10 0.20).",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        help="Optionally write the complete statistics as JSON.",
    )
    parser.add_argument(
        "--top-files",
        type=int,
        default=10,
        help="Number of highest-mean-error files to print/store (default: 10).",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Print progress every N processed files; 0 disables it (default: 100).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Stop at the first invalid file instead of reporting it as skipped.",
    )
    return parser.parse_args()


def discover_motion_files(input_path: Path) -> list[Path]:
    if input_path.is_file() and input_path.suffix.lower() in {".pkl", ".joblib"}:
        return [input_path]
    if input_path.is_dir():
        return sorted(
            path
            for path in input_path.rglob("*")
            if path.is_file() and path.suffix.lower() in {".pkl", ".joblib"}
        )
    raise FileNotFoundError(f"No PKL file or directory found at: {input_path}")


def load_ik_map(config_path: Path) -> dict[str, str]:
    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)
    raw_map = config.get("ik_map")
    if not isinstance(raw_map, dict) or not raw_map:
        raise ValueError(f"Missing or empty 'ik_map' in {config_path}")

    body_map: dict[str, str] = {}
    for joint_name, mapping in raw_map.items():
        if not isinstance(mapping, dict) or not isinstance(mapping.get("t_body"), str):
            raise ValueError(f"Missing t_body for IK joint {joint_name!r} in {config_path}")
        body_map[joint_name] = mapping["t_body"]
    return body_map


def resolve_dof_qpos_indices(
    model: mujoco.MjModel,
    dof_names: list[str],
) -> np.ndarray:
    indices: list[int] = []
    seen: set[int] = set()
    for saved_name in dof_names:
        candidates = [saved_name]
        if saved_name.endswith("_dof"):
            candidates.append(saved_name[: -len("_dof")])

        joint_id = -1
        resolved_name = ""
        for candidate in candidates:
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, candidate)
            if joint_id >= 0:
                resolved_name = candidate
                break
        if joint_id < 0:
            raise ValueError(f"DOF {saved_name!r} does not match any MJCF joint")

        joint_type = model.jnt_type[joint_id]
        if joint_type not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            raise ValueError(
                f"DOF {saved_name!r} resolved to non-scalar MJCF joint {resolved_name!r}"
            )
        qpos_index = int(model.jnt_qposadr[joint_id])
        if qpos_index in seen:
            raise ValueError(f"Multiple saved DOFs resolve to MJCF qpos index {qpos_index}")
        seen.add(qpos_index)
        indices.append(qpos_index)
    return np.asarray(indices, dtype=np.int32)


def require_array(
    motion: dict[str, Any],
    key: str,
    ndim: int,
    last_dim: int | None = None,
) -> np.ndarray:
    if key not in motion:
        raise ValueError(f"Missing {key!r}")
    value = np.asarray(motion[key])
    if value.ndim != ndim:
        raise ValueError(f"{key!r} must have {ndim} dimensions, got shape {value.shape}")
    if last_dim is not None and value.shape[-1] != last_dim:
        raise ValueError(
            f"{key!r} must end in dimension {last_dim}, got shape {value.shape}"
        )
    if not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all():
        raise ValueError(f"{key!r} contains non-numeric or non-finite values")
    return value


def compute_file_errors(
    path: Path,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ik_body_map: dict[str, str],
) -> tuple[np.ndarray, list[str], list[str]]:
    motion = joblib.load(path)
    if not isinstance(motion, dict):
        raise ValueError(f"Expected a motion dictionary, got {type(motion).__name__}")

    root_pos = require_array(motion, "root_pos", 2, 3)
    root_rot_xyzw = require_array(motion, "root_rot", 2, 4)
    dof_pos = require_array(motion, "dof_pos", 2)

    ik_targets = motion.get("ik_targets")
    if not isinstance(ik_targets, dict):
        raise ValueError("Missing or invalid 'ik_targets' dictionary")
    target_positions = require_array(ik_targets, "positions", 3, 3)
    joint_names = ik_targets.get("joint_names")
    if not isinstance(joint_names, (list, tuple)) or not all(
        isinstance(name, str) for name in joint_names
    ):
        raise ValueError("ik_targets['joint_names'] must be a list of strings")
    joint_names = list(joint_names)

    frame_count = root_pos.shape[0]
    if root_rot_xyzw.shape[0] != frame_count or dof_pos.shape[0] != frame_count:
        raise ValueError(
            "Robot pose frame counts differ: "
            f"root_pos={frame_count}, root_rot={root_rot_xyzw.shape[0]}, "
            f"dof_pos={dof_pos.shape[0]}"
        )
    if target_positions.shape[:2] != (frame_count, len(joint_names)):
        raise ValueError(
            "IK target shape does not match frames/joint names: "
            f"positions={target_positions.shape}, frames={frame_count}, "
            f"joint_names={len(joint_names)}"
        )
    if frame_count == 0 or not joint_names:
        raise ValueError("Motion has no frames or IK targets")

    dof_names = motion.get("dof_names")
    if not isinstance(dof_names, (list, tuple)) or not all(
        isinstance(name, str) for name in dof_names
    ):
        raise ValueError("'dof_names' must be a list of strings")
    if len(dof_names) != dof_pos.shape[1]:
        raise ValueError(
            f"dof_names has {len(dof_names)} entries but dof_pos has {dof_pos.shape[1]} columns"
        )
    qpos_indices = resolve_dof_qpos_indices(model, list(dof_names))

    missing_joints = [name for name in joint_names if name not in ik_body_map]
    if missing_joints:
        raise ValueError(f"IK joints missing from config ik_map: {missing_joints}")
    body_names = [ik_body_map[name] for name in joint_names]
    body_ids = np.asarray(
        [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            for body_name in body_names
        ],
        dtype=np.int32,
    )
    missing_bodies = [name for name, body_id in zip(body_names, body_ids) if body_id < 0]
    if missing_bodies:
        raise ValueError(f"Mapped bodies missing from MJCF: {missing_bodies}")

    errors = np.empty((frame_count, len(joint_names)), dtype=np.float64)
    initial_qpos = model.qpos0.copy()
    for frame in range(frame_count):
        data.qpos[:] = initial_qpos
        data.qpos[0:3] = root_pos[frame]
        # Saved robot quaternion is xyzw; MuJoCo free-joint qpos is wxyz.
        data.qpos[3:7] = root_rot_xyzw[frame, [3, 0, 1, 2]]
        data.qpos[qpos_indices] = dof_pos[frame]
        mujoco.mj_forward(model, data)
        errors[frame] = np.linalg.norm(
            data.xpos[body_ids] - target_positions[frame],
            axis=1,
        )
    return errors, joint_names, body_names


def as_percent(count: int, total: int) -> float:
    return 100.0 * count / total if total else 0.0


def analyze(
    files: list[Path],
    model: mujoco.MjModel,
    ik_body_map: dict[str, str],
    thresholds: np.ndarray,
    progress_every: int,
    strict: bool,
) -> dict[str, Any]:
    data = mujoco.MjData(model)
    target_stats: dict[tuple[str, str], TargetAccumulator] = {}
    file_stats: list[dict[str, Any]] = []
    skipped_files: list[dict[str, str]] = []
    threshold_sample_counts = np.zeros(len(thresholds), dtype=np.int64)
    threshold_frame_counts = np.zeros(len(thresholds), dtype=np.int64)
    threshold_file_counts = np.zeros(len(thresholds), dtype=np.int64)
    total_error = 0.0
    total_samples = 0
    total_frames = 0
    max_error = -np.inf
    max_location: dict[str, Any] | None = None

    for file_index, path in enumerate(files, start=1):
        try:
            errors, joint_names, body_names = compute_file_errors(
                path, model, data, ik_body_map
            )
        except Exception as exc:
            if strict:
                raise RuntimeError(f"Failed to process {path}: {exc}") from exc
            skipped_files.append({"file": str(path), "error": str(exc)})
            print(f"[WARNING] Skipping {path}: {exc}", file=sys.stderr)
            continue

        frame_count, target_count = errors.shape
        file_sum = float(errors.sum(dtype=np.float64))
        file_max_flat = int(np.argmax(errors))
        file_max_frame, file_max_target = np.unravel_index(file_max_flat, errors.shape)
        file_max = float(errors[file_max_frame, file_max_target])
        file_mean = file_sum / errors.size

        total_error += file_sum
        total_samples += int(errors.size)
        total_frames += frame_count
        above = errors[:, :, None] > thresholds[None, None, :]
        threshold_sample_counts += above.sum(axis=(0, 1), dtype=np.int64)
        threshold_frame_counts += above.any(axis=1).sum(axis=0, dtype=np.int64)
        threshold_file_counts += above.any(axis=(0, 1)).astype(np.int64)

        if file_max > max_error:
            max_error = file_max
            max_location = {
                "file": str(path),
                "frame": int(file_max_frame),
                "joint_name": joint_names[file_max_target],
                "body_name": body_names[file_max_target],
            }

        for target_index, (joint_name, body_name) in enumerate(
            zip(joint_names, body_names)
        ):
            key = (joint_name, body_name)
            accumulator = target_stats.get(key)
            if accumulator is None:
                accumulator = TargetAccumulator(
                    joint_name=joint_name,
                    body_name=body_name,
                    above_counts=np.zeros(len(thresholds), dtype=np.int64),
                )
                target_stats[key] = accumulator
            target_errors = errors[:, target_index]
            accumulator.error_sum += float(target_errors.sum(dtype=np.float64))
            accumulator.sample_count += frame_count
            accumulator.max_error = max(accumulator.max_error, float(target_errors.max()))
            accumulator.above_counts += (target_errors[:, None] > thresholds).sum(
                axis=0, dtype=np.int64
            )

        file_stats.append(
            {
                "file": str(path),
                "frames": frame_count,
                "targets": target_count,
                "mean_distance_m": file_mean,
                "max_distance_m": file_max,
                "max_frame": int(file_max_frame),
                "max_joint_name": joint_names[file_max_target],
                "max_body_name": body_names[file_max_target],
            }
        )

        if progress_every > 0 and (
            file_index % progress_every == 0 or file_index == len(files)
        ):
            print(
                f"[INFO] Scanned {file_index}/{len(files)} files; "
                f"processed={len(file_stats)}, skipped={len(skipped_files)}, "
                f"frames={total_frames}"
            )

    if not file_stats:
        raise RuntimeError("No valid motion files were processed")

    threshold_stats = []
    for index, threshold in enumerate(thresholds):
        sample_count = int(threshold_sample_counts[index])
        frame_count = int(threshold_frame_counts[index])
        file_count = int(threshold_file_counts[index])
        threshold_stats.append(
            {
                "threshold_m": float(threshold),
                "target_samples": sample_count,
                "target_sample_percent": as_percent(sample_count, total_samples),
                "frames_with_any_target": frame_count,
                "frame_percent": as_percent(frame_count, total_frames),
                "files_with_any_target": file_count,
                "file_percent": as_percent(file_count, len(file_stats)),
            }
        )

    per_target = []
    for accumulator in target_stats.values():
        above_threshold = []
        for threshold, count in zip(thresholds, accumulator.above_counts):
            above_threshold.append(
                {
                    "threshold_m": float(threshold),
                    "samples": int(count),
                    "percent": as_percent(int(count), accumulator.sample_count),
                }
            )
        per_target.append(
            {
                "joint_name": accumulator.joint_name,
                "body_name": accumulator.body_name,
                "samples": accumulator.sample_count,
                "mean_distance_m": accumulator.error_sum / accumulator.sample_count,
                "max_distance_m": accumulator.max_error,
                "above_threshold": above_threshold,
            }
        )

    return {
        "processed_files": len(file_stats),
        "skipped_files": skipped_files,
        "total_frames": total_frames,
        "total_target_samples": total_samples,
        "mean_distance_m": total_error / total_samples,
        "max_distance_m": float(max_error),
        "max_location": max_location,
        "above_threshold": threshold_stats,
        "per_target": per_target,
        "files": file_stats,
    }


def print_report(result: dict[str, Any], top_files: int) -> None:
    print("\n=== IK target vs. actual body position ===")
    print(
        f"Files: {result['processed_files']} processed, "
        f"{len(result['skipped_files'])} skipped"
    )
    print(
        f"Frames: {result['total_frames']:,} | "
        f"target samples: {result['total_target_samples']:,}"
    )
    print(
        f"Mean distance: {result['mean_distance_m']:.6f} m "
        f"({result['mean_distance_m'] * 100:.3f} cm)"
    )
    location = result["max_location"]
    print(
        f"Max distance:  {result['max_distance_m']:.6f} m "
        f"({result['max_distance_m'] * 100:.3f} cm)\n"
        f"  at file={location['file']}, frame={location['frame']}, "
        f"target={location['joint_name']} -> body={location['body_name']}"
    )

    print("\nAbove thresholds (strictly >):")
    print(
        f"{'threshold':>10}  {'target samples':>24}  "
        f"{'frames with any target':>26}  {'files':>17}"
    )
    for row in result["above_threshold"]:
        print(
            f"{row['threshold_m'] * 100:9.1f}cm  "
            f"{row['target_samples']:12,} ({row['target_sample_percent']:6.2f}%)  "
            f"{row['frames_with_any_target']:12,} ({row['frame_percent']:6.2f}%)  "
            f"{row['files_with_any_target']:6,} ({row['file_percent']:6.2f}%)"
        )

    print("\nPer target:")
    print(f"{'IK target':<14}  {'robot body':<29}  {'mean':>10}  {'max':>10}")
    for row in result["per_target"]:
        print(
            f"{row['joint_name']:<14}  {row['body_name']:<29}  "
            f"{row['mean_distance_m'] * 100:9.3f}cm  "
            f"{row['max_distance_m'] * 100:9.3f}cm"
        )

    if top_files > 0:
        worst_files = sorted(
            result["files"], key=lambda item: item["mean_distance_m"], reverse=True
        )[:top_files]
        print(f"\nTop {len(worst_files)} files by mean distance:")
        for row in worst_files:
            print(
                f"  mean={row['mean_distance_m'] * 100:7.3f}cm, "
                f"max={row['max_distance_m'] * 100:7.3f}cm  {row['file']}"
            )

    if result["skipped_files"]:
        print("\nSkipped files:")
        for row in result["skipped_files"]:
            print(f"  {row['file']}: {row['error']}")


def main() -> None:
    args = parse_args()
    thresholds = np.asarray(sorted(set(args.thresholds)), dtype=np.float64)
    if thresholds.size == 0 or not np.isfinite(thresholds).all() or (thresholds < 0).any():
        raise SystemExit("--thresholds must contain finite, non-negative distances")
    if args.top_files < 0:
        raise SystemExit("--top-files must be non-negative")
    if args.progress_every < 0:
        raise SystemExit("--progress-every must be non-negative")

    files = discover_motion_files(args.input)
    if not files:
        raise SystemExit(f"No .pkl/.joblib files found under {args.input}")
    ik_body_map = load_ik_map(args.ik_config)
    model = mujoco.MjModel.from_xml_path(str(args.mjcf.resolve()))

    print(f"[INFO] Input files: {len(files)}")
    print(f"[INFO] MJCF: {args.mjcf}")
    print(f"[INFO] IK config: {args.ik_config}")
    result = analyze(
        files=files,
        model=model,
        ik_body_map=ik_body_map,
        thresholds=thresholds,
        progress_every=args.progress_every,
        strict=args.strict,
    )
    result = {
        "input": str(args.input),
        "mjcf": str(args.mjcf),
        "ik_config": str(args.ik_config),
        **result,
    }
    print_report(result, args.top_files)

    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        with args.json_output.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=2, ensure_ascii=False)
            file.write("\n")
        print(f"\n[INFO] Wrote JSON report: {args.json_output}")


if __name__ == "__main__":
    main()
