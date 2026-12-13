"""
Annotate kneeling/lying PKL motions with reset_range from knee height.

For files whose name contains "start", the saved range is [0, hit_ratio].
For files whose name contains "stop", the saved range is [hit_ratio, 1].

For start motions, the hit frame is the first frame where the lower of the two
knee joint anchors is at or below the requested height. For stop motions, it is
the first frame where that lower knee rises back to or above the requested
height.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.append(os.getcwd())

import joblib
import mujoco
import numpy as np


KNEE_JOINT_NAME_CANDIDATES = (
    ("left_knee_joint", "right_knee_joint"),
    ("kneePitch_Left", "kneePitch_Right"),
)


def _load_motion_files(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(
            p
            for p in path.rglob("*")
            if p.is_file() and p.suffix in (".pkl", ".joblib")
        )
    if path.is_file() and path.suffix in (".pkl", ".joblib"):
        return [path]
    raise ValueError(f"Unsupported motion path: {path}")


def _motion_kind(path: Path) -> str | None:
    name = path.name.lower()
    if "start" in name:
        return "start"
    if "stop" in name:
        return "stop"
    return None


def _knee_joint_ids(model: mujoco.MjModel) -> np.ndarray:
    for names in KNEE_JOINT_NAME_CANDIDATES:
        ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in names
        ]
        if all(joint_id >= 0 for joint_id in ids):
            return np.asarray(ids, dtype=np.int32)

    candidates = ", ".join("/".join(names) for names in KNEE_JOINT_NAME_CANDIDATES)
    raise ValueError(f"Could not find a supported knee joint pair: {candidates}")


def _apply_frame(data: mujoco.MjData, motion: dict, frame_idx: int):
    root_rot_xyzw = motion["root_rot"][frame_idx]
    dof_pos = motion["dof_pos"][frame_idx]

    data.qpos[:3] = motion["root_pos"][frame_idx]
    data.qpos[3:7] = [
        root_rot_xyzw[3],
        root_rot_xyzw[0],
        root_rot_xyzw[1],
        root_rot_xyzw[2],
    ]
    data.qpos[7 : 7 + len(dof_pos)] = dof_pos


def _minimum_knee_heights(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    knee_ids: np.ndarray,
    motion: dict,
) -> np.ndarray:
    n_frames = int(np.asarray(motion["dof_pos"]).shape[0])
    heights = np.empty(n_frames, dtype=np.float64)

    for frame_idx in range(n_frames):
        _apply_frame(data, motion, frame_idx)
        mujoco.mj_forward(model, data)
        heights[frame_idx] = float(np.min(data.xanchor[knee_ids, 2]))

    return heights


def _find_hit_frame(kind: str, heights: np.ndarray, threshold: float) -> tuple[int, bool]:
    if kind == "start":
        hit_frames = np.flatnonzero(heights <= threshold)
    elif kind == "stop":
        hit_frames = np.flatnonzero(heights >= threshold)
    else:
        raise ValueError(f"Unsupported motion kind: {kind}")

    if hit_frames.size:
        return int(hit_frames[0]), True
    return int(np.argmin(np.abs(heights - threshold))), False


def _frame_ratio(frame_idx: int, n_frames: int) -> float:
    if n_frames <= 1:
        return 0.0
    return float(frame_idx) / float(n_frames - 1)


def _reset_range_for_kind(kind: str, ratio: float) -> list[float]:
    if kind == "start":
        return [0.0, ratio]
    if kind == "stop":
        return [ratio, 1.0]
    raise ValueError(f"Unsupported motion kind: {kind}")


def _atomic_joblib_dump(path: Path, motion: dict):
    tmp_path = path.with_name(f".{path.name}.tmp")
    try:
        mode = path.stat().st_mode & 0o777
        joblib.dump(motion, tmp_path)
        os.chmod(tmp_path, mode)
        tmp_path.replace(path)
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def annotate_file(
    path: Path,
    model: mujoco.MjModel,
    knee_ids: np.ndarray,
    threshold: float,
    dry_run: bool,
) -> tuple[str, int, int, float, bool, list[float]]:
    kind = _motion_kind(path)
    if kind is None:
        raise ValueError(f"Cannot classify motion as start/stop: {path}")

    motion = joblib.load(path)
    data = mujoco.MjData(model)
    heights = _minimum_knee_heights(model, data, knee_ids, motion)
    hit_frame, crossed = _find_hit_frame(kind, heights, threshold)
    ratio = _frame_ratio(hit_frame, len(heights))
    reset_range = _reset_range_for_kind(kind, ratio)

    if not dry_run:
        motion["reset_range"] = reset_range
        _atomic_joblib_dump(path, motion)

    return kind, hit_frame, len(heights), float(heights[hit_frame]), crossed, reset_range


def main():
    parser = argparse.ArgumentParser(
        description="Write reset_range for kneeling start/stop PKLs using knee height."
    )
    parser.add_argument(
        "motion_path",
        nargs="?",
        default="kneeling_and_lying_1.5h",
        help="PKL file or directory of PKL files.",
    )
    parser.add_argument(
        "asset_xml",
        nargs="?",
        default="assets/robot/adam_pro/adam_pro.xml",
        help="MuJoCo XML used to compute knee joint world positions.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.05,
        help="Knee height threshold in meters.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the computed ranges without writing files.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only process the first N files, useful with --dry-run.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Only print skipped files and the final summary.",
    )
    args = parser.parse_args()

    motion_path = Path(args.motion_path)
    files = _load_motion_files(motion_path)
    if args.limit > 0:
        files = files[: args.limit]

    model = mujoco.MjModel.from_xml_path(args.asset_xml)
    knee_ids = _knee_joint_ids(model)

    written = 0
    fallback = 0
    skipped = 0
    for i, path in enumerate(files, start=1):
        try:
            kind, frame, n_frames, height, crossed, reset_range = annotate_file(
                path=path,
                model=model,
                knee_ids=knee_ids,
                threshold=args.threshold,
                dry_run=args.dry_run,
            )
        except Exception as exc:
            skipped += 1
            print(f"[SKIP] {path}: {exc}")
            continue

        if not crossed:
            fallback += 1
        else:
            written += 1

        if not args.quiet:
            status = "DRY" if args.dry_run else "WRITE"
            note = "" if crossed else " closest"
            print(
                f"[{status}] {i:04d}/{len(files):04d} {kind:5s} "
                f"{path.name}: frame={frame + 1}/{n_frames} "
                f"height={height:.4f}m reset_range={reset_range}{note}"
            )

    action = "Would write" if args.dry_run else "Wrote"
    print(
        f"\n{action} {len(files) - skipped} file(s). "
        f"threshold_hits={written}, closest_fallbacks={fallback}, skipped={skipped}"
    )


if __name__ == "__main__":
    main()
