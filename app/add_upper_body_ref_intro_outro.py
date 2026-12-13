#!/usr/bin/env python3
"""Add upper-body intro/outro blends to motion PKLs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np


UPPER_BODY_SLICE = slice(12, 29)


def _dump_atomic(obj: Any, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}")
    try:
        joblib.dump(obj, tmp_path)
        tmp_path.replace(output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _repeat_frame(array: np.ndarray, frame_idx: int, count: int) -> np.ndarray:
    return np.repeat(array[frame_idx : frame_idx + 1], count, axis=0)


def _blend(start: np.ndarray, end: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return start[None, :] * (1.0 - weights[:, None]) + end[None, :] * weights[:, None]


def _extend_time_aligned(
    key: str,
    value: Any,
    original_frames: int,
    intro_frames: int,
    outro_frames: int,
) -> Any:
    if isinstance(value, np.ndarray):
        if value.ndim >= 1 and value.shape[0] == original_frames:
            intro = _repeat_frame(value, 0, intro_frames)
            outro = _repeat_frame(value, original_frames - 1, outro_frames)
            return np.concatenate([intro, value.copy(), outro], axis=0)
        return value.copy()

    if isinstance(value, dict):
        return {
            child_key: _extend_time_aligned(
                child_key,
                child_value,
                original_frames,
                intro_frames,
                outro_frames,
            )
            for child_key, child_value in value.items()
        }

    return value


def add_upper_body_ref_intro_outro(
    motion: dict[str, Any],
    ref_upper_body: np.ndarray,
    transition_seconds: float,
) -> dict[str, Any]:
    if "fps" not in motion:
        raise KeyError("motion is missing required key: fps")
    if "dof_pos" not in motion:
        raise KeyError("motion is missing required key: dof_pos")

    fps = float(motion["fps"])
    if fps <= 0.0:
        raise ValueError(f"fps must be positive, got {fps}")

    dof_pos = np.asarray(motion["dof_pos"], dtype=np.float64)
    if dof_pos.ndim != 2:
        raise ValueError(f"dof_pos must be 2D, got shape={dof_pos.shape}")
    if dof_pos.shape[1] < UPPER_BODY_SLICE.stop:
        raise ValueError(f"dof_pos has too few DOFs for upper body slice: {dof_pos.shape}")

    original_frames = int(dof_pos.shape[0])
    transition_frames = max(1, int(round(float(transition_seconds) * fps)))

    result = {
        key: _extend_time_aligned(key, value, original_frames, transition_frames, transition_frames)
        for key, value in motion.items()
    }

    out_dof = np.asarray(result["dof_pos"], dtype=np.float64).copy()
    src_first_upper = dof_pos[0, UPPER_BODY_SLICE].copy()
    src_last_upper = dof_pos[-1, UPPER_BODY_SLICE].copy()

    intro_weights = np.arange(transition_frames, dtype=np.float64) / float(transition_frames)
    outro_weights = (np.arange(transition_frames, dtype=np.float64) + 1.0) / float(transition_frames)

    out_dof[:transition_frames, UPPER_BODY_SLICE] = _blend(
        ref_upper_body,
        src_first_upper,
        intro_weights,
    )
    out_dof[-transition_frames:, UPPER_BODY_SLICE] = _blend(
        src_last_upper,
        ref_upper_body,
        outro_weights,
    )

    result["dof_pos"] = out_dof
    result["fps"] = fps
    return result


def process_file(
    pkl_path: Path,
    input_dir: Path,
    output_dir: Path | None,
    ref_upper_body: np.ndarray,
    transition_seconds: float,
    in_place: bool,
    overwrite: bool,
) -> tuple[Path, int, int, int]:
    motion = joblib.load(pkl_path)
    if not isinstance(motion, dict):
        raise TypeError(f"expected a motion dict, got {type(motion).__name__}")

    source_frames = int(np.asarray(motion["dof_pos"]).shape[0])
    out_motion = add_upper_body_ref_intro_outro(
        motion,
        ref_upper_body=ref_upper_body,
        transition_seconds=transition_seconds,
    )
    output_frames = int(np.asarray(out_motion["dof_pos"]).shape[0])
    transition_frames = int(round(float(transition_seconds) * float(motion["fps"])))

    if in_place:
        output_path = pkl_path
    else:
        if output_dir is None:
            raise ValueError("--output-dir is required unless --in-place is set")
        output_path = output_dir / pkl_path.relative_to(input_dir)

    if output_path.exists() and output_path != pkl_path and not overwrite:
        raise FileExistsError(f"output exists, pass --overwrite to replace: {output_path}")

    _dump_atomic(out_motion, output_path)
    return output_path, source_frames, output_frames, transition_frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--transition-seconds", type=float, default=0.5)
    parser.add_argument("--in-place", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir: Path = args.input_dir
    reference: Path = args.reference

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if not reference.is_file():
        raise FileNotFoundError(f"Reference file does not exist: {reference}")
    if args.transition_seconds <= 0.0:
        raise ValueError(f"--transition-seconds must be positive, got {args.transition_seconds}")
    if not args.in_place and args.output_dir is None:
        raise ValueError("--output-dir is required unless --in-place is set")

    ref_motion = joblib.load(reference)
    if not isinstance(ref_motion, dict):
        raise TypeError(f"expected reference motion dict, got {type(ref_motion).__name__}")
    ref_dof = np.asarray(ref_motion["dof_pos"], dtype=np.float64)
    ref_upper_body = ref_dof[0, UPPER_BODY_SLICE].copy()

    pkl_files = sorted(input_dir.rglob("*.pkl"))
    for idx, pkl_path in enumerate(pkl_files, start=1):
        output_path, source_frames, output_frames, transition_frames = process_file(
            pkl_path=pkl_path,
            input_dir=input_dir,
            output_dir=args.output_dir,
            ref_upper_body=ref_upper_body,
            transition_seconds=float(args.transition_seconds),
            in_place=bool(args.in_place),
            overwrite=bool(args.overwrite),
        )
        print(
            f"[{idx}/{len(pkl_files)}] {pkl_path.relative_to(input_dir)}: "
            f"{source_frames} -> {output_frames} frames "
            f"(intro={transition_frames}, outro={transition_frames}) "
            f"({output_path})"
        )

    print(f"[DONE] Processed {len(pkl_files)} PKL files.")


if __name__ == "__main__":
    main()
