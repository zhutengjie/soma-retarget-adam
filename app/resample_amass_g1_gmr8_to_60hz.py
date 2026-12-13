#!/usr/bin/env python3
"""Resample every AMASS_g1_GMR8 motion PKL to exactly 60 Hz."""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __package__:
    from .resample_motion_pkl_fps import resample_file
else:
    from resample_motion_pkl_fps import resample_file


TARGET_FPS = 60.0
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "TWIST2_full" / "AMASS_g1_GMR8"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "TWIST2_full" / "AMASS_g1_GMR8_60hz"


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _process_one(
    task: tuple[Path, Path, Path, bool, bool],
) -> tuple[str, Path, int, int, float, str | None]:
    pkl_path, input_dir, output_dir, overwrite, skip_existing = task
    output_path = output_dir / pkl_path.relative_to(input_dir)

    if skip_existing and output_path.exists():
        return "skipped", output_path, 0, 0, 0.0, None

    started = time.monotonic()
    try:
        output_path, source_frames, target_frames = resample_file(
            pkl_path=pkl_path,
            input_dir=input_dir,
            output_dir=output_dir,
            target_fps=TARGET_FPS,
            in_place=False,
            overwrite=overwrite,
        )
    except Exception as exc:  # Report all bad files instead of losing the batch.
        return (
            "failed",
            pkl_path,
            0,
            0,
            time.monotonic() - started,
            f"{type(exc).__name__}: {exc}",
        )

    return (
        "written",
        output_path,
        source_frames,
        target_frames,
        time.monotonic() - started,
        None,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Input directory (default: {DEFAULT_INPUT_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Number of worker processes (default: up to 8).",
    )
    collision_group = parser.add_mutually_exclusive_group()
    collision_group.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace output PKLs that already exist.",
    )
    collision_group.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip existing output PKLs, useful when resuming an interrupted run.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Print progress after this many processed files (default: 100).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if args.workers < 1:
        raise ValueError(f"--workers must be at least 1, got {args.workers}")
    if args.progress_every < 1:
        raise ValueError(
            f"--progress-every must be at least 1, got {args.progress_every}"
        )
    if output_dir == input_dir or _is_relative_to(output_dir, input_dir):
        raise ValueError("--output-dir must not be the input directory or inside it")

    pkl_files = sorted(input_dir.rglob("*.pkl"))
    if not pkl_files:
        print(f"[DONE] No PKL files found under {input_dir}")
        return

    if not args.overwrite and not args.skip_existing:
        collisions = [
            output_dir / path.relative_to(input_dir)
            for path in pkl_files
            if (output_dir / path.relative_to(input_dir)).exists()
        ]
        if collisions:
            raise FileExistsError(
                f"{len(collisions)} output file(s) already exist; use --overwrite "
                f"or --skip-existing. First collision: {collisions[0]}"
            )

    print(f"[INFO] Input:  {input_dir}")
    print(f"[INFO] Output: {output_dir}")
    print(f"[INFO] Files: {len(pkl_files)}, target: {TARGET_FPS:g} Hz")

    tasks = [
        (
            path,
            input_dir,
            output_dir,
            bool(args.overwrite),
            bool(args.skip_existing),
        )
        for path in pkl_files
    ]
    written = 0
    skipped = 0
    failures: list[tuple[Path, str]] = []
    started = time.monotonic()

    if args.workers == 1:
        results = map(_process_one, tasks)
    else:
        executor = ProcessPoolExecutor(max_workers=args.workers)
        results = executor.map(_process_one, tasks, chunksize=8)

    try:
        for index, result in enumerate(results, start=1):
            status, path, source_frames, target_frames, _, error = result
            if status == "written":
                written += 1
            elif status == "skipped":
                skipped += 1
            else:
                failures.append((path, error or "unknown error"))
                print(f"[ERROR] {path}: {error}", file=sys.stderr)

            if index % args.progress_every == 0 or index == len(tasks):
                elapsed = time.monotonic() - started
                print(
                    f"[{index}/{len(tasks)}] written={written}, skipped={skipped}, "
                    f"failed={len(failures)}, elapsed={elapsed:.1f}s"
                )
    finally:
        if args.workers != 1:
            executor.shutdown()

    elapsed = time.monotonic() - started
    print(
        f"[DONE] 60 Hz conversion finished in {elapsed:.1f}s: "
        f"written={written}, skipped={skipped}, failed={len(failures)}"
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
