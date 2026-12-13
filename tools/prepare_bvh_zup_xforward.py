#!/usr/bin/env python3
"""Prepare BVH files for a Z-up, +X-forward coordinate system.

The input convention defaults to right-handed, +Y-up and +Z-forward, matching
the BVH skeletons in this repository. Each BVH is converted to right-handed,
+Z-up and +X-forward using

    (x, y, z) -> (z, x, y)

Use ``--source-forward=-z`` for input whose anatomical forward direction is
actually -Z; that convention uses ``(x, y, z) -> (-z, -x, y)`` instead.

Finger joint subtrees and their MOTION channels are removed at the same time.
LeftHand and RightHand are retained and, by default, receive an End Site based
on the removed middle-finger endpoint.

The coordinate conversion is an exact signed axis permutation. Rotation
channels are therefore renamed and sign-adjusted directly; no Euler
decomposition or motion resampling is performed.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

try:
    from .strip_bvh_finger_joints import (
        BvhNode,
        _collect_channel_mask_and_removed,
        _copy_without_fingers,
        _destination_for,
        _find_motion_index,
        _parse_hierarchy,
        _read_text,
        _render_hierarchy,
        _write_text_atomic,
    )
except ImportError:
    # Support direct execution: python tools/prepare_bvh_zup_xforward.py
    from strip_bvh_finger_joints import (
        BvhNode,
        _collect_channel_mask_and_removed,
        _copy_without_fingers,
        _destination_for,
        _find_motion_index,
        _parse_hierarchy,
        _read_text,
        _render_hierarchy,
        _write_text_atomic,
    )


DEFAULT_PATTERN = r"(?i)(thumb|index|middle|ring|pinky|little|finger)"
DEFAULT_HAND_JOINTS = ("LeftHand", "RightHand")

# Both conversions preserve handedness and map source +Y to target +Z.
# Repository BVHs use +X left, +Y up, +Z forward, so the default mapping is:
#   +X (left)    -> +Y (left)
#   +Y (up)      -> +Z (up)
#   +Z (forward) -> +X (forward)
AXIS_MAPS: dict[str, dict[str, tuple[str, int]]] = {
    "+z": {
        "X": ("Y", 1),
        "Y": ("Z", 1),
        "Z": ("X", 1),
    },
    "-z": {
        "X": ("Y", -1),
        "Y": ("Z", 1),
        "Z": ("X", -1),
    },
}
CHANNEL_RE = re.compile(r"^([XYZ])(position|rotation)$", re.IGNORECASE)

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class PrepareResult:
    path: Path
    output_path: Path
    frames: int
    original_channels: int
    kept_channels: int
    removed_joints: tuple[str, ...]
    added_end_sites: tuple[str, ...]


def convert_vector(vector: Vec3, source_forward: str = "+z") -> Vec3:
    """Convert a +Y-up vector to +Z-up/+X-forward coordinates."""

    x, y, z = vector
    if source_forward == "+z":
        return (z, x, y)
    if source_forward == "-z":
        return (-z, -x, y)
    raise ValueError(f"unsupported source forward direction: {source_forward}")


def _convert_channel(
    channel: str,
    path: Path,
    node_name: str,
    axis_map: dict[str, tuple[str, int]],
) -> tuple[str, int]:
    match = CHANNEL_RE.fullmatch(channel)
    if match is None:
        raise ValueError(
            f"{path}: unsupported BVH channel {channel!r} on joint {node_name!r}"
        )

    source_axis = match.group(1).upper()
    suffix = match.group(2).lower()
    target_axis, sign = axis_map[source_axis]
    return f"{target_axis}{suffix}", sign


def _convert_hierarchy_axes(
    node: BvhNode,
    path: Path,
    channel_signs: list[int],
    source_forward: str,
) -> None:
    """Convert offsets and channels in BVH traversal/channel order."""

    if node.offset is not None:
        node.offset = convert_vector(node.offset, source_forward)

    axis_map = AXIS_MAPS[source_forward]
    converted_channels: list[str] = []
    for channel in node.channels:
        converted_channel, sign = _convert_channel(
            channel, path, node.name, axis_map
        )
        converted_channels.append(converted_channel)
        channel_signs.append(sign)
    node.channels = tuple(converted_channels)

    for child in node.children:
        _convert_hierarchy_axes(child, path, channel_signs, source_forward)


def _negate_number_text(value: str) -> str:
    """Negate a numeric token without changing its precision or exponent text."""

    if value.startswith("-"):
        return value[1:]
    if value.startswith("+"):
        return f"-{value[1:]}"
    return f"-{value}"


def _is_motion_header(line: str) -> bool:
    stripped = line.strip().upper()
    return (
        not stripped
        or stripped == "MOTION"
        or stripped.startswith("FRAMES:")
        or stripped.startswith("FRAME TIME:")
    )


def _convert_and_trim_motion(
    motion_lines: list[str],
    channel_signs: list[int],
    keep_mask: list[bool],
    path: Path,
) -> tuple[list[str], int]:
    if len(channel_signs) != len(keep_mask):
        raise ValueError(
            f"{path}: internal channel mismatch: signs={len(channel_signs)}, "
            f"mask={len(keep_mask)}"
        )

    output_lines: list[str] = []
    frames = 0
    for line in motion_lines:
        if _is_motion_header(line):
            output_lines.append(line)
            continue

        values = line.split()
        if len(values) != len(channel_signs):
            raise ValueError(
                f"{path}: motion frame {frames} has {len(values)} values, "
                f"but hierarchy defines {len(channel_signs)} channels"
            )

        converted_values = (
            value if sign > 0 else _negate_number_text(value)
            for value, sign in zip(values, channel_signs)
        )
        output_lines.append(
            " ".join(
                value
                for value, keep in zip(converted_values, keep_mask)
                if keep
            )
        )
        frames += 1

    return output_lines, frames


def prepare_bvh_file(
    path: Path,
    remove_re: re.Pattern[str],
    dry_run: bool,
    *,
    input_dir: Path,
    output_dir: Path | None,
    hand_joints: set[str],
    hand_end_mode: str,
    source_forward: str = "+z",
) -> PrepareResult:
    lines, newline, final_newline = _read_text(path)
    motion_idx = _find_motion_index(lines, path)
    root = _parse_hierarchy(lines[:motion_idx], path)

    # Build this mask before pruning. It matches the original MOTION layout.
    keep_mask, removed_joints = _collect_channel_mask_and_removed(root, remove_re)

    channel_signs: list[int] = []
    _convert_hierarchy_axes(root, path, channel_signs, source_forward)

    added_end_sites: list[str] = []
    prepared_root = _copy_without_fingers(
        root,
        remove_re,
        hand_joints,
        hand_end_mode,
        added_end_sites,
    )
    if prepared_root is None:
        raise ValueError(f"{path}: cannot remove hierarchy root")

    converted_motion, frames = _convert_and_trim_motion(
        lines[motion_idx:], channel_signs, keep_mask, path
    )
    output_path = _destination_for(path, input_dir, output_dir)

    if not dry_run:
        _write_text_atomic(
            output_path,
            [*_render_hierarchy(prepared_root), *converted_motion],
            newline,
            final_newline,
        )

    return PrepareResult(
        path=path,
        output_path=output_path,
        frames=frames,
        original_channels=len(keep_mask),
        kept_channels=sum(keep_mask),
        removed_joints=tuple(removed_joints),
        added_end_sites=tuple(added_end_sites),
    )


def iter_bvh_files(input_dir: Path, pattern: str) -> list[Path]:
    return sorted(path for path in input_dir.glob(pattern) if path.is_file())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing input BVH files.",
    )
    parser.add_argument(
        "--glob",
        default="*.bvh",
        help="Glob inside --input-dir; use '**/*.bvh' recursively. Default: *.bvh",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Write results here. If omitted, input files are replaced atomically.",
    )
    parser.add_argument(
        "--source-forward",
        choices=("+z", "-z"),
        default="+z",
        help=(
            "Anatomical forward axis of the input skeleton. Repository BVHs use "
            "+z. Default: +z"
        ),
    )
    parser.add_argument(
        "--joint-pattern",
        default=DEFAULT_PATTERN,
        help=f"Regex selecting finger subtree roots. Default: {DEFAULT_PATTERN}",
    )
    parser.add_argument(
        "--hand-joints",
        nargs="*",
        default=list(DEFAULT_HAND_JOINTS),
        help="Retained hand joints that may receive a derived End Site.",
    )
    parser.add_argument(
        "--hand-end-mode",
        choices=("middle", "mean", "none"),
        default="middle",
        help="Derive hand End Sites from middle finger, all fingertips, or none.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and report changes without writing files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir
    if not input_dir.is_dir():
        raise NotADirectoryError(f"input directory not found: {input_dir}")

    remove_re = re.compile(args.joint_pattern)
    bvh_files = iter_bvh_files(input_dir, args.glob)
    if not bvh_files:
        raise FileNotFoundError(f"no BVH files matched {input_dir / args.glob}")

    for path in bvh_files:
        result = prepare_bvh_file(
            path,
            remove_re,
            args.dry_run,
            input_dir=input_dir,
            output_dir=args.output_dir,
            hand_joints=set(args.hand_joints),
            hand_end_mode=args.hand_end_mode,
            source_forward=args.source_forward,
        )
        action = "would prepare" if args.dry_run else "prepared"
        destination = (
            f" -> {result.output_path}" if result.output_path != result.path else ""
        )
        print(
            f"{action}: {result.path}{destination} | frames={result.frames} "
            f"channels={result.original_channels}->{result.kept_channels} "
            f"removed_joints={len(result.removed_joints)} "
            f"added_end_sites={','.join(result.added_end_sites) or '-'}"
        )

    mode = "dry-run" if args.dry_run else ("copy" if args.output_dir else "in-place")
    print(
        f"done ({mode}): {len(bvh_files)} file(s), "
        f"Y-up/{args.source_forward.upper()}-forward -> Z-up/+X-forward"
    )


if __name__ == "__main__":
    main()
