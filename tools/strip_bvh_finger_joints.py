#!/usr/bin/env python3
"""Strip finger joint subtrees from BVH files.

Finger joints are removed from the HIERARCHY section and their channel values
are dropped from every MOTION frame. When a hand becomes a leaf after stripping,
the script adds a hand End Site derived from the original finger-tip geometry
instead of inventing a wrist/forearm endpoint.
"""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence


DEFAULT_INPUT_DIR = Path("zhutengjie_exported")
DEFAULT_PATTERN = r"(?i)(thumb|index|middle|ring|pinky|little|finger)"
DEFAULT_HAND_JOINTS = ("LeftHand", "RightHand")

ROOT_JOINT_RE = re.compile(r"^(ROOT|JOINT)\s+(\S+)$", re.IGNORECASE)
OFFSET_RE = re.compile(
    r"^OFFSET\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)$",
    re.IGNORECASE,
)
CHANNELS_RE = re.compile(r"^CHANNELS\s+(\d+)\s+(.+)$", re.IGNORECASE)

Vec3 = tuple[float, float, float]


@dataclass
class BvhNode:
    kind: str
    name: str
    offset: Vec3 | None = None
    channels: tuple[str, ...] = ()
    children: list["BvhNode"] = field(default_factory=list)


@dataclass(frozen=True)
class Endpoint:
    offset: Vec3
    path: tuple[str, ...]


@dataclass(frozen=True)
class StripResult:
    path: Path
    output_path: Path
    frames: int
    original_channels: int
    kept_channels: int
    removed_joints: tuple[str, ...]
    added_end_sites: tuple[str, ...]
    changed: bool


def _detect_newline(text: str) -> str:
    if "\r\n" in text:
        return "\r\n"
    if "\r" in text:
        return "\r"
    return "\n"


def _read_text(path: Path) -> tuple[list[str], str, bool]:
    with path.open("r", encoding="utf-8", newline="") as f:
        text = f.read()
    return text.splitlines(), _detect_newline(text), text.endswith(("\n", "\r"))


def _write_text_atomic(
    path: Path, lines: Iterable[str], newline: str, final_newline: bool
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    text = newline.join(lines)
    if final_newline:
        text += newline
    try:
        with tmp_path.open("w", encoding="utf-8", newline="") as f:
            f.write(text)
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _find_motion_index(lines: list[str], path: Path) -> int:
    for idx, line in enumerate(lines):
        if line.strip().upper() == "MOTION":
            return idx
    raise ValueError(f"{path}: missing MOTION section")


def _parse_vec3(match: re.Match[str]) -> Vec3:
    return (float(match.group(1)), float(match.group(2)), float(match.group(3)))


def _expect_open_brace(lines: list[str], index: int, path: Path) -> int:
    if index >= len(lines) or lines[index].strip() != "{":
        raise ValueError(f"{path}: expected '{{' near hierarchy line {index + 1}")
    return index + 1


def _parse_node(lines: list[str], index: int, path: Path) -> tuple[BvhNode, int]:
    if index >= len(lines):
        raise ValueError(f"{path}: unexpected end of hierarchy")

    header = lines[index].strip()
    if header.lower() == "end site":
        node = BvhNode(kind="END", name="End Site")
        index += 1
    else:
        match = ROOT_JOINT_RE.match(header)
        if not match:
            raise ValueError(
                f"{path}: expected ROOT, JOINT, or End Site near hierarchy line {index + 1}"
            )
        node = BvhNode(kind=match.group(1).upper(), name=match.group(2))
        index += 1

    index = _expect_open_brace(lines, index, path)
    while index < len(lines):
        stripped = lines[index].strip()
        if not stripped:
            index += 1
            continue
        if stripped == "}":
            return node, index + 1

        offset_match = OFFSET_RE.match(stripped)
        if offset_match:
            node.offset = _parse_vec3(offset_match)
            index += 1
            continue

        channels_match = CHANNELS_RE.match(stripped)
        if channels_match:
            declared = int(channels_match.group(1))
            channels = tuple(channels_match.group(2).split())
            if declared != len(channels):
                raise ValueError(
                    f"{path}: CHANNELS declares {declared} values but lists "
                    f"{len(channels)} near hierarchy line {index + 1}"
                )
            node.channels = channels
            index += 1
            continue

        child, index = _parse_node(lines, index, path)
        node.children.append(child)

    raise ValueError(f"{path}: unterminated hierarchy node {node.name}")


def _parse_hierarchy(hierarchy_lines: list[str], path: Path) -> BvhNode:
    if not hierarchy_lines or hierarchy_lines[0].strip().upper() != "HIERARCHY":
        raise ValueError(f"{path}: missing HIERARCHY header")
    root, index = _parse_node(hierarchy_lines, 1, path)
    trailing = [line for line in hierarchy_lines[index:] if line.strip()]
    if trailing:
        raise ValueError(f"{path}: unexpected trailing hierarchy lines after root")
    if root.kind != "ROOT":
        raise ValueError(f"{path}: hierarchy root must be ROOT, got {root.kind}")
    return root


def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _mean_vec3(values: Sequence[Vec3]) -> Vec3:
    count = len(values)
    return (
        sum(value[0] for value in values) / count,
        sum(value[1] for value in values) / count,
        sum(value[2] for value in values) / count,
    )


def _collect_endpoint_offsets(
    node: BvhNode,
    prefix: Vec3 = (0.0, 0.0, 0.0),
    path: tuple[str, ...] = (),
) -> list[Endpoint]:
    current = _add(prefix, node.offset or (0.0, 0.0, 0.0))
    current_path = (*path, node.name)
    if node.kind == "END" or not node.children:
        return [Endpoint(offset=current, path=current_path)]

    endpoints: list[Endpoint] = []
    for child in node.children:
        endpoints.extend(_collect_endpoint_offsets(child, current, current_path))
    return endpoints


def _choose_hand_end_offset(endpoints: Sequence[Endpoint], mode: str) -> Vec3 | None:
    if mode == "none" or not endpoints:
        return None

    selected = list(endpoints)
    if mode == "middle":
        middle = [
            endpoint
            for endpoint in endpoints
            if any("middle" in name.lower() for name in endpoint.path)
        ]
        if middle:
            selected = middle

    return _mean_vec3([endpoint.offset for endpoint in selected])


def _collect_channel_mask_and_removed(
    node: BvhNode,
    remove_re: re.Pattern[str],
    ancestor_removed: bool = False,
) -> tuple[list[bool], list[str]]:
    remove_here = ancestor_removed or (
        node.kind == "JOINT" and remove_re.search(node.name) is not None
    )
    keep_mask: list[bool] = []
    removed: list[str] = []

    if node.kind in {"ROOT", "JOINT"}:
        keep_mask.extend([not remove_here] * len(node.channels))
        if remove_here:
            removed.append(node.name)

    for child in node.children:
        child_mask, child_removed = _collect_channel_mask_and_removed(
            child, remove_re, remove_here
        )
        keep_mask.extend(child_mask)
        removed.extend(child_removed)

    return keep_mask, removed


def _copy_without_fingers(
    node: BvhNode,
    remove_re: re.Pattern[str],
    hand_joints: set[str],
    hand_end_mode: str,
    added_end_sites: list[str],
) -> BvhNode | None:
    if node.kind == "JOINT" and remove_re.search(node.name):
        return None

    copied = BvhNode(
        kind=node.kind,
        name=node.name,
        offset=node.offset,
        channels=node.channels,
    )

    removed_child_endpoints: list[Endpoint] = []
    for child in node.children:
        if child.kind == "JOINT" and remove_re.search(child.name):
            removed_child_endpoints.extend(_collect_endpoint_offsets(child))
            continue

        copied_child = _copy_without_fingers(
            child, remove_re, hand_joints, hand_end_mode, added_end_sites
        )
        if copied_child is not None:
            copied.children.append(copied_child)

    if node.name in hand_joints and not copied.children and removed_child_endpoints:
        end_offset = _choose_hand_end_offset(removed_child_endpoints, hand_end_mode)
        if end_offset is not None:
            copied.children.append(BvhNode(kind="END", name="End Site", offset=end_offset))
            added_end_sites.append(node.name)

    return copied


def _format_float(value: float) -> str:
    if abs(value) < 0.0000005:
        value = 0.0
    return f"{value:.6f}"


def _format_offset(offset: Vec3 | None) -> str:
    value = offset or (0.0, 0.0, 0.0)
    return " ".join(_format_float(component) for component in value)


def _render_node(node: BvhNode, level: int = 0) -> list[str]:
    indent = "    " * level
    body_indent = "    " * (level + 1)

    if node.kind == "END":
        lines = [f"{indent}End Site", f"{indent}{{"]
        lines.append(f"{body_indent}OFFSET {_format_offset(node.offset)}")
        lines.append(f"{indent}}}")
        return lines

    lines = [f"{indent}{node.kind} {node.name}", f"{indent}{{"]
    lines.append(f"{body_indent}OFFSET {_format_offset(node.offset)}")
    if node.channels:
        lines.append(
            f"{body_indent}CHANNELS {len(node.channels)} {' '.join(node.channels)}"
        )
    for child in node.children:
        lines.extend(_render_node(child, level + 1))
    lines.append(f"{indent}}}")
    return lines


def _render_hierarchy(root: BvhNode) -> list[str]:
    return ["HIERARCHY", *_render_node(root)]


def _is_motion_header(line: str) -> bool:
    stripped = line.strip()
    return (
        not stripped
        or stripped.upper() == "MOTION"
        or stripped.startswith("Frames:")
        or stripped.startswith("Frame Time:")
    )


def _trim_motion_lines(
    motion_lines: list[str],
    keep_mask: list[bool],
    path: Path,
) -> tuple[list[str], int]:
    original_channels = len(keep_mask)
    keep_indices = [idx for idx, keep in enumerate(keep_mask) if keep]
    trimmed_lines: list[str] = []
    frames = 0

    for line in motion_lines:
        if _is_motion_header(line):
            trimmed_lines.append(line)
            continue

        values = line.split()
        if len(values) != original_channels:
            raise ValueError(
                f"{path}: motion frame {frames} has {len(values)} values, "
                f"but hierarchy defines {original_channels} channels"
            )
        trimmed_lines.append(" ".join(values[idx] for idx in keep_indices))
        frames += 1

    return trimmed_lines, frames


def _destination_for(path: Path, input_dir: Path, output_dir: Path | None) -> Path:
    if output_dir is None:
        return path
    try:
        relative = path.relative_to(input_dir)
    except ValueError:
        relative = Path(path.name)
    return output_dir / relative


def strip_bvh_file(
    path: Path,
    remove_re: re.Pattern[str],
    dry_run: bool,
    *,
    input_dir: Path,
    output_dir: Path | None,
    hand_joints: set[str],
    hand_end_mode: str,
) -> StripResult:
    lines, newline, final_newline = _read_text(path)
    motion_idx = _find_motion_index(lines, path)
    hierarchy_lines = lines[:motion_idx]
    motion_lines = lines[motion_idx:]

    root = _parse_hierarchy(hierarchy_lines, path)
    keep_mask, removed_joints = _collect_channel_mask_and_removed(root, remove_re)
    added_end_sites: list[str] = []
    new_root = _copy_without_fingers(
        root, remove_re, hand_joints, hand_end_mode, added_end_sites
    )
    if new_root is None:
        raise ValueError(f"{path}: cannot remove hierarchy root")

    new_motion, frames = _trim_motion_lines(motion_lines, keep_mask, path)
    changed = bool(removed_joints)
    output_path = _destination_for(path, input_dir, output_dir)

    if changed and not dry_run:
        _write_text_atomic(
            output_path,
            [*_render_hierarchy(new_root), *new_motion],
            newline,
            final_newline,
        )

    return StripResult(
        path=path,
        output_path=output_path,
        frames=frames,
        original_channels=len(keep_mask),
        kept_channels=sum(1 for keep in keep_mask if keep),
        removed_joints=tuple(removed_joints),
        added_end_sites=tuple(added_end_sites),
        changed=changed,
    )


def iter_bvh_files(input_dir: Path, pattern: str) -> list[Path]:
    return sorted(path for path in input_dir.glob(pattern) if path.is_file())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing BVH files. Default: {DEFAULT_INPUT_DIR}",
    )
    parser.add_argument(
        "--glob",
        default="*.bvh",
        help="Glob pattern inside --input-dir. Default: *.bvh",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Write stripped BVH files here instead of modifying input files in place.",
    )
    parser.add_argument(
        "--joint-pattern",
        default=DEFAULT_PATTERN,
        help=f"Regex for joints to remove. Default: {DEFAULT_PATTERN}",
    )
    parser.add_argument(
        "--hand-joints",
        nargs="*",
        default=list(DEFAULT_HAND_JOINTS),
        help="Hand joints that should receive a derived End Site after stripping.",
    )
    parser.add_argument(
        "--hand-end-mode",
        choices=("middle", "mean", "none"),
        default="middle",
        help=(
            "How to derive the hand End Site from removed finger endpoints. "
            "Default: middle."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be changed without writing files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir
    if not input_dir.exists():
        raise FileNotFoundError(f"input directory not found: {input_dir}")

    remove_re = re.compile(args.joint_pattern)
    hand_joints = set(args.hand_joints)
    bvh_files = iter_bvh_files(input_dir, args.glob)
    if not bvh_files:
        raise FileNotFoundError(f"no BVH files matched {input_dir / args.glob}")

    total_changed = 0
    for path in bvh_files:
        result = strip_bvh_file(
            path,
            remove_re,
            args.dry_run,
            input_dir=input_dir,
            output_dir=args.output_dir,
            hand_joints=hand_joints,
            hand_end_mode=args.hand_end_mode,
        )
        if result.changed:
            total_changed += 1
        removed_channels = result.original_channels - result.kept_channels
        action = "would strip" if args.dry_run else "stripped"
        if not result.changed:
            action = "unchanged"

        destination = ""
        if result.output_path != result.path:
            destination = f" -> {result.output_path}"
        print(
            f"{action}: {result.path}{destination} | frames={result.frames} "
            f"channels={result.original_channels}->{result.kept_channels} "
            f"removed_joints={len(result.removed_joints)} "
            f"removed_channels={removed_channels} "
            f"added_end_sites={','.join(result.added_end_sites) or '-'}"
        )

    mode = "dry-run" if args.dry_run else ("copy" if args.output_dir else "in-place")
    print(f"done ({mode}): {total_changed}/{len(bvh_files)} files changed")


if __name__ == "__main__":
    main()
