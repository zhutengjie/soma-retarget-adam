# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render every BVH motion on up/down stairs and up/down slopes."""

from __future__ import annotations

import argparse
import copy
import os
import pathlib
import sys

import warp as wp

import soma_retargeter.utils.io_utils as io_utils
from soma_retargeter.terrain import terrain_from_config

try:
    from app.render_bvh_offline import _motion_files, _render_motion, _retarget
except ModuleNotFoundError as exc:
    if exc.name != "app":
        raise
    from render_bvh_offline import _motion_files, _render_motion, _retarget


_EXPECTED_VARIANTS = ("up_stairs", "down_stairs", "up_slope", "down_slope")


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Render complete BVH motions on four terrain variants."
    )
    parser.add_argument(
        "--config",
        default="./assets/four_terrain_bvh_render_config.json",
        help="JSON config containing terrain_variants.",
    )
    parser.add_argument(
        "--bvh",
        default=None,
        help="One BVH file or directory. Defaults to config.import_folder.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="MP4 output directory. Defaults to config.offline_render_output_folder.",
    )
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument(
        "--device", default=None, help="Warp device, for example cuda:0 or cpu."
    )
    parser.add_argument(
        "--gl-backend",
        choices=("glfw", "egl", "osmesa"),
        default=None,
        help="MuJoCo OpenGL backend.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    base_config = io_utils.load_json(pathlib.Path(args.config).expanduser())
    variants = base_config.get("terrain_variants")
    if not isinstance(variants, dict):
        raise ValueError("[ERROR]: Config must contain a terrain_variants object.")
    missing = [name for name in _EXPECTED_VARIANTS if name not in variants]
    if missing:
        raise ValueError(f"[ERROR]: Missing terrain variants: {missing}")

    gl_backend = args.gl_backend or base_config.get("offline_render_gl_backend")
    if gl_backend is None and sys.platform.startswith("linux"):
        gl_backend = "osmesa"
    if gl_backend is not None:
        os.environ["MUJOCO_GL"] = str(gl_backend)

    input_root, files = _motion_files(
        pathlib.Path(args.bvh or base_config["import_folder"])
    )
    output_dir = pathlib.Path(
        args.output_dir
        or base_config.get(
            "offline_render_output_folder", "assets/video/walk_four_terrains"
        )
    ).expanduser()
    width = int(args.width or base_config.get("offline_render_width", 1280))
    height = int(args.height or base_config.get("offline_render_height", 720))
    if width <= 0 or height <= 0 or width % 2 != 0 or height % 2 != 0:
        raise ValueError(
            "[ERROR]: Render width and height must be positive even numbers."
        )

    execution_mode = str(base_config.get("execution_mode", "gpu_parallel")).lower()
    device = str(args.device or base_config.get("runtime_device", "cuda"))
    if args.device is None and execution_mode == "cpu_serial":
        device = "cpu"

    total_videos = len(files) * len(_EXPECTED_VARIANTS)
    print(
        f"[INFO]: Rendering {len(files)} BVH motion(s) on four terrains "
        f"({total_videos} complete MP4 files) using [{device}]."
    )
    video_index = 0
    with wp.ScopedDevice(device):
        for variant_name in _EXPECTED_VARIANTS:
            config = copy.deepcopy(base_config)
            config["terrain"] = copy.deepcopy(variants[variant_name])
            terrain = terrain_from_config(
                config,
                default_visual_offset=(0.0, 0.0, 0.0),
            )
            for path in files:
                video_index += 1
                relative_path = path.relative_to(input_root)
                output_path = (
                    output_dir
                    / relative_path.parent
                    / f"{relative_path.stem}__{variant_name}.mp4"
                )
                print(
                    f"[INFO]: [{video_index}/{total_videos}] "
                    f"{relative_path.as_posix()} -> {variant_name}"
                )
                pipeline, buffer = _retarget(path, config, terrain)
                rendered_frames = _render_motion(
                    pipeline,
                    buffer,
                    terrain,
                    config,
                    output_path,
                    width,
                    height,
                )
                print(
                    f"[INFO]: Saved complete {rendered_frames}-frame video: "
                    f"{output_path.resolve()}"
                )


if __name__ == "__main__":
    main()
