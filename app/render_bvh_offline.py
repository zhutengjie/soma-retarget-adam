# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retarget BVH motions and render the robot/terrain scene to MP4 files."""

from __future__ import annotations

import argparse
import math
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import warp as wp
from tqdm import trange

import soma_retargeter.assets.bvh as bvh_utils
import soma_retargeter.pipelines.newton_pipeline as newton_pipeline
import soma_retargeter.utils.io_utils as io_utils
from soma_retargeter.terrain import terrain_from_config
from soma_retargeter.utils.space_conversion_utils import (
    SpaceConverter,
    get_facing_direction_type_from_str,
)


_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_ROBOT_MJCF_MAP = {
    "unitree_g1": _REPO_ROOT / "assets/robot/unitree_g1/g1_mocap_29dof.xml",
    "adam_pro": _REPO_ROOT / "assets/robot/adam_pro/adam_pro.xml",
    "kai": _REPO_ROOT / "assets/robot/kai/kai.xml",
}


def _motion_files(path: pathlib.Path) -> tuple[pathlib.Path, list[pathlib.Path]]:
    path = path.expanduser().resolve()
    if path.is_file():
        if path.suffix.lower() != ".bvh":
            raise ValueError(f"[ERROR]: Offline input must be a BVH file, got: {path}")
        return path.parent, [path]
    if not path.is_dir():
        raise FileNotFoundError(f"[ERROR]: BVH input does not exist: {path}")

    files = sorted(
        (
            item
            for item in path.rglob("*")
            if item.is_file() and item.suffix.lower() == ".bvh"
        ),
        key=lambda item: item.relative_to(path).as_posix().casefold(),
    )
    if not files:
        raise FileNotFoundError(f"[ERROR]: No BVH files found below: {path}")
    return path, files


def _single_retarget_target(config: dict) -> str:
    raw_targets = config.get(
        "retarget_targets", config.get("retarget_target", "unitree_g1")
    )
    if isinstance(raw_targets, str):
        targets = [value.strip() for value in raw_targets.split(",") if value.strip()]
    elif isinstance(raw_targets, (list, tuple)):
        targets = [str(value).strip() for value in raw_targets if str(value).strip()]
    else:
        targets = []
    if len(targets) != 1:
        raise ValueError(
            "[ERROR]: Offline rendering currently requires exactly one retarget target; "
            f"configured targets: {targets}"
        )
    return targets[0]


def _retarget(path: pathlib.Path, config: dict, terrain):
    source_type = config.get("retarget_source", "soma")
    skeleton, animation = bvh_utils.load_bvh(path, source_type=source_type)
    pipeline = newton_pipeline.NewtonPipeline(
        skeleton,
        source_type=source_type,
        robot_type=_single_retarget_target(config),
        terrain=terrain,
    )
    converter = SpaceConverter(
        get_facing_direction_type_from_str(
            config.get("retarget_source_facing_direction", "Mujoco")
        )
    )
    pipeline.add_input_motions(
        [animation],
        [converter.transform(wp.transform_identity())],
        True,
    )
    buffers = pipeline.execute()
    if buffers is None or len(buffers) != 1 or buffers[0].num_frames == 0:
        raise RuntimeError(f"[ERROR]: Retargeting produced no frames for: {path}")
    return pipeline, buffers[0]


def _build_render_model(target: str, terrain):
    # Import after MUJOCO_GL has been selected in main().
    import mujoco

    mjcf_path = _ROBOT_MJCF_MAP.get(target)
    if mjcf_path is None:
        raise ValueError(
            f"[ERROR]: Offline renderer has no MJCF for target '{target}'. "
            f"Supported: {list(_ROBOT_MJCF_MAP)}"
        )
    spec = mujoco.MjSpec.from_file(str(mjcf_path))

    floor_geoms = [geom for geom in spec.geoms if geom.name == "floor"]
    floor_height = terrain.base_height if terrain is not None else 0.0
    if floor_geoms:
        floor_geoms[0].pos[2] = floor_height
    else:
        spec.worldbody.add_geom(
            name="offline_floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            pos=[0.0, 0.0, floor_height],
            size=[0.0, 0.0, 0.01],
            rgba=[0.34, 0.38, 0.42, 1.0],
            contype=0,
            conaffinity=0,
        )

    if terrain is not None:
        for name, center, half_extents, yaw in terrain.box_specs():
            spec.worldbody.add_geom(
                name=f"offline_{name}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=center,
                quat=[math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)],
                size=half_extents,
                rgba=[0.42, 0.46, 0.50, 1.0],
                contype=0,
                conaffinity=0,
            )
        for name, vertices, indices in terrain.mesh_specs():
            mesh_name = f"offline_{name}_mesh"
            spec.add_mesh(
                name=mesh_name,
                uservert=np.asarray(vertices, dtype=np.float64).reshape(-1).tolist(),
                userface=np.asarray(indices, dtype=np.int32).reshape(-1).tolist(),
            )
            spec.worldbody.add_geom(
                name=f"offline_{name}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mesh_name,
                rgba=[0.42, 0.46, 0.50, 1.0],
                contype=0,
                conaffinity=0,
            )

    model = spec.compile()
    return mujoco, model, mujoco.MjData(model)


def _camera_from_config(camera, config: dict, root_position: np.ndarray) -> None:
    if bool(config.get("offline_render_camera_follow", True)):
        offset = config.get("offline_render_camera_offset", [4.0, 2.5, 2.2])
        if not isinstance(offset, (list, tuple)) or len(offset) != 3:
            raise ValueError("[ERROR]: offline_render_camera_offset must be [x, y, z].")
        offset = np.asarray(offset, dtype=np.float32)
        if float(np.linalg.norm(offset)) <= 1.0e-6:
            raise ValueError("[ERROR]: offline_render_camera_offset cannot be zero.")
        camera.lookat[:] = root_position
        camera.lookat[2] += float(config.get("offline_render_look_at_height", 0.45))
        horizontal_distance = math.hypot(float(offset[0]), float(offset[1]))
        camera.distance = float(np.linalg.norm(offset))
        camera.azimuth = (
            math.degrees(math.atan2(float(offset[1]), float(offset[0]))) - 90.0
        )
        camera.elevation = -math.degrees(
            math.atan2(float(offset[2]), horizontal_distance)
        )
    else:
        look_at = np.asarray(
            config.get("offline_render_camera_look_at", [0.0, -2.0, 1.0]),
            dtype=np.float32,
        )
        if look_at.shape != (3,):
            raise ValueError(
                "[ERROR]: offline_render_camera_look_at must be [x, y, z]."
            )
        camera.lookat[:] = look_at
        camera.distance = float(config.get("offline_render_camera_distance", 6.0))
        if camera.distance <= 0.0:
            raise ValueError(
                "[ERROR]: offline_render_camera_distance must be positive."
            )
        camera.azimuth = float(config.get("offline_render_camera_azimuth", 135.0))
        camera.elevation = float(config.get("offline_render_camera_elevation", -20.0))


def _video_encoder(output_path: pathlib.Path, fps: float, width: int, height: int):
    if shutil.which("ffmpeg") is None:
        raise FileNotFoundError(
            "[ERROR]: ffmpeg is required for offline MP4 rendering."
        )
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:g}",
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(output_path),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def _render_motion(
    pipeline,
    buffer,
    terrain,
    config: dict,
    output_path: pathlib.Path,
    width: int,
    height: int,
) -> int:
    frame_count = buffer.num_frames
    fps = float(buffer.sample_rate)
    if fps <= 0.0:
        raise ValueError(f"[ERROR]: Invalid animation sample rate: {fps}")

    target = _single_retarget_target(config)
    mujoco, model, data = _build_render_model(target, terrain)
    if model.nq != pipeline.robot_builder.joint_coord_count:
        raise ValueError(
            f"[ERROR]: MuJoCo render model has {model.nq} coordinates; "
            f"Newton retarget model has {pipeline.robot_builder.joint_coord_count}."
        )
    renderer = mujoco.Renderer(model, height=height, width=width)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        encoder = _video_encoder(output_path, fps, width, height)
    except Exception:
        renderer.close()
        raise
    encoder_error = None

    try:
        for frame_index in trange(
            frame_count, desc=f"[INFO] Rendering {output_path.name}"
        ):
            joint_q = np.asarray(buffer.get_data(frame_index), dtype=np.float32)
            if joint_q.size != model.nq:
                raise ValueError(
                    f"[ERROR]: Retargeted frame has {joint_q.size} coordinates; "
                    f"render model expects {model.nq}."
                )
            data.qpos[:3] = joint_q[:3]
            data.qpos[3:7] = joint_q[[6, 3, 4, 5]]
            data.qpos[7:] = joint_q[7:]
            mujoco.mj_forward(model, data)
            _camera_from_config(camera, config, joint_q[:3])
            renderer.update_scene(data, camera=camera)
            if encoder.stdin is None:
                raise RuntimeError("[ERROR]: ffmpeg input pipe is unavailable.")
            encoder.stdin.write(renderer.render().tobytes())
    except BrokenPipeError as exc:
        encoder_error = RuntimeError(
            "[ERROR]: ffmpeg closed while receiving rendered frames."
        )
        encoder_error.__cause__ = exc
    finally:
        renderer.close()
        if encoder.stdin is not None:
            encoder.stdin.close()
        exit_code = encoder.wait()

    if encoder_error is not None:
        raise encoder_error
    if exit_code != 0:
        raise RuntimeError(
            f"[ERROR]: ffmpeg exited with code {exit_code} for: {output_path}"
        )
    return frame_count


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Retarget BVH files and render the G1/stair scene to MP4 without opening a window."
    )
    parser.add_argument(
        "--config",
        default="./assets/downstairs_bvh_to_csv_converter_config.json",
        help="BVH converter JSON config, including the optional terrain object.",
    )
    parser.add_argument(
        "--bvh",
        default=None,
        help="One BVH file or a directory. Defaults to config.import_folder.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="MP4 output directory. Defaults to config.offline_render_output_folder.",
    )
    parser.add_argument(
        "--width", type=int, default=None, help="Output width in pixels."
    )
    parser.add_argument(
        "--height", type=int, default=None, help="Output height in pixels."
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Warp device override, for example cuda:0 or cpu.",
    )
    parser.add_argument(
        "--gl-backend",
        choices=("glfw", "egl", "osmesa"),
        default=None,
        help="MuJoCo OpenGL backend. Linux defaults to config value or osmesa.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config_path = pathlib.Path(args.config).expanduser()
    config = io_utils.load_json(config_path)
    gl_backend = args.gl_backend or config.get("offline_render_gl_backend")
    if gl_backend is None and sys.platform.startswith("linux"):
        gl_backend = "osmesa"
    if gl_backend is not None:
        os.environ["MUJOCO_GL"] = str(gl_backend)
    input_path = pathlib.Path(args.bvh or config["import_folder"])
    input_root, files = _motion_files(input_path)
    output_dir = pathlib.Path(
        args.output_dir
        or config.get("offline_render_output_folder", "assets/video/bvh_offline")
    ).expanduser()
    width = int(args.width or config.get("offline_render_width", 1280))
    height = int(args.height or config.get("offline_render_height", 720))
    if width <= 0 or height <= 0 or width % 2 != 0 or height % 2 != 0:
        raise ValueError(
            "[ERROR]: Offline render width and height must be positive even numbers."
        )
    execution_mode = str(config.get("execution_mode", "gpu_parallel")).strip().lower()
    device = str(args.device or config.get("runtime_device", "cuda")).strip()
    if args.device is None and execution_mode == "cpu_serial":
        device = "cpu"

    print(f"[INFO]: Offline rendering {len(files)} BVH motion(s) on [{device}].")
    with wp.ScopedDevice(device):
        # Offline output contains only the robot, so the terrain shares its coordinates.
        terrain = terrain_from_config(config, default_visual_offset=(0.0, 0.0, 0.0))
        for index, path in enumerate(files, start=1):
            relative_path = path.relative_to(input_root)
            output_path = output_dir / relative_path.with_suffix(".mp4")
            print(
                f"[INFO]: [{index}/{len(files)}] Retargeting {relative_path.as_posix()}"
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
                f"[INFO]: Saved {rendered_frames} frame(s) to: {output_path.resolve()}"
            )


if __name__ == "__main__":
    main()
