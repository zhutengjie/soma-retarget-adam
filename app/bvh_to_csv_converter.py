# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import newton
import subprocess
import sys
import webbrowser

import pathlib
import time
import numpy as np
import warp as wp

import soma_retargeter.utils.math_utils as math_utils
import soma_retargeter.assets.bvh as bvh_utils
import soma_retargeter.assets.csv as csv_utils
import soma_retargeter.assets.pkl as pkl_utils
import soma_retargeter.utils.io_utils as io_utils
import soma_retargeter.pipelines.utils as pipeline_utils
from soma_retargeter.terrain import terrain_from_config

from soma_retargeter.renderers.skeleton_renderer import SkeletonRenderer
from soma_retargeter.renderers.mesh_renderer import SkeletalMeshRenderer
from soma_retargeter.renderers.coordinate_renderer import CoordinateRenderer
from soma_retargeter.animation.skeleton import SkeletonInstance
from soma_retargeter.utils.space_conversion_utils import SpaceConverter, get_facing_direction_type_from_str

from tqdm import trange

_UI_NEWTON_PANEL_WIDTH  = 320
_UI_NEWTON_PANEL_MARGIN = 10
_UI_NEWTON_PANEL_ALPHA  = 0.9
_DEFAULT_COLOR = (235.0 / 255.0, 245.0 / 255.0, 112.0 / 255.0)
_ROBOT_MJCF_MAP = {
    'unitree_g1': "assets/robot/unitree_g1/g1_mocap_29dof.xml",
    'adam_pro':   "assets/robot/adam_pro/adam_pro.xml",
    'kai':        "assets/robot/kai/kai.xml",
}
_CSV_CONFIG_MAP = {
    'unitree_g1': csv_utils.UnitreeG129DOF_CSVConfig,
    'adam_pro':   csv_utils.AdamPro29DOF_CSVConfig,
    'kai':        csv_utils.Kai53DOF_CSVConfig,
}
_IK_ERROR_NORMALIZATION_HEIGHT = {
    'unitree_g1': 1.3,
    'kai': 1.8,
}
_IK_ERROR_FK_BATCH_SIZE = 256
_DEFAULT_RETARGET_UDP_HOST = "127.0.0.1"
_DEFAULT_RETARGET_UDP_PORT = 5005
_DEFAULT_RETARGET_QUEUE_SIZE = 10
_DEFAULT_LOOP_OVERRUN_WARNING_SECONDS = 0.02
_DEFAULT_LOOP_OVERRUN_WARNING_INTERVAL_SECONDS = 1.0


def _resolve_retarget_targets(config: dict):
    """Resolve one or more configured retarget targets."""
    raw_targets = config.get("retarget_targets", config.get("retarget_target", "unitree_g1"))
    if isinstance(raw_targets, str):
        targets = [target.strip() for target in raw_targets.split(",")]
    elif isinstance(raw_targets, (list, tuple)):
        targets = [str(target).strip() for target in raw_targets]
    else:
        raise ValueError(
            f"[ERROR]: Invalid retarget_target(s) value {raw_targets}. "
            "Expected a string or a list of strings.")

    targets = [target for target in targets if target]
    if len(targets) == 0:
        raise ValueError("[ERROR]: No retarget targets configured.")

    unsupported = [target for target in targets if target not in _ROBOT_MJCF_MAP]
    if unsupported:
        raise ValueError(
            f"[ERROR]: Unknown retarget_target(s) {unsupported}. "
            f"Supported: {list(_ROBOT_MJCF_MAP.keys())}")

    return targets


def _resolve_runtime_settings(config: dict, fallback_device: str):
    """Resolve runtime device and execution mode from config."""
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


def _resolve_viewer_robot_offset(config: dict):
    """Resolve fixed robot visualization offset from config."""
    default = [1.0, 0.0, 0.0]
    raw = config.get("viewer_robot_offset", default)
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        print(
            f"[WARNING]: Invalid viewer_robot_offset={raw}. "
            f"Expected [x, y, z], fallback to {default}."
        )
        raw = default
    try:
        return [float(raw[0]), float(raw[1]), float(raw[2])]
    except (TypeError, ValueError):
        print(
            f"[WARNING]: Invalid viewer_robot_offset={raw}. "
            f"Expected numeric [x, y, z], fallback to {default}."
        )
        return default


def _viewer_arg_is_stream(argv):
    """Return whether the command line explicitly selected the stream viewer alias."""
    for index, value in enumerate(argv):
        if value == "--viewer=stream":
            return True
        if value == "--viewer" and index + 1 < len(argv) and argv[index + 1] == "stream":
            return True
    return False


def _add_stream_viewer_alias(parser):
    """Map ``--viewer stream`` to Newton's browser-based Viser viewer."""
    viewer_action = next(action for action in parser._actions if action.dest == "viewer")
    viewer_action.type = lambda value: "viser" if value == "stream" else value
    if viewer_action.choices is not None and "stream" not in viewer_action.choices:
        viewer_action.choices = [*viewer_action.choices, "stream"]
    viewer_action.help = "Viewer to use (stream opens the browser-based realtime viewer)."


def _select_terrain_variant(config: dict, variant_name: str | None) -> dict:
    if variant_name is None:
        return config
    variants = config.get("terrain_variants")
    if not isinstance(variants, dict):
        raise ValueError(
            "[ERROR]: --terrain-variant requires terrain_variants in the config."
        )
    if variant_name not in variants:
        raise ValueError(
            f"[ERROR]: Unknown terrain variant '{variant_name}'. "
            f"Available: {list(variants)}"
        )
    selected = dict(config)
    selected["terrain"] = dict(variants[variant_name])
    print(f"[INFO]: Selected terrain variant [{variant_name}].")
    return selected


def _compute_ik_body_position_error(buffer, pipeline, ik_targets):
    """Compare IK target positions with retargeted robot FK body positions."""
    if buffer is None or ik_targets is None:
        return None

    num_frames = min(buffer.num_frames, len(ik_targets))
    if num_frames == 0 or len(pipeline.mapped_body_link_pos_data) == 0:
        return None

    body_indices = [link_idx for link_idx, _ in pipeline.mapped_body_link_pos_data]
    target_positions = np.asarray(ik_targets[:num_frames, :, 0:3], dtype=np.float32)
    if target_positions.shape[1] != len(body_indices):
        raise ValueError(
            f"[ERROR]: IK target count mismatch. "
            f"Expected {len(body_indices)}, got {target_positions.shape[1]}."
        )

    total_error = 0.0
    total_samples = 0
    max_error = 0.0
    per_target_error = np.zeros(len(body_indices), dtype=np.float64)
    per_target_samples = 0

    for batch_start in range(0, num_frames, _IK_ERROR_FK_BATCH_SIZE):
        batch_end = min(batch_start + _IK_ERROR_FK_BATCH_SIZE, num_frames)
        batch_size = batch_end - batch_start

        builder = newton.ModelBuilder()
        for _ in range(batch_size):
            builder.add_builder(pipeline.robot_builder, xform=wp.transform_identity())
        builder.add_ground_plane()
        model = builder.finalize()
        state = model.state()

        joint_q = np.stack(
            [buffer.get_data(frame) for frame in range(batch_start, batch_end)],
            axis=0,
        ).astype(np.float32)
        wp.copy(model.joint_q, wp.array(joint_q.reshape(-1), dtype=wp.float32))
        newton.eval_fk(model, model.joint_q, model.joint_qd, state, None)

        body_q = state.body_q.numpy().reshape(batch_size, pipeline.num_body_count, 7)
        actual_positions = body_q[:, body_indices, 0:3]
        errors = np.linalg.norm(
            actual_positions - target_positions[batch_start:batch_end],
            axis=2,
        )

        total_error += float(np.sum(errors))
        total_samples += int(errors.size)
        max_error = max(max_error, float(np.max(errors)))
        per_target_error += np.sum(errors, axis=0)
        per_target_samples += batch_size

    mean_error = total_error / total_samples
    return {
        "mean": mean_error,
        "max": max_error,
        "per_target_mean": per_target_error / per_target_samples,
        "joint_names": list(pipeline.mapped_joints),
        "num_frames": num_frames,
        "num_targets": len(body_indices),
    }


def _print_ik_body_position_error(retarget_target: str, stats: dict, motion_name: str = ""):
    if stats is None:
        print(f"[WARNING]: No IK body position error stats for [{retarget_target}].")
        return

    norm_height = _IK_ERROR_NORMALIZATION_HEIGHT.get(retarget_target)
    normalized_text = ""
    if norm_height is not None:
        normalized_text = f", normalized_mean={stats['mean'] / norm_height:.6f}"

    motion_text = f" motion=[{motion_name}]" if motion_name else ""
    print(
        f"[INFO]: IK target/body position error [{retarget_target}]{motion_text}: "
        f"mean={stats['mean']:.6f}m, max={stats['max']:.6f}m"
        f"{normalized_text}, frames={stats['num_frames']}, targets={stats['num_targets']}"
    )


class Viewer:
    def __init__(self, viewer, config):
        self.viewer = viewer
        self.config = config
        self.converter = SpaceConverter(get_facing_direction_type_from_str(self.config['retarget_source_facing_direction']))
        self.robot_base_offset = _resolve_viewer_robot_offset(self.config)
        self.terrain = terrain_from_config(self.config, self.robot_base_offset)

        if isinstance(self.viewer, newton.viewer.ViewerNull):
            # Headless mode for batch processing
            return
        
        self.fps      = int(self.config.get("viewer_fps", 60))
        if self.fps <= 0:
            print(f"[WARNING]: Invalid viewer_fps={self.fps}, fallback to 60.")
            self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.time     = 0.0
        self.viewer.vsync = bool(self.config.get("viewer_vsync", True))

        self.is_playing          = True
        self.playback_time       = 0.0
        self.playback_speed      = 1.0
        self.playback_loop       = True
        self.playback_total_time = 0.0
        self.record_capture_ui   = bool(self.config.get("viewer_record_capture_ui", False))
        self.record_output_dir   = pathlib.Path(self.config.get("viewer_record_output_dir", "assets/video"))
        self.is_recording        = False
        self.record_process      = None
        self.record_output_file  = None
        self.record_frame_count  = 0
        self._r_prev_down        = False

        self.retarget_source_options = ['soma', 'ours']
        self.retarget_target_options = list(_ROBOT_MJCF_MAP.keys())
        self.retarget_solver_options = ['Newton']
        self.retarget_solver_idx     = 0
        self.retarget_targets        = _resolve_retarget_targets(self.config)
        _default_target = self.retarget_targets[0]
        self.retarget_target_idx     = self.retarget_target_options.index(_default_target) if _default_target in self.retarget_target_options else 0
        _default_source = self.config.get('retarget_source', 'soma')
        self.retarget_source_idx     = self.retarget_source_options.index(_default_source) if _default_source in self.retarget_source_options else 0

        self.show_skeleton_mesh = True
        self.show_skeleton = False
        self.show_skeleton_joint_axes = False
        self.show_robot = True
        self.show_gizmos = True
        self.robot_spacing_x = float(self.config.get("viewer_robot_spacing", 1.0))

        self.viewer.renderer.set_title("BVH to CSV Converter")
        self.viewer.register_ui_callback(lambda ui: self.gui(ui), position="free")

        builder = newton.ModelBuilder()
        if self.terrain is not None:
            self.terrain.add_to_builder(builder)
        else:
            builder.add_ground_plane()
        self.num_robots = len(self.retarget_targets)
        self.robot_joint_q_counts = []
        self.robot_joint_q_offsets = []
        joint_q_offset = 0
        for retarget_target in self.retarget_targets:
            robot_builder = newton.ModelBuilder()
            robot_mjcf_path = str(pathlib.Path(__file__).parent.parent / _ROBOT_MJCF_MAP[retarget_target])
            robot_builder.add_mjcf(robot_mjcf_path)
            self.robot_joint_q_offsets.append(joint_q_offset)
            self.robot_joint_q_counts.append(robot_builder.joint_coord_count)
            joint_q_offset += robot_builder.joint_coord_count
            builder.add_builder(robot_builder, wp.transform_identity())
        self.model = builder.finalize()

        self.viewer.set_model(self.model)
        self.viewer.set_world_offsets([0, 0, 0])
        self.state = self.model.state()

        self.robot_default_joint_q_values = self.model.joint_q.numpy()
        self.robot_offsets = [self._make_robot_offset(i) for i in range(self.num_robots)]

        self.coordinate_renderer = CoordinateRenderer()
        self.skeleton = None
        self.skeleton_renderer = None
        self.skeletal_mesh_renderer = None

        self.animation_offsets = []
        self.animation_buffers = []
        self.skeleton_instances = []
        self.robot_csv_animation_buffers = [None for _ in range(self.num_robots)]

    def _make_robot_offset(self, robot_idx: int):
        return wp.transform(
            wp.vec3(
                self.robot_base_offset[0] + self.robot_spacing_x * robot_idx,
                self.robot_base_offset[1],
                self.robot_base_offset[2]),
            wp.quat_identity())

    def _csv_config_for_target(self, retarget_target: str):
        return _CSV_CONFIG_MAP[retarget_target]()

    def gui(self, ui):
        self.ui_playback_controls(ui)
        self.ui_scene_options(ui)

    def load_csv_file(self, path):
        self.robot_csv_animation_buffers[0] = csv_utils.load_csv(
            path,
            csv_config=self._csv_config_for_target(self.retarget_targets[0]))
        self.compute_playback_total_time()

    def load_bvh_file(self, path):
        self.animation_buffers = []
        self.skeleton_instances = []
        if self.skeleton_renderer is not None:
            self.skeleton_renderer.clear(self.viewer)
        if self.skeletal_mesh_renderer is not None:
            self.skeletal_mesh_renderer.clear(self.viewer)
        if self.coordinate_renderer is not None:
            self.coordinate_renderer.clear(self.viewer)

        retarget_source = self.config.get('retarget_source', 'soma')
        self.skeleton, animation = bvh_utils.load_bvh(path, source_type=retarget_source)
        self.skeleton_renderer = SkeletonRenderer(self.skeleton, [0])
        self.skeleton_instances = [SkeletonInstance(self.skeleton, _DEFAULT_COLOR, self.converter.transform(wp.transform_identity()))]
        self.animation_offsets = [wp.transform_identity()] * len(self.skeleton_instances)
        self.animation_buffers = [animation]

        source_type = pipeline_utils.get_source_type_from_str(retarget_source)
        self.skeletal_mesh = pipeline_utils.get_source_model_mesh(source_type, self.skeleton)
        self.skeletal_mesh_renderer = SkeletalMeshRenderer(self.skeletal_mesh)
        self.compute_playback_total_time()

    def compute_playback_total_time(self):
        bvh_max_time = 0.0
        for buffer in self.animation_buffers:
            if buffer is not None:
                bvh_max_time = max(bvh_max_time, buffer.num_frames * (1 / buffer.sample_rate))
        
        csv_max_time = 0.0
        for buffer in self.robot_csv_animation_buffers:
            if buffer is not None:
                csv_max_time = max(csv_max_time, buffer.num_frames * (1 / buffer.sample_rate))

        self.playback_total_time = max(bvh_max_time, csv_max_time)
        self.playback_time = wp.clamp(self.playback_time, 0.0, self.playback_total_time)

    def update_robot_states(self):
        for i in range(self.num_robots):
            robot_offset = self.robot_offsets[i]

            joint_q_offset = self.robot_joint_q_offsets[i]
            joint_q_count = self.robot_joint_q_counts[i]
            if self.robot_csv_animation_buffers[i] is not None:
                buffer = self.robot_csv_animation_buffers[i]
                # Apply visual offset
                prev_xform = wp.transform(buffer.xform)
                buffer.xform = robot_offset

                data = buffer.sample(self.playback_time)
                wp.copy(self.model.joint_q, wp.array(data, dtype=wp.float32), joint_q_offset, 0, joint_q_count)
                buffer.xform = prev_xform
            else:
                default_joint_q = self.robot_default_joint_q_values[joint_q_offset:(joint_q_offset + joint_q_count)]
                root_tx = wp.mul(
                    robot_offset,
                    wp.transform(*default_joint_q[:7]))

                wp.copy(
                    self.model.joint_q,
                    wp.array(default_joint_q, dtype=wp.float32),
                    joint_q_offset,
                    0, joint_q_count)
                wp.copy(self.model.joint_q, wp.array(root_tx[0:7], dtype=wp.float32), joint_q_offset, 0, 7)

        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state, None)

    def step(self):
        r_down = self.viewer.is_key_down("r")
        if r_down and not self._r_prev_down:
            self.toggle_recording()
        self._r_prev_down = r_down

        self.time += self.frame_dt
        if self.is_playing:
            self.playback_time += self.frame_dt * self.playback_speed
            if self.playback_loop and self.playback_total_time > 0.0:
                self.playback_time %= self.playback_total_time
            else:
                self.playback_time = max(0.0, min(self.playback_time, self.playback_total_time))

        for i in range(len(self.animation_buffers)):
            self.skeleton_instances[i].set_local_transforms(self.animation_buffers[i].sample(self.playback_time))

        def clamp_gizmo_transform(tx: wp.transform):
            return wp.transform(
                wp.vec3(tx.p[0], tx.p[1], 0.0),
                math_utils.quat_twist(wp.vec3(0.0, 0.0, 1.0), tx.q))

        for i in range(len(self.robot_offsets)):
            self.robot_offsets[i] = clamp_gizmo_transform(self.robot_offsets[i])
        for i in range(len(self.animation_offsets)):
            self.animation_offsets[i] = clamp_gizmo_transform(self.animation_offsets[i])

        self.update_robot_states()

    def render(self):
        self.viewer.begin_frame(self.time)
        if len(self.animation_buffers) > 0:
            for i in range(len(self.skeleton_instances)):
                prev_xform = wp.transform(self.skeleton_instances[i].xform)
                self.skeleton_instances[i].xform = wp.mul(self.animation_offsets[i], self.skeleton_instances[i].xform)
                if self.show_skeleton:
                    self.skeleton_renderer.draw(self.viewer, self.skeleton_instances[i], i)
                if self.show_skeleton_joint_axes:
                    tx = self.skeleton_instances[i].compute_global_transforms()
                    self.coordinate_renderer.draw(self.viewer, tx, 0.1, i)
                if self.show_skeleton_mesh:
                    self.skeletal_mesh_renderer.draw(self.viewer, self.skeleton_instances[i], self.skeleton_instances[i].color, i)
                self.skeleton_instances[i].xform = prev_xform
        
        if self.show_gizmos:
            for i, offset in enumerate(self.robot_offsets):
                self.viewer.log_gizmo(f"robot_offset{i}", offset)
            for i, offset in enumerate(self.animation_offsets):
                self.viewer.log_gizmo(f"animation_offset{i}", offset)
        
        if self.show_robot:
            self.viewer.log_state(self.state)
        self.viewer.end_frame()
        self.record_frame()

    def run(self):
        while self.viewer.is_running():
            with wp.ScopedTimer("step", active=False):
                self.step()
            with wp.ScopedTimer("render", active=False):
                self.render()

        self.stop_recording()
        self.viewer.close()

    def toggle_recording(self):
        if self.is_recording:
            self.stop_recording()
        else:
            self.start_recording()

    def start_recording(self):
        self.record_output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.record_output_file = self.record_output_dir / f"viewer_record_{timestamp}.mp4"
        self.record_process = None
        self.record_frame_count = 0
        self.is_recording = True
        print(f"[INFO]: Recording started. Press R again to stop. Output: {self.record_output_file}")

    def stop_recording(self):
        if not self.is_recording and self.record_process is None:
            return

        self.is_recording = False
        if self.record_process is not None:
            if self.record_process.stdin is not None:
                self.record_process.stdin.close()
            exit_code = self.record_process.wait()
            if exit_code != 0:
                print(f"[WARNING]: Recording encoder exited with code {exit_code}")
            else:
                print(
                    f"[INFO]: Recording saved: {self.record_output_file} "
                    f"({self.record_frame_count} frames)"
                )
        self.record_process = None

    def _create_video_encoder(self, width: int, height: int):
        cmd = [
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
            str(self.fps),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(self.record_output_file),
        ]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def record_frame(self):
        if not self.is_recording:
            return

        frame_wp = self.viewer.get_frame(render_ui=self.record_capture_ui)
        frame = frame_wp.numpy()
        height, width, channels = frame.shape
        if channels != 3:
            print(f"[WARNING]: Unexpected frame channels={channels}, skip recording frame.")
            return

        if self.record_process is None:
            try:
                self.record_process = self._create_video_encoder(width, height)
            except FileNotFoundError:
                print("[ERROR]: ffmpeg not found. Stop recording.")
                self.stop_recording()
                return

        if self.record_process.stdin is not None:
            try:
                self.record_process.stdin.write(frame.tobytes())
                self.record_frame_count += 1
            except BrokenPipeError:
                print("[ERROR]: Recording pipe closed unexpectedly. Stop recording.")
                self.stop_recording()

    def retarget_motion(self):
        retarget_source = self.retarget_source_options[self.retarget_source_idx]
        retarget_solver = self.retarget_solver_options[self.retarget_solver_idx]
        r_offsets = [wp.transform(wp.vec3(0,0,0), wp.quat(*s.xform[3:7])) for s in self.skeleton_instances]
        t_offsets = [wp.transform(wp.vec3(*s.xform[:3]), wp.quat_identity()) for s in self.skeleton_instances]
        ik_error_stats = []

        for i, retarget_target in enumerate(self.retarget_targets):
            if (retarget_solver == 'Newton'):
                import soma_retargeter.pipelines.newton_pipeline as newton_pipeline
                pipeline = newton_pipeline.NewtonPipeline(
                    self.skeleton,
                    retarget_source,
                    retarget_target,
                    terrain=self.terrain,
                )
            else:
                raise(ValueError(f"[ERROR]: Unknown retargeter solver [{retarget_solver}"))

            print(f"[INFO]: Retargeting viewer motion to [{retarget_target}] ({i + 1}/{self.num_robots})")
            pipeline.add_input_motions(self.animation_buffers, r_offsets, True)
            buffers = pipeline.execute()
            ik_targets, _ = pipeline.get_scaled_ik_targets(trim_initialization_frames=True)

            if buffers is None or len(buffers) == 0:
                self.robot_csv_animation_buffers[i] = None
                continue

            buffers[0].xform = t_offsets[0]
            self.robot_csv_animation_buffers[i] = buffers[0]
            stats = _compute_ik_body_position_error(buffers[0], pipeline, ik_targets[0])
            _print_ik_body_position_error(retarget_target, stats)
            ik_error_stats.append((retarget_target, stats))

        if len(ik_error_stats) > 1:
            print("[INFO]: IK target/body position error summary:")
            for retarget_target, stats in ik_error_stats:
                if stats is None:
                    continue
                norm_height = _IK_ERROR_NORMALIZATION_HEIGHT.get(retarget_target)
                normalized_text = ""
                if norm_height is not None:
                    normalized_text = f", normalized_mean={stats['mean'] / norm_height:.6f}"
                print(
                    f"[INFO]:   {retarget_target}: mean={stats['mean']:.6f}m, "
                    f"max={stats['max']:.6f}m{normalized_text}"
                )

        self.compute_playback_total_time()

    def ui_scene_options(self, ui):
        import tkinter as tk
        from tkinter import filedialog as tk_filedialog
        
        viewport = ui.get_main_viewport()

        panel_size = ui.ImVec2(320, 320)
        ui.set_next_window_pos(
            ui.ImVec2(
                viewport.size.x - _UI_NEWTON_PANEL_MARGIN - panel_size.x,
                viewport.size.y - _UI_NEWTON_PANEL_MARGIN - panel_size.y))
        
        ui.set_next_window_size(panel_size)
        ui.set_next_window_bg_alpha(_UI_NEWTON_PANEL_ALPHA)

        ui.begin("Scene Options", flags=(ui.WindowFlags_.no_collapse | ui.WindowFlags_.no_resize))
        ui.separator()

        # Motion options
        if ui.collapsing_header("Motion", flags=ui.TreeNodeFlags_.default_open):
            ui.separator()
            ui.align_text_to_frame_padding()
            ui.text("BVH Motion:")
            ui.same_line()
            
            ui.push_id(100)
            if ui.button("Load"):
                root = tk.Tk()
                root.withdraw()
                bvh_path = tk_filedialog.askopenfilename(
                    title='Load BVH File',
                    defaultextension=".bvh",
                    filetypes=[('BVH files', '*.bvh')])

                if bvh_path:
                    self.load_bvh_file(bvh_path)
            ui.pop_id()

            if (len(self.animation_buffers) == 0):
                ui.begin_disabled()

            ui.same_line()
            if ui.button("Retarget"):
                self.retarget_motion()
            
            if (len(self.animation_buffers) == 0):
                ui.end_disabled()

            ui.text(f"Targets: {', '.join(self.retarget_targets)}")

            ui.align_text_to_frame_padding()
            ui.text("CSV Motion:")
            ui.same_line()
            
            ui.push_id(200)
            if ui.button("Load"):
                root = tk.Tk()
                root.withdraw()
                csv_path = tk_filedialog.askopenfilename(
                    title='Load CSV File',
                    defaultextension=".csv",
                    filetypes=[('CSV files', '*.csv')])

                if csv_path:
                    self.load_csv_file(csv_path)

            ui.pop_id()
            has_csv_buffer = any(buffer is not None for buffer in self.robot_csv_animation_buffers)
            if not has_csv_buffer:
                ui.begin_disabled()

            ui.same_line()
            if ui.button("Save"):
                root = tk.Tk()
                root.withdraw()

                save_path = tk_filedialog.asksaveasfilename(
                    title="Save CSV File",
                    defaultextension=".csv",
                    filetypes=[("CSV files", "*.csv")])
                if save_path:
                    save_path = pathlib.Path(save_path)
                    if self.num_robots == 1:
                        csv_utils.save_csv(
                            save_path,
                            self.robot_csv_animation_buffers[0],
                            self._csv_config_for_target(self.retarget_targets[0]))
                    else:
                        for i, buffer in enumerate(self.robot_csv_animation_buffers):
                            if buffer is None:
                                continue
                            target = self.retarget_targets[i]
                            target_path = save_path.with_name(f"{save_path.stem}_{target}{save_path.suffix}")
                            csv_utils.save_csv(target_path, buffer, self._csv_config_for_target(target))

            if not has_csv_buffer:
                ui.end_disabled()

        # Visibility options
        ui.spacing()
        if ui.collapsing_header("Visibility", flags=ui.TreeNodeFlags_.default_open):
            ui.separator()

            _, self.show_robot = ui.checkbox("Show Robot", self.show_robot)
            changed, self.show_skeleton_mesh = ui.checkbox("Show Mesh", self.show_skeleton_mesh)
            if changed and self.skeletal_mesh_renderer is not None:
                self.skeletal_mesh_renderer.clear(self.viewer)
            changed, self.show_skeleton = ui.checkbox("Show Skeleton", self.show_skeleton)
            if changed and self.skeleton_renderer is not None:
                self.skeleton_renderer.clear(self.viewer)
            changed, self.show_skeleton_joint_axes = ui.checkbox("Show Joint Axes", self.show_skeleton_joint_axes)
            if changed and self.coordinate_renderer is not None:
                self.coordinate_renderer.clear(self.viewer)
            _, self.show_gizmos = ui.checkbox("Show Gizmos", self.show_gizmos)
            ui.same_line()
            if ui.button("Reset"):
                self.robot_offsets = [self._make_robot_offset(i) for i in range(self.num_robots)]
                self.animation_offsets = [wp.transform_identity()] * len(self.skeleton_instances)
        ui.end()

    def ui_playback_controls(self, ui):
        viewport = ui.get_main_viewport()
        
        panel_height = 105
        panel_width = viewport.size.x - 2 * (2 * _UI_NEWTON_PANEL_MARGIN + _UI_NEWTON_PANEL_WIDTH)
        
        ui.set_next_window_pos(ui.ImVec2(_UI_NEWTON_PANEL_WIDTH + _UI_NEWTON_PANEL_MARGIN, viewport.size.y - _UI_NEWTON_PANEL_MARGIN - panel_height))
        ui.set_next_window_size(ui.ImVec2(panel_width, panel_height))
        ui.set_next_window_bg_alpha(_UI_NEWTON_PANEL_ALPHA)

        ui.begin("Playback Controls", flags=(ui.WindowFlags_.no_collapse | ui.WindowFlags_.no_resize))
        # Time slider
        ui.align_text_to_frame_padding()
        ui.text("Time (s):")
        ui.same_line()
        ui.set_next_item_width(panel_width - 150)
        changed, new_time = ui.slider_float(
            "##TimeSlider",
            self.playback_time,
            0.0,
            self.playback_total_time,
            "%.2f")
        if changed:
            self.playback_time = wp.clamp(new_time, 0.0, self.playback_total_time)
        ui.same_line()
        ui.text_colored(ui.ImVec4(0.6, 0.8, 1.0, 1.0), f"{self.playback_total_time:.2f}s")
        
        self.is_playing = not ui.button("Pause") if self.is_playing else ui.button("Play ")
        ui.same_line()

        # Speed slider
        ui.align_text_to_frame_padding()
        ui.text("Speed")
        ui.same_line()
        ui.set_next_item_width(100)
        changed, new_speed = ui.slider_float(
            "##SpeedSlider",
            self.playback_speed,
            -2.0, 2.0,
            "%.2f"
        )
        if changed:
            self.playback_speed = new_speed
        ui.same_line()
        _, self.playback_loop = ui.checkbox("Loop", self.playback_loop)
        ui.end()

    def batched_retargeting(self):
        if not os.path.isdir(self.config['import_folder']):
            print(f"[ERROR]: Import folder does not exist {self.config['import_folder']}.")
            exit(-1)

        import_path = pathlib.Path(self.config['import_folder'])
        if len(self.config['export_folder']) == 0:
            print("[ERROR]: No export folder specified.")
            exit(-1)

        export_path = pathlib.Path(self.config['export_folder'])
        if not export_path.is_dir():
            print(f"[WARNING]: Export folder does not exist! Creating new folder at {str(export_path)}!")
            export_path.mkdir(parents=True, exist_ok=True)
        export_pkl_only = export_path.name.endswith("_pkl")
        if export_pkl_only:
            print(f"[INFO]: PKL-only export mode enabled for folder '{export_path}'.")

        execution_mode = str(self.config.get("execution_mode", "gpu_parallel")).strip().lower()
        configured_batch_size = int(self.config['batch_size'])
        batch_size = 1 if execution_mode == "cpu_serial" else configured_batch_size
        if execution_mode == "cpu_serial":
            print(f"[INFO]: CPU serial mode enabled. Using batch_size=1 (configured={configured_batch_size}).")

        source_ext = "*.npz" if self.config['retarget_source'] == "npz" else "*.bvh"
        motion_files = list(import_path.rglob(source_ext))
        if len(motion_files) == 0:
            print(f"[ERROR]: Import folder {str(import_path)}, does not contain any {source_ext} files.")
            exit(-1)

        # Sort files based on size (largest first)
        motion_files.sort(key=lambda p: p.stat().st_size, reverse=True)
        batches = [motion_files[i:i + batch_size] for i in range(0, len(motion_files), batch_size)]
        
        retarget_source = self.config['retarget_source']
        # All skeletons should be the same, load one as our reference.
        bvh_skeleton, _ = bvh_utils.load_bvh(batches[0][0], source_type=retarget_source)

        bvh_tx_converter = self.converter.transform(wp.transform_identity())
        expected_num_joints = bvh_skeleton.num_joints

        retarget_solver = self.config['retargeter']
        retarget_target = self.config["retarget_target"]
        retarget_pipeline = None
        if (retarget_solver == 'Newton'):
            import soma_retargeter.pipelines.newton_pipeline as newton_pipeline
            retarget_pipeline = newton_pipeline.NewtonPipeline(
                bvh_skeleton,
                retarget_source,
                retarget_target,
                terrain=self.terrain,
            )
        if retarget_pipeline is None:
            print(f"[ERROR]: Invalid retarget solver selected [{retarget_solver}]. Use 'Newton'.")
            exit(-1)

        # Select robot-specific CSV config
        _CSV_CONFIG_MAP = {
            'unitree_g1': csv_utils.UnitreeG129DOF_CSVConfig(),
            'adam_pro':   csv_utils.AdamPro29DOF_CSVConfig(),
            'kai':        csv_utils.Kai53DOF_CSVConfig(),
        }
        csv_config = _CSV_CONFIG_MAP.get(retarget_target)
        if csv_config is None:
            print(f"[ERROR]: No CSV config found for retarget target [{retarget_target}].")
            exit(-1)

        nb_retargeted_motions = 0
        start_time = time.time()

        for i, batch in enumerate(batches):
            print(f"[INFO]: Processing batch {i+1} of {len(batches)}")
            
            print(f"[INFO]: Loading {len(batch)} animations...")
            animations = []
            for file_path in batch:
                _, animation = bvh_utils.load_bvh(file_path, bvh_skeleton, source_type=retarget_source)
                # All animations should be on the same skeleton
                assert expected_num_joints == animation.skeleton.num_joints, (
                    f"[ERROR]: Unexpected number of joints in input motion. Expected {expected_num_joints}, "
                    f"got {animation.skeleton.num_joints}")
                
                animations.append(animation)
            assert(len(animations) == len(batch))

            if (len(animations) > 0):
                print("[INFO]: Retargeting...")
                retarget_pipeline.clear()
                retarget_pipeline.add_input_motions(animations, [bvh_tx_converter] * len(animations), True)
                csv_buffers = retarget_pipeline.execute()
                ik_targets, ik_joint_names = retarget_pipeline.get_scaled_ik_targets(trim_initialization_frames=True)

                assert(len(csv_buffers) == len(animations))
                assert(len(ik_targets) == len(animations))

                # DOF names from the robot-specific CSV config (skip Frame + 6 root fields)
                dof_names = csv_config.csv_header[7:]

                for i in trange(len(csv_buffers), desc="[INFO]: Exporting Files"):
                    csv_buffer = csv_buffers[i]
                    rel_path = pathlib.Path(batch[i]).relative_to(import_path)

                    # Save CSV unless this export folder is explicitly PKL-only.
                    if not export_pkl_only:
                        dst_csv = export_path / rel_path.with_suffix(".csv")
                        dst_csv.parent.mkdir(parents=True, exist_ok=True)
                        csv_utils.save_csv(dst_csv, csv_buffer, csv_config)

                    # Save PKL
                    configured_pkl_export_path = self.config.get("pkl_export_folder")
                    if configured_pkl_export_path:
                        pkl_export_path = pathlib.Path(configured_pkl_export_path)
                    elif retarget_target == 'unitree_g1':
                        pkl_export_path = pathlib.Path("assets/motions/g1_pkl")
                    elif retarget_target == 'adam_pro':
                        pkl_export_path = pathlib.Path("assets/motions/adam_pkl")
                    elif retarget_target == 'kai':
                        pkl_export_path = pathlib.Path("assets/motions/kai_pkl")
                    else:
                        pkl_export_path = export_path
                        
                    dst_pkl = pkl_export_path / rel_path.with_suffix(".pkl")
                    dst_pkl.parent.mkdir(parents=True, exist_ok=True)
                    pkl_utils.save_pkl(
                        dst_pkl,
                        csv_buffer,
                        retarget_pipeline.robot_builder,
                        dof_names,
                        ik_targets=ik_targets[i],
                        ik_joint_names=ik_joint_names,
                    )

            nb_retargeted_motions += len(batch)

        elapsed_time = time.time() - start_time
        elapsed_str = f"{int(elapsed_time // 3600):02d}:{int((elapsed_time % 3600) // 60):02d}:{int(elapsed_time % 60):02d}"
        print(
            f"[INFO]: Retargeted {nb_retargeted_motions} animations successfully "
            f"in {elapsed_str} "
            f"[{(elapsed_time/nb_retargeted_motions):.2f}s per motion]!")


class BVHStreamApp:
    """Retarget directory BVH frames in realtime with a local or browser viewer."""

    def __init__(self, viewer, config):
        try:
            from app.optitrack_converter import (
                LoopRateLimiter,
                RealtimeNewtonRetargeter,
                RetargetUdpPublisher,
                _build_retarget_joint_names,
            )
        except ModuleNotFoundError as exc:
            if exc.name != "app":
                raise
            from optitrack_converter import (
                LoopRateLimiter,
                RealtimeNewtonRetargeter,
                RetargetUdpPublisher,
                _build_retarget_joint_names,
            )

        self.viewer = viewer
        self.config = config
        self.rate_limiter_type = LoopRateLimiter
        self.retarget_source = config.get("retarget_source", "soma")
        targets = _resolve_retarget_targets(config)
        if len(targets) != 1:
            raise ValueError(
                "[ERROR]: Realtime BVH stream mode requires exactly one retarget target. "
                f"Configured targets: {targets}"
            )
        self.retarget_target = targets[0]
        if config.get("retargeter", "Newton") != "Newton":
            raise ValueError("[ERROR]: Realtime BVH stream mode currently requires the Newton retargeter.")

        self.fps = float(config.get("viewer_fps", 60.0))
        if self.fps <= 0.0:
            print(f"[WARNING]: Invalid viewer_fps={self.fps}, fallback to 60.")
            self.fps = 60.0
        self.frame_dt = 1.0 / self.fps
        self.loop_overrun_warning_seconds = float(
            config.get("loop_overrun_warning_seconds", _DEFAULT_LOOP_OVERRUN_WARNING_SECONDS)
        )
        self.loop_overrun_warning_interval_seconds = float(
            config.get(
                "loop_overrun_warning_interval_seconds",
                _DEFAULT_LOOP_OVERRUN_WARNING_INTERVAL_SECONDS,
            )
        )
        self.last_loop_overrun_warning_time = 0.0
        self.time = 0.0
        self.motion_time = 0.0
        self.frame_count = 0
        self.current_motion_index = 0
        self.advance_after_render = False
        self.motion_tick = 0
        self.last_source_frame_index = None

        self.import_path = pathlib.Path(config["import_folder"]).expanduser()
        if not self.import_path.is_dir():
            raise FileNotFoundError(f"[ERROR]: Import folder does not exist: {self.import_path}")
        self.motion_files = sorted(
            (
                path
                for path in self.import_path.rglob("*")
                if path.is_file() and path.suffix.lower() == ".bvh"
            ),
            key=lambda path: path.relative_to(self.import_path).as_posix().casefold(),
        )
        if not self.motion_files:
            raise FileNotFoundError(f"[ERROR]: Import folder contains no BVH files: {self.import_path}")

        first_path = self.motion_files[0]
        self.skeleton, self.animation = bvh_utils.load_bvh(
            first_path,
            source_type=self.retarget_source,
        )
        source_converter = SpaceConverter(
            get_facing_direction_type_from_str(config["retarget_source_facing_direction"])
        )
        self.source_instance = SkeletonInstance(
            self.skeleton,
            _DEFAULT_COLOR,
            source_converter.transform(wp.transform_identity()),
        )
        self.source_renderer = SkeletonRenderer(self.skeleton, [0])
        self.show_source = bool(config.get("show_source", True))
        self.show_robot = bool(config.get("show_robot", True))

        self.robot_base_offset = _resolve_viewer_robot_offset(config)
        self.terrain = terrain_from_config(config, self.robot_base_offset)
        if self.terrain is not None and hasattr(self.terrain, "geom_names"):
            print(
                f"[INFO]: Terrain XML [{self.terrain.config.xml_path}], "
                f"static geoms: {', '.join(self.terrain.geom_names)}"
            )
        self.retargeter = RealtimeNewtonRetargeter(
            self.skeleton,
            self.retarget_source,
            self.retarget_target,
            self.robot_base_offset,
            enable_post_processing=config.get("realtime_enable_post_processing", False),
            terrain=self.terrain,
            terrain_adaptation=config.get("realtime_terrain_adaptation"),
            motion_config=config.get("realtime_motion"),
            frame_dt=self.frame_dt,
        )
        self.viewer.set_model(self.retargeter.model)
        self.viewer.set_world_offsets([0, 0, 0])

        self.retarget_udp = None
        if bool(config.get("retarget_udp_enabled", True)):
            udp_host = config.get(
                "retarget_udp_host",
                config.get("udp_host", _DEFAULT_RETARGET_UDP_HOST),
            )
            udp_port = int(
                config.get("retarget_udp_port", config.get("udp_port", _DEFAULT_RETARGET_UDP_PORT))
            )
            udp_queue_size = int(config.get("retarget_udp_queue_size", _DEFAULT_RETARGET_QUEUE_SIZE))
            root_pos_names, root_rot_names, dof_names, joint_q_names, root_name = (
                _build_retarget_joint_names(self.retargeter.pipeline.ik_model)
            )
            self.retarget_udp = RetargetUdpPublisher(
                udp_host,
                udp_port,
                queue_size=udp_queue_size,
                fps=self.fps,
                root_name=root_name,
                root_pos_names=root_pos_names,
                root_rot_names=root_rot_names,
                dof_names=dof_names,
                joint_q_names=joint_q_names,
            )
            print(
                f"[INFO]: Retarget UDP enabled: {udp_host}:{udp_port}, "
                f"queue_size={self.retarget_udp.queue_size}"
            )

        print(
            f"[INFO]: BVH stream mode found {len(self.motion_files)} motion(s) in "
            f"[{self.import_path}]."
        )
        self._print_current_motion()
        self._configure_viewer()

    @property
    def motion_duration(self):
        if self.animation.num_frames <= 0 or self.animation.sample_rate <= 0.0:
            return self.frame_dt
        return self.animation.num_frames / self.animation.sample_rate

    def _relative_motion_path(self, path):
        return path.relative_to(self.import_path).as_posix()

    def _print_current_motion(self):
        path = self.motion_files[self.current_motion_index]
        print(
            f"[INFO]: Streaming BVH {self.current_motion_index + 1}/{len(self.motion_files)} "
            f"[{self._relative_motion_path(path)}] "
            f"({self.animation.num_frames} frames @ {self.animation.sample_rate:g} FPS)."
        )

    def _configure_viewer(self):
        camera_position = self.config.get("stream_camera_position", [4.0, -4.0, 2.2])
        camera_pitch = float(self.config.get("stream_camera_pitch", -12.0))
        camera_yaw = float(self.config.get("stream_camera_yaw", 132.0))
        if isinstance(camera_position, (list, tuple)) and len(camera_position) == 3:
            self.viewer.set_camera(
                wp.vec3(*(float(value) for value in camera_position)),
                camera_pitch,
                camera_yaw,
            )
        else:
            print(
                f"[WARNING]: Invalid stream_camera_position={camera_position}; "
                "using the viewer's default camera."
            )

        if isinstance(self.viewer, newton.viewer.ViewerGL):
            self.viewer.vsync = bool(self.config.get("viewer_vsync", False))
            self.viewer.renderer.set_title("BVH Realtime Retargeter")

        if not isinstance(self.viewer, newton.viewer.ViewerViser):
            return

        viewer_url = getattr(self.viewer, "url", "http://localhost:8080")
        viewer_server = getattr(self.viewer, "_server", None)
        get_bound_port = getattr(viewer_server, "get_port", None)
        if callable(get_bound_port):
            viewer_url = f"http://localhost:{get_bound_port()}"
        print(f"[INFO]: Open the realtime visualization at: {viewer_url}")
        if not bool(self.config.get("stream_open_browser", True)):
            return
        try:
            if webbrowser.open(viewer_url, new=2):
                print("[INFO]: Opened the realtime visualization in the default browser.")
            else:
                print(
                    f"[WARNING]: Could not open a browser automatically. Open {viewer_url} manually."
                )
        except (webbrowser.Error, OSError) as exc:
            print(
                f"[WARNING]: Could not open a browser automatically ({exc}). "
                f"Open {viewer_url} manually."
            )

    def _advance_motion(self):
        next_motion_index = (self.current_motion_index + 1) % len(self.motion_files)
        if next_motion_index != self.current_motion_index:
            self.current_motion_index = next_motion_index
            path = self.motion_files[self.current_motion_index]
            _, self.animation = bvh_utils.load_bvh(
                path,
                self.skeleton,
                source_type=self.retarget_source,
            )
            self._print_current_motion()
        self.motion_time = 0.0
        self.advance_after_render = False
        self.motion_tick = 0
        self.last_source_frame_index = None
        self.retargeter.reset()
        if self.retarget_udp is not None:
            self.retarget_udp.reset()

    def step(self):
        sample_time = time.monotonic()
        source_frame_index = min(
            int(self.motion_time * self.animation.sample_rate + 1.0e-8),
            self.animation.num_frames - 1,
        )
        # Hold the current sample: AnimationBuffer.sample() interpolates toward a
        # future frame when viewer and source sample rates differ.
        self.source_instance.set_local_transforms(
            self.animation.get_local_transforms(source_frame_index).copy()
        )
        new_sample = source_frame_index != self.last_source_frame_index
        sample_dt = (
            (source_frame_index - self.last_source_frame_index) / self.animation.sample_rate
            if new_sample and self.last_source_frame_index is not None
            else 1.0 / self.animation.sample_rate
        )
        retarget_q = self.retargeter.solve(
            self.source_instance, dt=self.frame_dt, new_sample=new_sample, sample_dt=sample_dt,
        )
        self.last_source_frame_index = source_frame_index

        self.frame_count += 1
        if self.retarget_udp is not None:
            current_path = self.motion_files[self.current_motion_index]
            self.retarget_udp.update(
                retarget_q,
                frame_index=self.frame_count,
                motion_time=self.motion_time,
                sample_time=sample_time,
                source_stamp={
                    "source": "bvh",
                    "file": self._relative_motion_path(current_path),
                    "frame_index": source_frame_index,
                },
            )
            self.retarget_udp.send(self.frame_count, self.retarget_source, self.retarget_target)

        self.time += self.frame_dt
        self.motion_tick += 1
        self.motion_time = self.motion_tick * self.frame_dt
        self.advance_after_render = self.motion_time >= self.motion_duration

    def render(self):
        self.viewer.begin_frame(self.time)
        if self.show_source:
            self.source_renderer.draw(self.viewer, self.source_instance, 0)
        if self.show_robot:
            self.viewer.log_state(self.retargeter.state)
        self.viewer.end_frame()

    def close(self):
        if self.retarget_udp is not None:
            self.retarget_udp.close()
        self.viewer.close()

    def run(self):
        rate_limiter = self.rate_limiter_type(self.fps)
        try:
            while self.viewer.is_running():
                loop_start = time.perf_counter()
                if not self.viewer.is_paused():
                    self.step()
                self.render()
                if self.advance_after_render:
                    self._advance_motion()

                loop_end = time.perf_counter()
                elapsed = loop_end - loop_start
                warning_due = (
                    elapsed > self.loop_overrun_warning_seconds
                    and loop_end - self.last_loop_overrun_warning_time
                    >= self.loop_overrun_warning_interval_seconds
                )
                if warning_due:
                    print(
                        f"[WARNING]: BVH stream loop overrun: total={elapsed:.4f}s > "
                        f"{self.loop_overrun_warning_seconds:.4f}s."
                    )
                    self.last_loop_overrun_warning_time = loop_end
                rate_limiter.sleep()
        except KeyboardInterrupt:
            print("[INFO]: BVH stream stopped by user.")
        finally:
            self.close()


def main():
    import newton.examples

    parser = newton.examples.create_parser()
    parser.set_defaults(viewer=("null"))
    stream_mode = _viewer_arg_is_stream(sys.argv[1:])
    _add_stream_viewer_alias(parser)
    parser.add_argument(
        "--config",
        type=lambda x: None if x == "None" else str(x),
        default="./assets/default_bvh_to_csv_converter_config.json",
        help="Input json config file.")
    parser.add_argument(
        "--terrain-variant",
        default=None,
        help="Select one named entry from config.terrain_variants.",
    )
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Retarget BVH frames during playback with the selected viewer (e.g. --viewer gl). "
             "Enabled automatically by --viewer stream.",
    )
    parser.add_argument(
        "--terrain-xml", default=None,
        help="Load static terrain from this MuJoCo scene XML (overrides the terrain config).",
    )
    parser.add_argument(
        "--motion-yaw", type=float, default=None,
        help="Rotate realtime motion around world Z, in degrees, to align it with the scene.",
    )

    viewer, args = newton.examples.init(parser)
    if not pathlib.Path(args.config).exists():
        print(f"[ERROR]: Main config json file not found: {args.config}")
        exit(1)

    config = _select_terrain_variant(
        io_utils.load_json(args.config),
        args.terrain_variant,
    )
    if args.terrain_xml is not None:
        terrain_config = dict(config.get("terrain") or {})
        terrain_config.update(enabled=True, type="mujoco", xml_path=args.terrain_xml)
        config["terrain"] = terrain_config
    if args.motion_yaw is not None:
        config["realtime_motion"] = dict(config.get("realtime_motion") or {}, yaw_degrees=args.motion_yaw)
    runtime_device, execution_mode = _resolve_runtime_settings(config, args.device)
    print(f"[INFO]: Runtime device = {runtime_device}, execution mode = {execution_mode}")

    with wp.ScopedDevice(runtime_device):
        if stream_mode or args.realtime:
            app = BVHStreamApp(viewer, config)
            app.run()
        else:
            app = Viewer(viewer, config)
            if not isinstance(viewer, newton.viewer.ViewerNull):
                app.run()
            else:
                app.batched_retargeting()

if __name__ == "__main__":
    main()
