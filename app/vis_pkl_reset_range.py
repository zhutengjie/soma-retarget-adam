"""
Visualize PKL motions, honoring reset_range when present.

If a motion contains reset_range=[start, end], only that normalized interval is
played. Motions without reset_range are played from start to end.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.append(os.getcwd())

import mujoco
import mujoco.viewer
import numpy as np

from app.vis_pkl import _apply_frame, _draw_ik_targets, _load_pkl_files


_state = {
    "motion_idx": 0,
    "frame_idx": 0,
    "paused": False,
    "show_ik_targets": True,
}


def _range_to_frames(motion: dict) -> tuple[int, int, bool]:
    n_frames = int(np.asarray(motion["dof_pos"]).shape[0])
    if n_frames <= 0:
        return 0, 0, False

    reset_range = motion.get("reset_range")
    if not isinstance(reset_range, (list, tuple)) or len(reset_range) != 2:
        return 0, n_frames - 1, False

    try:
        start, end = float(reset_range[0]), float(reset_range[1])
    except (TypeError, ValueError):
        return 0, n_frames - 1, False

    if 0.0 <= start <= 1.0 and 0.0 <= end <= 1.0:
        start_frame = int(round(start * (n_frames - 1)))
        end_frame = int(round(end * (n_frames - 1)))
    else:
        start_frame = int(round(start))
        end_frame = int(round(end))

    start_frame = max(0, min(start_frame, n_frames - 1))
    end_frame = max(0, min(end_frame, n_frames - 1))
    if end_frame < start_frame:
        start_frame, end_frame = end_frame, start_frame

    return start_frame, end_frame, True


def _activate_motion(motions: list[tuple[Path, dict]], idx: int, reason: str):
    _state["motion_idx"] = idx % len(motions)
    path, motion = motions[_state["motion_idx"]]
    start_frame, end_frame, has_range = _range_to_frames(motion)
    _state["frame_idx"] = start_frame
    label = "reset_range" if has_range else "full"
    print(
        f"{reason} [{_state['motion_idx'] + 1}/{len(motions)}] {path.stem} "
        f"| {label} frames {start_frame + 1}-{end_frame + 1}/"
        f"{motion['dof_pos'].shape[0]}"
    )


def online_visualize(motions: list[tuple[Path, dict]], humanoid_xml: str):
    _state["motion_idx"] = 0
    _state["paused"] = False
    _state["show_ik_targets"] = True

    def key_callback(keycode):
        try:
            ch = chr(keycode)
        except ValueError:
            return

        if ch == " ":
            _state["paused"] = not _state["paused"]
            print("Paused" if _state["paused"] else "Resumed")
        elif ch == "R":
            _activate_motion(motions, _state["motion_idx"], "Reset")
        elif ch in ("N", "]"):
            _activate_motion(motions, _state["motion_idx"] + 1, "Next ")
        elif ch in ("P", "["):
            _activate_motion(motions, _state["motion_idx"] - 1, "Prev ")
        elif ch == "I":
            _state["show_ik_targets"] = not _state["show_ik_targets"]
            print(f"IK targets {'ON' if _state['show_ik_targets'] else 'OFF'}")

    first_motion = motions[0][1]
    fps = float(first_motion["fps"])
    dt = 1.0 / fps
    print("  Space=pause  R=restart  N/P or [/]=switch  I=toggle IK targets")

    mj_model = mujoco.MjModel.from_xml_path(humanoid_xml)
    mj_data = mujoco.MjData(mj_model)
    mj_model.opt.timestep = dt
    _activate_motion(motions, 0, "Playing")

    with mujoco.viewer.launch_passive(mj_model, mj_data, key_callback=key_callback) as viewer:
        while viewer.is_running():
            step_start = time.time()

            path, motion = motions[_state["motion_idx"]]
            start_frame, end_frame, _ = _range_to_frames(motion)
            fps = float(motion["fps"])
            dt = 1.0 / fps
            mj_model.opt.timestep = dt

            frame = _state["frame_idx"]
            if frame > end_frame:
                _activate_motion(motions, _state["motion_idx"] + 1, "Auto ")
                path, motion = motions[_state["motion_idx"]]
                start_frame, end_frame, _ = _range_to_frames(motion)
                frame = start_frame
                fps = float(motion["fps"])
                dt = 1.0 / fps
                mj_model.opt.timestep = dt

            _apply_frame(mj_data, motion, frame)
            mujoco.mj_forward(mj_model, mj_data)
            if _state["show_ik_targets"]:
                _draw_ik_targets(viewer.user_scn, motion, frame, clear_scene=True)
            else:
                viewer.user_scn.ngeom = 0

            if not _state["paused"]:
                _state["frame_idx"] += 1

            viewer.sync()
            sleep_t = dt - (time.time() - step_start)
            if sleep_t > 0:
                time.sleep(sleep_t)


def main():
    parser = argparse.ArgumentParser(
        description="Visualize PKL motions, playing only reset_range when present."
    )
    parser.add_argument("motion_path", help="PKL file or directory containing PKL files.")
    parser.add_argument("asset_xml", help="Path to MuJoCo XML robot asset.")
    args = parser.parse_args()

    motions = _load_pkl_files(args.motion_path)
    print(f"Loaded {len(motions)} motion(s) from: {args.motion_path}")
    online_visualize(motions, args.asset_xml)


if __name__ == "__main__":
    main()
