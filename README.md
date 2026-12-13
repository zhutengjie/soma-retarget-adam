# SOMA Retargeter
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

![SOMA Retargeter Banner](assets/docs/banner.gif)

Convert [SOMA](https://github.com/NVlabs/SOMA-X) human motion captures into humanoid robot joint animation. Takes BVH motion files as input and produces robot-playable CSV joint data as output using GPU-optimized inverse kinematics via [Newton](https://github.com/newton-physics/newton) and high-performance computation with [NVIDIA Warp](https://github.com/NVIDIA/warp).

The retargeting pipeline handles proportional human-to-robot scaling, multi-objective IK solving with joint limits, feet stabilization to maintain ground contact, and per-DOF joint limit clamping. Currently supports SOMA as the input skeleton and Unitree G1 (29 DOF) as the output robot. Additional robot targets are planned.

SOMA Retargeter is part of the [SOMA body model](https://github.com/NVlabs/SOMA-X) ecosystem for humanoid motion data.

> **Note:** This project is in active development. The API may change between releases as the design is refined.

## Requirements

- **Python:** 3.12
- **Git LFS:** Installed and initialized for asset downloads
- **OS:** Windows (x86-64) and Linux (x86-64, aarch64)
- **GPU:** NVIDIA GPU (Maxwell or newer), driver 545+ (CUDA 12). No local CUDA Toolkit installation required.

## Installation

<details>

<summary>Setup instructions</summary>

### Method 1 (conda + pip)

#### 1. Create and Activate Conda Environment

```bash
conda create -n soma-retargeter python=3.12 -y
conda activate soma-retargeter
```

#### 2. Download LFS Assets

```bash
git lfs pull
```

#### 3. Install the Library

```bash
pip install .
```

### Method 2 (uv)

#### 1. Install uv

Follow the [official installation guide](https://docs.astral.sh/uv/getting-started/installation/) if `uv` is not yet installed.

#### 2. Download LFS Assets

```bash
git lfs pull
```

#### 3. Sync the Project

`uv sync` creates an isolated `.venv` virtual environment inside the project directory, installs the correct Python version and resolves all dependencies.

```bash
uv sync
```

### Platform-specific notes

**Note (Linux):** For the GUI viewer to work, install `tkinter`

```bash
sudo apt-get install python3.12-tk
```

**Note (Windows):** If `imgui-bundle` fails to install, the Microsoft Visual C++ Redistributables may be missing. Download from the [official Microsoft documentation](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).

</details>

## Motion Data

Motion recordings and generated outputs are excluded from this repository. For the default BVH converter, place your own BVH files in `walk/` or set `import_folder` in `assets/default_bvh_to_csv_converter_config.json`. The fixed poses in `soma_retargeter/configs/` initialize the retargeter.

For large-scale motion data, see the [SEED dataset](https://huggingface.co/datasets/bones-studio/seed) (Skeletal Everyday Embodiment Dataset) published by [Bones Studio](https://huggingface.co/bones-studio). SEED provides a large-scale collection of human motions on the SOMA uniform-proportion skeleton, which is the expected input format for this tool. The G1 robot motion data included in SEED was retargeted using SOMA Retargeter.

## Quick Start

> When using **uv** (Method 2), replace `python` with `uv run` in the commands below.

### Interactive viewer (OpenGL)

```bash
python ./app/bvh_to_csv_converter.py --config ./assets/default_bvh_to_csv_converter_config.json --viewer gl

python ./app/optitrack_converter.py --config ./assets/optitrack_to_csv_converter_config.json --viewer gl
```

![Interactive viewer interface](assets/docs/interactive-viewer-screenshot.png)

The viewer displays the source SOMA motion alongside the retargeted robot in a 3D viewport. Use the right panel to load BVH files, run retargeting, and save CSV output. Playback controls at the bottom allow scrubbing, speed adjustment, and looping. Toggle visibility of the skinned mesh, skeleton, joint axes, and positioning gizmos.

### Realtime BVH directory stream (browser)

Read the configured `import_folder` recursively, retarget each BVH frame in realtime,
publish the G1 output over UDP, and loop through every motion in filename order:

```bash
python ./app/bvh_to_csv_converter.py --config ./assets/default_bvh_to_csv_converter_config.json --viewer stream
```

The command opens the browser automatically by default and also prints the URL
(`http://localhost:8080`). Set `stream_open_browser` to `false` to disable this.
The UDP destination uses the same
`retarget_udp_host`, `retarget_udp_port`, and `retarget_udp_queue_size` settings as
the OptiTrack converter (defaults: `127.0.0.1:5005`, queue size `10`). Set
`retarget_udp_enabled` to `false` when only browser visualization is needed.

For the same per-frame realtime retargeting in Newton's local OpenGL window, use
`--viewer gl --realtime`:

```bash
python ./app/bvh_to_csv_converter.py --config ./assets/default_bvh_to_csv_converter_config.json --viewer gl --realtime
```

This automatically loads and loops through the configured BVH directory, keeps the
same UDP output settings, and does not open a browser. The GL viewer's pause control
also pauses motion playback and retargeting. Without `--realtime`, `--viewer gl`
opens the interactive converter for loading and converting a complete motion.

### Stair terrain retargeting

Use the included stair configuration to generate static stair geometry and project
the pelvis/foot IK targets onto its height profile:

```bash
# Realtime browser visualization and UDP output
python ./app/bvh_to_csv_converter.py --config ./assets/stair_bvh_to_csv_converter_config.json --viewer stream

# Interactive OpenGL visualization
python ./app/bvh_to_csv_converter.py --config ./assets/stair_bvh_to_csv_converter_config.json --viewer gl

# Offline CSV/PKL export
python ./app/bvh_to_csv_converter.py --config ./assets/stair_bvh_to_csv_converter_config.json --viewer null
```

The `terrain.origin` and `terrain.direction` fields place the first riser in the
retargeted motion coordinate system. `step_count`, `step_width`, `step_depth`, and
`step_height` define its dimensions. Each foot target receives the exact height of
the tread below it; the remaining body targets follow the height beneath the pelvis,
with `body_transition_width` smoothing the body motion around riser edges. Terrain
processing is disabled when the `terrain` object is absent or has `enabled: false`.

For a descending staircase, use the included configuration. It sets
`terrain.descending` to `true`, places the motion on the upper platform, and lowers
the terrain-aware pelvis/foot IK targets one tread at a time:

```bash
# Realtime browser playback
python ./app/bvh_to_csv_converter.py --config ./assets/downstairs_bvh_to_csv_converter_config.json --viewer stream

# Offline CSV/PKL export
python ./app/bvh_to_csv_converter.py --config ./assets/downstairs_bvh_to_csv_converter_config.json --viewer null
```

### Offline MP4 rendering

Retarget the configured BVH directory and render the G1 plus its static terrain to
MP4 files without opening a window:

```bash
python ./app/render_bvh_offline.py --config ./assets/downstairs_bvh_to_csv_converter_config.json
```

Pass `--bvh path/to/motion.bvh` to render one file or `--output-dir path/to/videos`
to select the destination. Every output video preserves the full source motion frame
count and sample rate. Resolution, camera tracking, and output defaults are controlled
by the `offline_render_*` fields in the JSON configuration. The renderer requires
`ffmpeg` on `PATH`.
On headless Linux, the included configuration uses MuJoCo's `osmesa` software
OpenGL backend; `--gl-backend egl` can be used on a configured GPU render node.

Render every BVH below `walk/` on all four included terrain variants—up stairs,
down stairs, up slope, and down slope—with the complete original frame count:

```bash
python ./app/render_four_terrains.py \
  --config ./assets/four_terrain_bvh_render_config.json
```

Videos are written to `assets/video/walk_four_terrains/` with suffixes
`__up_stairs`, `__down_stairs`, `__up_slope`, and `__down_slope`. The slope
height is continuous and uses the same per-frame pelvis/foot IK projection as
stairs. No future frames are required by the terrain projection itself.

The same four-terrain config can drive causal realtime playback by selecting one
variant:

```bash
python ./app/bvh_to_csv_converter.py \
  --config ./assets/four_terrain_bvh_render_config.json \
  --viewer stream \
  --terrain-variant up_slope
```

Valid variant names are `up_stairs`, `down_stairs`, `up_slope`, and
`down_slope`.

To run these terrain variants with per-frame realtime retargeting in Newton's
local OpenGL window:

```bash
python ./app/bvh_to_csv_converter.py \
  --config ./assets/four_terrain_bvh_render_config.json \
  --viewer gl \
  --realtime \
  --terrain-variant up_slope
```

### Realtime adaptation to a MuJoCo XML scene

Load the terrain directly from a MuJoCo scene XML and display it in Newton's
local GL window:

```bash
python ./app/bvh_to_csv_converter.py \
  --config ./assets/xml_terrain_bvh_to_csv_converter_config.json \
  --terrain-xml /data/HumanoidVLA_MJ/mujoco/model/g1/scene_43dof.xml \
  --viewer gl \
  --realtime
```

`--terrain-xml` overrides `terrain.xml_path`. MuJoCo compiles the scene with its
includes and assets, then the retargeter extracts static collision geometry from
`terrain.geom_groups` (default `[2]`). In this example, those geoms are `floor` and
`terrain_steps`. The robot and movable cylinder in the scene are excluded. The
heightfield's compiled heights, triangle layout, and world transforms drive both
surface queries and the Newton terrain mesh. Primitive and mesh terrain are also
supported. All referenced XML/mesh/heightfield assets must be available locally.

The example config places the first observed motion pelvis at scene XY `(0, 0)`
and applies `realtime_motion.yaw_degrees: 90`, aligning the included walking
motion's `-Y` travel with the scene's `+X` stairs. Use `--motion-yaw 0` for motion
already aligned with the scene, or set `realtime_motion.origin: [x, y, z]` and
`yaw_degrees` for another start location and heading. The origin's Z is an additive
motion offset; source pelvis height and vertical animation are preserved.
`viewer_robot_offset` is `[0, 0, 0]` here so displayed and exported robot coordinates
match the XML. Changing the source route or its alignment is explicit; terrain
adaptation follows that route.

Realtime terrain adaptation uses the current foot footprint to query support
height and normal, contact hysteresis to stabilize foot planting, bounded stance
locking to reduce sliding, and critically damped springs for pelvis/foot terrain
offsets. An additional neighborhood probe around a currently swinging foot starts
the upward correction before its inner footprint reaches a riser. This probes
known geometry around the current foot, without predicting or reading future
animation poses. Foot orientation follows the local slope with a bounded, filtered
correction while retaining animated heel/toe motion. These techniques follow the
game-animation mechanisms described in Epic's
[Foot Placement planting settings](https://dev.epicgames.com/documentation/en-us/unreal-engine/python-api/class/FootPlacementPlantSettings?application_version=5.7),
[Foot Placement trace settings](https://dev.epicgames.com/documentation/en-us/unreal-engine/python-api/class/FootPlacementTraceSettings?application_version=5.7),
and [pelvis interpolation settings](https://dev.epicgames.com/documentation/unreal-engine/API/Plugins/AnimationWarpingRuntime/FFootPlacementPelvisSettings).
This repository implements the filters directly and has no Unreal dependency.

Tune `realtime_terrain_adaptation` in the JSON config:

| Setting | Example | Effect |
|---------|---------|--------|
| `body_smooth_time` | `0.12` s | Higher values smooth pelvis height more and add response lag. |
| `foot_smooth_time` | `0.07` s | Smooths foot terrain offsets, especially downward settling. |
| `normal_smooth_time` | `0.10` s | Smooths slope orientation changes. |
| `foot_probe_radius` | `0.06` m | Samples a larger current footprint around each foot. |
| `swing_probe_margin` | `0.25` m | Extends the soft terrain probe for swinging feet; `0` disables it. |
| `max_foot_lock_distance` | `0.12` m | Limits stance locking before releasing toward the animation. |
| `max_foot_tilt_degrees` | `30` | Limits the terrain correction applied to foot rotation. |
| `source_ground_height` | omitted | Grounded source foot target height; defaults to the lowest observed foot target. |
| `enabled` | `true` | Set `false` to use the original instantaneous height projection. |

The realtime path reads the current BVH frame directly, holding it until another
source sample is available. Contact velocity uses the source sample interval,
while the springs keep updating on held render frames. It does not interpolate toward a future frame, scan
future motion, or precompute contact curves. Ground-height calibration uses only
observed feet; provide `source_ground_height` if the stream begins airborne.
Motion placement, foot contacts, springs, IK initialization, and UDP velocity
history reset at clip boundaries. This gives causal processing with a constant
number of support queries per frame; actual throughput depends on scene size,
IK cost, and the machine.

At abrupt upward edges, sampled foot-target clearance takes priority over
smoothing; larger smoothing times alone cannot remove every step discontinuity.
Queries return the topmost selected surface, so choose terrain groups carefully
for scenes with multiple floors or overhangs. This is kinematic target adaptation:
robot balance and collision-free geometry after IK require separate validation.

### Live OptiTrack terrain adaptation (Newton GL)

The live converter now receives terrain sampled around the **actual policy
robot**, so its reference world position need not match the simulator. Run the
existing command without `--terrain-xml` or `--terrain-geom-groups`:

```bash
cd /data/soma-retargeter
env -u VIRTUAL_ENV uv run python ./app/optitrack_converter.py \
  --config ./assets/optitrack_to_csv_converter_config.json \
  --viewer gl
```

In separate terminals, start the updated simulator and SONIC as before:

```bash
cd /data/HumanoidVLA_MJ
./pnd_adam_deploy_public g1 vr
```

```bash
cd /data/HumanoidVLA_MJ/GR00T-WholeBodyControl/gear_sonic_deploy
./deploy.sh sim
```

Enable the existing UDP motion input in SONIC as usual. Its active reference
heading feedback is required before terrain correction starts. The converter can
start before either publisher: the reference keeps flowing while the GL panel
reports `waiting_heightmap`, `waiting_heading`, or `reference_inactive`.
Restart already running processes after rebuilding their executables.

The included ROS 2 workspace is based on [tud-phi/ros2-mocap_optitrack](https://github.com/tud-phi/ros2-mocap_optitrack) with local skeleton messages and a Unix socket bridge. After building and sourcing the workspace, start the bridge with the following command.

```bash
python3 ./ros2-mocap_optitrack_motion_tracking/scripts/mocap_skeletons_uds_bridge.py \
  --topic /mocap_skeletons \
  --socket /tmp/mocap_skeletons.sock \
  --hz 50
```

The bridge socket must match `optitrack_socket`. Its BVH `source_skeleton` supplies
only the reference skeleton/calibration; all animation comes from current live
observations. No `--realtime` flag is needed.

The simulator publishes a 20 Hz, 41 × 33 heightmap at 5 cm resolution, covering
local X `[-0.6, 1.4]` and Y `[-0.8, 0.8]` meters. It also publishes the actual
base pose and sole/contact state at 100 Hz so newer robot motion can be mapped
into an older heightmap. The grid follows base yaw with gravity-aligned Z; it
does not tilt with base roll/pitch. Only **static, collidable group 2** geometry is
sampled. In the G1 scene these are `floor` and `terrain_steps`; the cylinder,
robot, visual-only geometry, and movable bodies are excluded. Group 2 must remain
reserved for terrain when editing the simulator scene. No XML is loaded by the
live converter, and existing robot DDS state messages are unchanged.

SONIC publishes the effective rotation from incoming reference coordinates to
its policy world, plus its active reference frame index. This includes the
controller's actual UDP/heading alignment; the converter does not replace the
reference heading with measured robot yaw. Foot positions relative to the
reference pelvis are mapped around the actual robot for terrain queries, and
corrections are transformed back into the continuous reference frame.

Height differences use observed support terrain as their datum. Base-relative
negative heights are not added directly to the reference root, so crouching or
raising the real base does not accumulate a false ground-height offset. Foot
placement changes relative to the pelvis, producing joint targets that SONIC's
G1 policy actually consumes. This mode uses soft contact-aware corrections;
fixed reference-world foot locking is disabled. Large or unreachable terrain
corrections are bounded and reported as `terrain_limit`.

The retarget loop runs independently at a 50 Hz target rate. A held mocap pose
can still be adapted when the robot or terrain changes. Mocap sample intervals
are used for observed motion speed; solve intervals are used for springs and
outgoing joint velocities. Output frame indices advance per solve while the
original `source_stamp` is preserved. Only arrived observations are used, and
there is no wait for future mocap. SONIC selects the newest received UDP frame
instead of replaying the packet's history queue. Unavailable future observation
slots hold this pose with zero future velocity; the current slot retains its
estimated velocity. Stream exhaustion holds the last frame instead of resetting
the clip and heading.

All feedback uses nonblocking, same-host Unix datagrams at
`/tmp/soma_terrain.sock`; the converter owns the listening socket. Publishers
skip sends when no receiver exists or its queue is full. This path is independent
of `/tmp/mocap_skeletons.sock` and motion UDP `127.0.0.1:5005`. To change the
feedback socket, use `--terrain-socket /tmp/another.sock` on the converter and
set `SOMA_TERRAIN_SOCKET=/tmp/another.sock` for both simulator and SONIC. Only one
converter can own a given socket. These timestamps use the same host's monotonic
clock; this transport is not a cross-machine protocol.

The JSON schemas are `soma_retargeter.robot_heightmap.v1`,
`soma_retargeter.robot_state.v1`, and `soma_retargeter.sonic_reference.v1`.
They carry session IDs, increasing sequences and `stamp_ns`. Heightmaps carry
row-major Y/X heights relative to their captured base Z; unknown cells are
`null`. Maps/states include their captured base pose and
`feet.left/right.position_world` (sole centers) and contact flags. Heading
feedback carries `reference_to_world_quaternion_xyzw`, `active` and
`reference_frame_index`. The simulator's `README_TERRAIN_HEIGHTMAP.md` documents
the full wire format and build instructions.

The default config enables `robot_terrain`. Its nested `adaptation` settings can
override `realtime_terrain_adaptation`:

| Setting | Default | Meaning |
|---|---:|---|
| `map_max_age` | 0.3 s | Maximum usable map age. |
| `state_max_age` | 0.15 s | Maximum usable fast robot-state age. |
| `heading_max_age` | 0.5 s | Maximum usable controller-heading age. |
| `max_foot_offset` | 0.35 m | Bound on terrain-induced foot displacement. |
| `max_body_offset` | 0.12 m | Bound on terrain-induced pelvis displacement. |
| `body_smooth_time` | 0.12 s | Causal pelvis correction smoothing. |
| `foot_smooth_time` | 0.07 s | Causal foot correction smoothing. |
| `normal_smooth_time` | 0.10 s | Foot slope correction smoothing. |

Unknown footprints, stale feedback or inactive SONIC freeze the last terrain
correction while current mocap continues. They never turn missing terrain into
zero height. The GL panel and terminal report this status; GL can display the
received foot-target support-height samples in reference coordinates (including
the original ankle-to-sole target clearance). `viewer_robot_offset`
changes only drawing. `--motion-yaw` and `--motion-origin` remain reference
placement options and do not synchronize simulator world positions.

Use `--no-terrain-adaptation` to run the original flat-ground reference. A legacy
static `terrain` section is rejected in the live converter; XML terrain remains
available in the BVH converter. The alternative
`assets/optitrack_terrain_to_csv_converter_config.json` now uses the same robot
feedback mode with a scene-oriented camera. This is kinematic reference
adaptation; achievable step heights and stable tracking still depend on the
SONIC policy and require closed-loop validation.

If uv warns about another project's `VIRTUAL_ENV`, `env -u VIRTUAL_ENV` selects
this project's `.venv`. For inherited CUDA/TensorRT/ROS library-path conflicts,
try `env -u VIRTUAL_ENV -u LD_LIBRARY_PATH uv run python` with the same arguments.
Keep the ROS bridge in its ROS-sourced terminal. This is an isolation step, not a
repair for every CUDA driver failure. If Warp reports `CUDA error 3` and only
lists CPU, verify independently with:

```bash
env -u VIRTUAL_ENV uv run python -c 'import warp as wp; wp.init(); print(wp.get_devices())'
nvidia-smi
```

The GPU config requires Warp to list `cuda:0`; `nvidia-smi` alone is insufficient.
For recurring errors inspect `journalctl -k -b --no-pager` for NVIDIA/NVRM driver
errors. Newton GL also uses CUDA pinned host buffers in this version, so CPU IK
alone is not a reliable workaround for failed CUDA initialization.

### Batch conversion (headless)

Process a folder of BVH files without a display. Set `import_folder` and `export_folder` in the config file, then run:

```bash
python ./app/bvh_to_csv_converter.py --config ./assets/default_bvh_to_csv_converter_config.json --viewer null
```

Batch mode recursively finds all `.bvh` files in the import folder, processes them in configurable batch sizes, and writes CSV files to the export folder mirroring the input directory structure.

### BVH skeleton preprocessing

Use `tools/prepare_bvh_zup_xforward.py` to prepare BVH files before retargeting. The script performs both of the following operations in one pass:

- Removes finger joint subtrees and their corresponding `MOTION` channels while retaining `LeftHand` and `RightHand`. By default, each retained hand receives an End Site derived from the removed middle-finger endpoint.
- Converts the skeleton offsets and animation channels from right-handed Y-up/+Z-forward coordinates to right-handed Z-up/+X-forward coordinates using `(x, y, z) -> (z, x, y)`. This matches the BVH skeletons in this repository, whose toe End Sites point along source +Z.

The coordinate conversion is an exact signed axis permutation. It does not resample the animation or convert rotations through an intermediate Euler representation, so the frame count, frame time, and motion precision are retained.

Preview a recursive batch without writing files:

```bash
python ./tools/prepare_bvh_zup_xforward.py \
    --input-dir ./path/to/input_bvh \
    --glob '**/*.bvh' \
    --source-forward=+z \
    --output-dir ./path/to/output_bvh \
    --dry-run
```

Run the conversion by removing `--dry-run`:

```bash
python ./tools/prepare_bvh_zup_xforward.py \
    --input-dir ./path/to/input_bvh \
    --glob '**/*.bvh' \
    --source-forward=+z \
    --output-dir ./path/to/output_bvh
```

The output directory mirrors the input directory structure. If `--output-dir` is omitted, the input files are replaced atomically. `--source-forward=+z` is the default; use `--source-forward=-z` only when the input skeleton's anatomical forward direction is -Z. Use `--hand-end-mode middle`, `mean`, or `none` to control how hand End Sites are generated. Run `python ./tools/prepare_bvh_zup_xforward.py --help` for all options.

## Code Overview

### `app/`

| File | Description |
|------|-------------|
| `bvh_to_csv_converter.py` | Main entry point. Drives both interactive and headless batch retargeting modes. |
| `render_bvh_offline.py` | Retargets BVH files and renders the robot/terrain scene to MP4 files. |
| `render_four_terrains.py` | Batch-renders every BVH on the four stair/slope variants. |

### `soma_retargeter/`

| Module | Description |
|--------|-------------|
| `animation/` | Core data structures for skeletons, animation buffers, IK, and skinned meshes. |
| `assets/` | File I/O for BVH, CSV, and USD formats. |
| `pipelines/` | Retargeting pipeline: IK solving, feet stabilization, and joint limit clamping. |
| `robotics/` | Human-to-robot scaling and robot output formatting. |
| `renderers/` | Visualization for the interactive viewer. |
| `utils/` | Math, pose, coordinate conversion, Newton and Warp helpers. |
| `configs/` | JSON configuration for retargeting, scaling, and feet stabilization parameters. |

## Related Work

SOMA Retargeter is a support tool within the SOMA ecosystem for humanoid motion data:

* [SOMA Body Model](https://github.com/NVlabs/SOMA-X) - Parametric human body model with standardized skeleton, mesh, and shape parameters
* [GEM-X](https://github.com/NVlabs/GEM-X) - Human motion estimation from video
* [Kimodo](https://github.com/nv-tlabs/kimodo) - Kinematic motion diffusion model for text and constraint-driven 3D human and robot motion generation
* [ProtoMotions](https://github.com/NVlabs/ProtoMotions) - GPU-accelerated simulation and learning framework for training physically simulated digital humans and humanoid robots
* [SONIC](https://nvlabs.github.io/GEAR-SONIC/) - Whole-body control for humanoid robots, training locomotion and interaction policies

## License

This codebase is licensed under [Apache-2.0](LICENSE).

This project will download and install additional third-party open source software projects. Review the license terms of these open source projects before use.
