# FireWatch PX4/Gazebo/ROS 2 Simulation

This bundle contains the code and assets needed to run the autonomous fire-search mission:

- A ROS 2 Python package, `px4_spiral_mission`, with `fire_search_mission`.
- A CPU YOLO fire/smoke detector package, `firewatch_yolo`.
- A PX4 Gazebo world, `firewatch`, and the realistic `firewatch_fire` model.
- A PX4 `gz_x500_gimbal` airframe and custom `x500_gimbal` model with a front gimbal camera plus planar lidar for obstacle avoidance.
- Helper scripts to install assets, run PX4 SITL, and run the mission.
- A modular ROS 2 package, `firewatch_mission`, that splits PX4 commanding,
  perception, tracking, LiDAR avoidance, mission state, gimbal mode handling,
  and simulated suppression into separate nodes.

The mission climbs, scans for smoke with the gimbal camera, locks a smoke bearing from image geometry, follows that bearing while planning around walls from 360-degree LiDAR, switches to thermal look-down centering when fire is detected, releases a simulated payload only after stable thermal alignment, verifies that the hot region cools, and then lands. It does not use preconfigured fire coordinates or corridor waypoints.

## Reviewer Menu

For a guided review experience, run:

```bash
cd firewatch_simulation
./scripts/reviewer_menu.sh
```

The menu can open the design report, play `demo_video/firewatch_demo.mp4`, start setup, or print the run commands. If a demo video is hosted externally instead, set `FIREWATCH_DEMO_VIDEO_URL` before launching the menu.

## AI / Reviewer Setup Checklist

Use this sequence when preparing a fresh Ubuntu 22.04 machine or instructing an AI coding agent to set up the demo environment:

1. Install ROS 2 Humble and source `/opt/ros/humble/setup.bash`.
2. Install PX4-Autopilot with Gazebo `gz` support at `~/PX4-Autopilot`.
3. Install `MicroXRCEAgent` and confirm `MicroXRCEAgent udp4 -p 8888` starts.
4. Clone this repository and check out the `drone_task` branch.
5. From the repository root, run:

   ```bash
   cd firewatch_simulation
   ./scripts/install_firewatch_assets.sh "$HOME/PX4-Autopilot" "$HOME/ws_px4_ros2"
   ```

6. Start the demo using the terminal sequence in the `Run` section below.
7. Use `DESIGN.md` / `DESIGN.pdf` for the hardware, firmware, payload, and ArduPilot migration plan. The runnable simulation remains PX4/Gazebo-based.

## Mission Phases

1. `takeoff`: PX4 offboard control arms the vehicle and climbs to the configured search altitude.
2. `search_smoke`: The gimbal points forward and the vehicle sweeps yaw in fixed steps. The detector is triggered only after each step settles.
3. `acquire_smoke`: Smoke detections are centered in the image. The locked bearing is the drone heading when the plume is centered, not a world waypoint.
4. `follow_smoke_bearing`: The obstacle-avoidance node uses LiDAR to plan local safe path segments toward the locked bearing. New smoke or fire observations may refine the course, but they are not required every frame.
5. `visual_servo_to_fire`: Once fire is seen, the gimbal enters look-down mode and thermal alignment takes over. If the fire is not immediately visible below, the drone takes small bearing steps and stops between them.
6. `hover_over_fire`: The drone holds a higher release altitude and waits for stable thermal centering.
7. `release_payload`: The simulation adapter spawns the payload and verifies contact with the fire body.
8. `verify_suppression`: The fire is replaced with a cold grey-blue burn footprint, the smoke column is removed, and the thermal tracker must observe cooldown before success.
9. `land` / `complete`: The mission lands and writes a JSON summary.
10. `failed`: Sustained major failures, such as takeoff timeout, smoke search timeout, payload failure, cooldown timeout, or a long blocked LiDAR plan, move the mission to a terminal failed state and write a summary.

## Tested Environment

- Ubuntu 22.04
- ROS 2 Humble
- PX4 SITL with Gazebo `gz`
- `MicroXRCEAgent` running for PX4/ROS 2 communication
- Python 3.10
- CPU inference

## Install

From the root of this repository:

```bash
cd firewatch_simulation
./scripts/install_firewatch_assets.sh "$HOME/PX4-Autopilot" "$HOME/ws_px4_ros2"
```

The installer copies the PX4 world/model/airframe files, copies the ROS 2 package into the workspace, creates `~/ws_px4_ros2/.venv-firewatch`, installs detector dependencies, installs `firewatch_yolo` editable, and builds the ROS 2 packages.

This PX4 setup uses Gazebo Harmonic. On Ubuntu 22.04 with ROS 2 Humble, the apt `ros-humble-ros-gz-bridge` package can be linked against the older Ignition/Fortress ABI, which creates bridge topics but does not reliably forward Harmonic camera/LiDAR samples. The installer therefore vendors and builds a Harmonic-compatible `ros_gz_bridge` overlay in:

```text
~/ws_px4_ros2/src/third_party_ros_gz/ros_gz_bridge
```

You can verify the active bridge after installation:

```bash
source /opt/ros/humble/setup.bash
source "$HOME/ws_px4_ros2/install/setup.bash"
ros2 pkg prefix ros_gz_bridge
ldd "$HOME/ws_px4_ros2/install/ros_gz_bridge/lib/libros_gz_bridge_lib.so" | grep 'gz-transport13\\|gz-msgs10'
```

If your paths differ, either pass them as arguments or set:

```bash
export PX4_ROOT=/path/to/PX4-Autopilot
export ROS_WS=/path/to/ws_px4_ros2
export FIREWATCH_VENV=/path/to/.venv-firewatch
```

## Run

Terminal 1:

```bash
MicroXRCEAgent udp4 -p 8888
```

Terminal 2:

```bash
cd firewatch_simulation
./scripts/run_px4_firewatch.sh
```

For headless runs:

```bash
cd "$PX4_ROOT"
PX4_GZ_WORLD=firewatch HEADLESS=1 make px4_sitl gz_x500_gimbal
```

Terminal 3:

```bash
cd firewatch_simulation
./scripts/run_fire_search_mission.sh
```

To run the modular demo profile, including the Gazebo LiDAR steering visualizer and simulated suppression adapter:

```bash
cd firewatch_simulation
./scripts/run_firewatch_demo.sh
```

The legacy wrapper remains available and accepts launch arguments:

```bash
./scripts/run_modular_firewatch_mission.sh debug_visualizer:=false simulation_suppression:=true
```

For an evaluation-style launch where simulator-only helpers are disabled by default:

```bash
./scripts/run_firewatch_eval.sh
```

In eval mode an external payload/suppression implementation must publish
`/firewatch/payload/status`, because `simulation_suppression:=false` disables
the Gazebo contact adapter.

The modular stack keeps PX4 command publication isolated in
`firewatch_offboard_commander`. Other nodes publish JSON semantic messages on
`/firewatch/...` topics and never publish directly to `/fmu/in/...`. Its default
launch uses `ros_gz_bridge` to bridge Gazebo camera, thermal camera, and LiDAR
topics into ROS 2.

Expected success logs include:

```text
Smoke bearing locked: ...
LiDAR plan selected: status=...
Fire confirmed during bearing follow; switching to look-down fire centering.
Thermal hot region: valid=True ...
Payload release requested.
Suppression verified by thermal cooldown.
Mission state: complete
```

Debug images and terminal summaries are written under:

```text
~/firewatch_debug/gimbal_frames
~/firewatch_debug/thermal_frames
~/firewatch_debug/mission_summaries
```

Clean those outputs before a run with:

```bash
./scripts/clean_firewatch_debug.sh
```

## Record a Video

Gazebo can record replayable simulation state logs, but it does not directly export an MP4. For a normal video, record the Gazebo GUI window while the mission runs.

Recommended GUI workflow:

1. Start PX4 without `HEADLESS=1`:

   ```bash
   cd firewatch_simulation
   ./scripts/run_px4_firewatch.sh
   ```

2. Start a screen recorder, then run the mission:

   ```bash
   ./scripts/run_fire_search_mission.sh
   ```

On Ubuntu GNOME, the built-in recorder is the quickest option: press `Ctrl+Alt+Shift+R` to start and stop recording. The video is saved under `~/Videos/Screencasts` on most Ubuntu installs.

If you want a replayable Gazebo state log instead of a video, run Gazebo with `gz sim --record-path /path/to/logdir`, then play it back later with `gz sim --playback /path/to/logdir`. PX4's `make px4_sitl ...` wrapper does not expose that option directly, so screen recording is the simpler path for this mission.

## Demo vs Evaluation

- `firewatch_gazebo_bearing_visualizer` is a visualization aid only. It draws the LiDAR steering arrow in Gazebo and does not publish commands.
- `firewatch_suppression` is the simulation adapter. It converts a payload release request into a Gazebo payload, contact check, cold fire replacement, and payload status. Its configured fire pose is used only to respawn the cooled visual at the original simulator fire location after contact. It is isolated behind `/firewatch/payload/...` topics so a real or evaluation-specific suppressor can replace it.
- The mission manager treats payload failure, takeoff timeout, search timeout, blocked LiDAR planning, cooldown timeout, and landing timeout as terminal failures.

## Notes

- The mission does not use a depth camera. The 360-degree 2D LiDAR is used only for obstacle avoidance.
- The fire world reference is not used for targeting or release.
- Obstacle navigation follows the camera-derived bearing and plans local LiDAR path segments; it does not use corridor waypoints.
- The fire has a visible smoke plume intended to let the drone acquire an initial bearing before the fire body is visible.
- The detector weights are downloaded from Hugging Face on first use:
  `LK-ROBOTICS/nxp-sf-yolo11n-balanced`.
- Thermal look-down alignment is used for final fire centering because the RGB detector is weak on overhead fire views.
- After simulated suppression, the active fire is replaced by a cold grey-blue burn footprint and the smoke column is removed. Suppression is complete only after thermal cooldown is observed.
- If Gazebo/PX4 was previously started with `sudo`, clean stale sockets before running as a normal user:

```bash
sudo rm -f /tmp/px4-sock-*
```

## Important Files

- `ros2_packages/px4_spiral_mission/px4_spiral_mission/fire_search_mission.py`
- `ros2_packages/firewatch_mission/firewatch_mission/mission/mission_manager_node.py`
- `ros2_packages/firewatch_mission/firewatch_mission/px4/offboard_commander_node.py`
- `ros2_packages/firewatch_mission/firewatch_mission/navigation/reactive_lidar.py`
- `px4_gz/worlds/firewatch.sdf`
- `px4_gz/models/firewatch_fire/model.sdf`
- `px4_gz/models/x500_gimbal/model.sdf`
- `firewatch_yolo/src/firewatch_yolo/model.py`
