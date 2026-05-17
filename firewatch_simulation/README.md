# FireWatch PX4/Gazebo/ROS 2 Simulation

This bundle contains the code and assets needed to run the fire-search mission:

- A ROS 2 Python package, `px4_spiral_mission`, with `fire_search_mission`.
- A CPU YOLO fire/smoke detector package, `firewatch_yolo`.
- A PX4 Gazebo world, `firewatch`, and the realistic `firewatch_fire` model.
- A PX4 `gz_x500_gimbal` airframe and custom `x500_gimbal` model with a front gimbal camera plus planar lidar for obstacle avoidance.
- Helper scripts to install assets, run PX4 SITL, and run the mission.
- A new modular ROS 2 package, `firewatch_mission`, that splits PX4 commanding,
  perception, tracking, LiDAR avoidance, mission state, gimbal mode handling,
  and simulated suppression into separate nodes.

The mission climbs, rotates until fire/smoke is detected, stops rotating, follows the smoke bearing while avoiding high walls with planar lidar, visually centers the fire when it is reacquired, servo-controls over the fire, verifies stable visual hover, releases an extinguisher powder cloud, and marks suppression successful when the payload contacts the fire body.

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

To run the modular mission stack instead of the original monolithic prototype:

```bash
cd firewatch_simulation
./scripts/run_modular_firewatch_mission.sh
```

The modular stack keeps PX4 command publication isolated in
`firewatch_offboard_commander`. Other nodes publish JSON semantic messages on
`/firewatch/...` topics and never publish directly to `/fmu/in/...`. Its default
launch uses `ros_gz_bridge` to bridge Gazebo camera and LiDAR topics into ROS 2.

Expected success logs include:

```text
Smoke cue locked; moving on the smoke bearing while avoiding obstacles.
Obstacle planner mode: avoid
Target detected; stopping search yaw for visual lock.
Payload release gate satisfied by visual hover
Suppression verified: powder payload contacted the fire body.
Mission complete: suppression successful
```

The mission keeps normal stdout concise. To print per-second navigation, lidar, smoke, and bearing debug traces:

```bash
./scripts/run_fire_search_mission.sh --ros-args -p verbose_navigation_logs:=true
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

## Notes

- The mission does not use a depth camera. The added 2D lidar is used only for wall avoidance, not for fire/smoke localization.
- The fire world reference is logged for debugging but is not used for targeting or release.
- Obstacle navigation is reactive: it follows the camera-derived smoke bearing and uses only local planar lidar sectors to choose clear directions.
- The fire has a high smoke plume intended to stay visible above the simulated walls so the drone can start moving before the fire body is visible.
- The detector weights are downloaded from Hugging Face on first use:
  `LK-ROBOTICS/nxp-sf-yolo11n-balanced`.
- The powder payload is modeled as a physical cloud with a short forward burst along the current visual fire bearing, which is closer to a drone-mounted extinguisher than a perfectly vertical drop.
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
