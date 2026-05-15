# FireWatch PX4/Gazebo/ROS 2 Simulation

This bundle contains the code and assets needed to run the fire-search mission:

- A ROS 2 Python package, `px4_spiral_mission`, with `fire_search_mission`.
- A CPU YOLO fire/smoke detector package, `firewatch_yolo`.
- A PX4 Gazebo world, `firewatch`, and the realistic `firewatch_fire` model.
- A PX4 `gz_x500_gimbal` airframe and custom `x500_gimbal` model with a front gimbal camera plus planar lidar for obstacle avoidance.
- Helper scripts to install assets, run PX4 SITL, and run the mission.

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

The installer copies the PX4 world/model/airframe files, copies the ROS 2 package into the workspace, creates `~/ws_px4_ros2/.venv-firewatch`, installs detector dependencies, installs `firewatch_yolo` editable, and builds the ROS 2 package.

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

Expected success logs include:

```text
Smoke cue locked; moving on the smoke bearing while avoiding obstacles.
Obstacle avoidance: context=smoke approach
Stable visual hover verified
Payload release gate satisfied by visual hover
Extinguisher powder payload contacted fire body
Suppression verified: powder payload contacted the fire body.
Mission complete: suppression successful
```

## Notes

- The mission does not use a depth camera. The added 2D lidar is used only for wall avoidance, not for fire/smoke localization.
- The fire world reference is logged for debugging but is not used for targeting or release.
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
- `px4_gz/worlds/firewatch.sdf`
- `px4_gz/models/firewatch_fire/model.sdf`
- `px4_gz/models/x500_gimbal/model.sdf`
- `firewatch_yolo/src/firewatch_yolo/model.py`
