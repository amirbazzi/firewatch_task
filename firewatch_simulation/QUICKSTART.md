# FireWatch Quickstart

Use this file when you just want to install and run the demo. See
`README.md` for architecture details and `SUBMISSION_CHECKLIST.md` for the
autonomy / evaluation checklist.

## Requirements

- Ubuntu 22.04
- ROS 2 Humble
- PX4-Autopilot checked out at `~/PX4-Autopilot`
- Gazebo `gz` / PX4 SITL support
- `MicroXRCEAgent`
- Python 3.10
- Network access on first install to download Python packages and detector weights

The tested default paths are:

```text
PX4 root: ~/PX4-Autopilot
ROS workspace: ~/ws_px4_ros2
Simulation bundle: firewatch_simulation
```

## Install

From the repository root:

```bash
cd firewatch_simulation
./scripts/install_firewatch_assets.sh "$HOME/PX4-Autopilot" "$HOME/ws_px4_ros2"
```

The installer copies the PX4 world/model assets, copies `firewatch_mission` into
the ROS workspace, creates `~/ws_px4_ros2/.venv-firewatch`, installs detector
dependencies, and builds the ROS packages.

## Run The Demo

Use four terminals.

Terminal 1: clean old state and start the PX4/ROS bridge agent.

```bash
cd firewatch_simulation
./scripts/stop_firewatch_sim.sh
./scripts/clean_firewatch_debug.sh
MicroXRCEAgent udp4 -p 8888
```

Terminal 2: start PX4 + Gazebo.

```bash
cd firewatch_simulation
./scripts/run_px4_firewatch.sh
```

Terminal 3: start the modular FireWatch mission.

```bash
cd firewatch_simulation
./scripts/run_firewatch_demo.sh
```

Terminal 4 is optional, for inspecting outputs while the mission runs.

```bash
ls -R "$HOME/firewatch_debug"
```

Expected successful mission logs include:

```text
Smoke bearing locked: ...
LiDAR plan selected: status=...
Fire confirmed during bearing follow; switching to look-down fire centering.
Thermal hot region: valid=True ...
Payload release requested.
Suppression verified by thermal cooldown.
Mission state: complete
```

## Outputs

The demo writes inspection artifacts here:

```text
~/firewatch_debug/gimbal_frames
~/firewatch_debug/thermal_frames
~/firewatch_debug/mission_summaries
```

## Evaluation Profile

The evaluation launch disables simulator-only helpers by default:

```bash
cd firewatch_simulation
./scripts/run_firewatch_eval.sh
```

In eval mode, an external payload/suppression implementation must publish
`/firewatch/payload/status`.

## Troubleshooting

If PX4 reports permission denied for stale lock/socket files:

```bash
sudo rm -f /tmp/px4-sock-* /tmp/px4_lock-*
```

If old ROS/PX4/Gazebo processes are still running:

```bash
cd firewatch_simulation
./scripts/stop_firewatch_sim.sh
```
