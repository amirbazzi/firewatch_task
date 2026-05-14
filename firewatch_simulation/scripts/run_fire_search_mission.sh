#!/usr/bin/env bash
set -euo pipefail

ROS_WS="${ROS_WS:-$HOME/ws_px4_ros2}"
export FIREWATCH_VENV="${FIREWATCH_VENV:-$ROS_WS/.venv-firewatch}"

if [ -f /opt/ros/humble/setup.bash ]; then
  # shellcheck disable=SC1091
  source /opt/ros/humble/setup.bash
fi

if [ -f "$ROS_WS/install/setup.bash" ]; then
  # shellcheck disable=SC1090
  source "$ROS_WS/install/setup.bash"
fi

cd "$ROS_WS"
"$FIREWATCH_VENV/bin/python" -m px4_spiral_mission.fire_search_mission "$@"
