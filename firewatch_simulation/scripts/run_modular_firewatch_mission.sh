#!/usr/bin/env bash
set -euo pipefail

ROS_WS="${ROS_WS:-$HOME/ws_px4_ros2}"
export FIREWATCH_VENV="${FIREWATCH_VENV:-$ROS_WS/.venv-firewatch}"
SIM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export FIREWATCH_YOLO_SRC="$SIM_ROOT/firewatch_yolo/src"
export PYTHONPATH="$SIM_ROOT/firewatch_yolo/src:${PYTHONPATH:-}"

source_setup() {
  local setup_file="$1"
  if [ -f "$setup_file" ]; then
    set +u
    # shellcheck disable=SC1090
    source "$setup_file"
    set -u
  fi
}

source_setup /opt/ros/humble/setup.bash
source_setup "$ROS_WS/install/setup.bash"

cd "$ROS_WS"
ros2 launch firewatch_mission firewatch.launch.py "$@"
