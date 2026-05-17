#!/usr/bin/env bash
set -euo pipefail

SIM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PX4_ROOT="${1:-${PX4_ROOT:-$HOME/PX4-Autopilot}}"
ROS_WS="${2:-${ROS_WS:-$HOME/ws_px4_ros2}}"
FIREWATCH_VENV="${FIREWATCH_VENV:-$ROS_WS/.venv-firewatch}"

if [ ! -d "$PX4_ROOT" ]; then
  echo "PX4 root not found: $PX4_ROOT" >&2
  exit 1
fi

mkdir -p "$PX4_ROOT/Tools/simulation/gz/models"
mkdir -p "$PX4_ROOT/Tools/simulation/gz/worlds"
mkdir -p "$PX4_ROOT/ROMFS/px4fmu_common/init.d-posix/airframes"
mkdir -p "$ROS_WS/src"
mkdir -p "$ROS_WS/src/third_party_ros_gz"

rsync -a "$SIM_ROOT/px4_gz/models/firewatch_fire" \
  "$PX4_ROOT/Tools/simulation/gz/models/"
rsync -a "$SIM_ROOT/px4_gz/models/x500_gimbal" \
  "$PX4_ROOT/Tools/simulation/gz/models/"
cp "$SIM_ROOT/px4_gz/worlds/firewatch.sdf" \
  "$PX4_ROOT/Tools/simulation/gz/worlds/firewatch.sdf"
cp "$SIM_ROOT/px4_airframes/4019_gz_x500_gimbal" \
  "$PX4_ROOT/ROMFS/px4fmu_common/init.d-posix/airframes/4019_gz_x500_gimbal"

rsync -a "$SIM_ROOT/ros2_packages/px4_spiral_mission/" \
  "$ROS_WS/src/px4_spiral_mission/"
rsync -a "$SIM_ROOT/ros2_packages/firewatch_mission/" \
  "$ROS_WS/src/firewatch_mission/"

if ! ldconfig -p | grep -q 'libgz-transport13'; then
  echo "Gazebo Harmonic transport library was not found. Install Gazebo Harmonic before building the FireWatch bridge." >&2
  exit 1
fi

if [ ! -d "$ROS_WS/src/third_party_ros_gz/ros_gz_bridge" ]; then
  tmp_ros_gz="$(mktemp -d)"
  git clone --depth 1 --branch arjo/throwaway/unholy-humble-harmonic-pairing \
    https://github.com/gazebosim/ros_gz.git "$tmp_ros_gz/ros_gz"
  rsync -a "$tmp_ros_gz/ros_gz/ros_gz_bridge/" \
    "$ROS_WS/src/third_party_ros_gz/ros_gz_bridge/"
  rm -rf "$tmp_ros_gz"
fi

python3 -m venv --system-site-packages "$FIREWATCH_VENV"
"$FIREWATCH_VENV/bin/python" -m pip install --upgrade pip
"$FIREWATCH_VENV/bin/python" -m pip install \
  -r "$SIM_ROOT/requirements-firewatch.txt" \
  -e "$SIM_ROOT/firewatch_yolo"

if [ -f /opt/ros/humble/setup.bash ]; then
  # shellcheck disable=SC1091
  set +u
  source /opt/ros/humble/setup.bash
  set -u
fi

cd "$ROS_WS"
GZ_VERSION="${GZ_VERSION:-harmonic}" colcon build \
  --packages-select ros_gz_bridge px4_spiral_mission firewatch_mission \
  --symlink-install \
  --cmake-args -DBUILD_TESTING=OFF

echo "Installed FireWatch assets."
echo "PX4 root: $PX4_ROOT"
echo "ROS 2 workspace: $ROS_WS"
echo "Detector venv: $FIREWATCH_VENV"
