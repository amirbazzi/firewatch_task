#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SIM_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd -- "$SIM_ROOT/.." && pwd)"

DESIGN_MD="$SIM_ROOT/DESIGN.md"
DESIGN_PDF="$SIM_ROOT/DESIGN.pdf"
VIDEO_DIR="$SIM_ROOT/demo_video"
LOCAL_VIDEO=""

if compgen -G "$VIDEO_DIR/*.mp4" >/dev/null; then
  LOCAL_VIDEO="$(find "$VIDEO_DIR" -maxdepth 1 -type f -name '*.mp4' | sort | head -n 1)"
fi

open_target() {
  local target="$1"
  local opened=0
  if command -v cygpath >/dev/null 2>&1 && command -v rundll32.exe >/dev/null 2>&1; then
    local win_target
    win_target="$(cygpath -w "$target")"
    rundll32.exe url.dll,FileProtocolHandler "$win_target" >/dev/null 2>&1 &
    opened=1
  elif command -v xdg-open >/dev/null 2>&1; then
    if xdg-open "$target" >/dev/null 2>&1 & then
      opened=1
    fi
  elif command -v cmd.exe >/dev/null 2>&1; then
    cmd.exe /c start "" "$target" >/dev/null 2>&1 || true
    opened=1
  fi

  if [[ "$opened" -eq 1 ]]; then
    printf 'Opened: %s\n' "$target"
  else
    printf 'Open this file manually: %s\n' "$target"
  fi
}

show_video() {
  if [[ -n "${FIREWATCH_DEMO_VIDEO_URL:-}" ]]; then
    printf '\nDemo video URL:\n%s\n' "$FIREWATCH_DEMO_VIDEO_URL"
    if command -v xdg-open >/dev/null 2>&1; then
      xdg-open "$FIREWATCH_DEMO_VIDEO_URL" >/dev/null 2>&1 &
    fi
    return
  fi

  if [[ -n "$LOCAL_VIDEO" ]]; then
    open_target "$LOCAL_VIDEO"
    return
  fi

  cat <<EOF

No local demo video was found.

Expected location:
  $VIDEO_DIR/firewatch_demo.mp4

Alternative:
  export FIREWATCH_DEMO_VIDEO_URL="https://..."
  ./scripts/reviewer_menu.sh

The runnable simulation and design report are still included in this branch.
EOF
}

read_design() {
  if [[ -f "$DESIGN_PDF" ]]; then
    open_target "$DESIGN_PDF"
  elif [[ -f "$DESIGN_MD" ]]; then
    open_target "$DESIGN_MD"
  else
    printf 'Design document not found under %s\n' "$SIM_ROOT"
    return 1
  fi
}

start_setup() {
  cat <<EOF

FireWatch setup uses the existing PX4/Gazebo/ROS 2 demo stack.

Expected host:
  Ubuntu 22.04
  ROS 2 Humble
  PX4-Autopilot at: $HOME/PX4-Autopilot
  ROS workspace at: $HOME/ws_px4_ros2

This will run:
  cd "$SIM_ROOT"
  ./scripts/install_firewatch_assets.sh "$HOME/PX4-Autopilot" "$HOME/ws_px4_ros2"

EOF
  read -r -p "Run the installer now? [y/N] " answer
  case "$answer" in
    [yY]|[yY][eE][sS])
      cd "$SIM_ROOT"
      ./scripts/install_firewatch_assets.sh "$HOME/PX4-Autopilot" "$HOME/ws_px4_ros2"
      cat <<EOF

Install step completed.

Run the demo with three terminals:

Terminal 1:
  MicroXRCEAgent udp4 -p 8888

Terminal 2:
  cd "$SIM_ROOT"
  ./scripts/run_px4_firewatch.sh

Terminal 3:
  cd "$SIM_ROOT"
  ./scripts/run_firewatch_demo.sh

EOF
      ;;
    *)
      cat <<EOF

Installer skipped.

Manual setup command:
  cd "$SIM_ROOT"
  ./scripts/install_firewatch_assets.sh "$HOME/PX4-Autopilot" "$HOME/ws_px4_ros2"

EOF
      ;;
  esac
}

print_menu() {
  cat <<EOF

WELCOME MR SAYEGH

FireWatch Reviewer Menu
=======================

1) Watch the demo video
2) Read the design document
3) Start setup
4) Show run commands
5) Exit

EOF
}

show_run_commands() {
  cat <<EOF

Run commands:

Terminal 1:
  MicroXRCEAgent udp4 -p 8888

Terminal 2:
  cd "$SIM_ROOT"
  ./scripts/run_px4_firewatch.sh

Terminal 3:
  cd "$SIM_ROOT"
  ./scripts/run_firewatch_demo.sh

Expected success logs:
  Smoke bearing locked: ...
  LiDAR plan selected: status=...
  Payload release requested.
  Suppression verified by thermal cooldown.
  Mission state: complete

EOF
}

while true; do
  print_menu
  read -r -p "Choose an option [1-5]: " choice
  case "$choice" in
    1) show_video ;;
    2) read_design ;;
    3) start_setup ;;
    4) show_run_commands ;;
    5) printf 'Goodbye.\n'; exit 0 ;;
    *) printf 'Invalid choice. Please enter 1, 2, 3, 4, or 5.\n' ;;
  esac
done
